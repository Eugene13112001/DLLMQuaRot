"""Research implementation of SGAT + TAC for DreamReasoner. BF16 fake-quant inference."""
import torch
from torch import nn
from torch.nn import functional as F


def q4(x):
    # Per output channel for W, per token for activations. Include zero.
    lo = x.amin(-1, keepdim=True).clamp(max=0)
    hi = x.amax(-1, keepdim=True).clamp(min=0)
    scale = ((hi - lo) / 15).clamp(min=1e-10)
    zero = (-lo / scale).round()
    q = ((x / scale).round() + zero).clamp(0, 15)
    return x + ((q - zero) * scale - x).detach()


def rotate(x, p):
    return torch.einsum("...gi,gij->...gj", x.unflatten(-1, (-1, 32)), p)


def activation(x, p, mask):
    z = rotate(x, p)
    if x.shape[:-1] != mask.shape:
        raise ValueError(f"SGAT state mismatch {x.shape} {mask.shape}")
    # Each 32-channel group has 30 shared axes and one axis for each state.
    gate = torch.stack((mask, ~mask), -1).unsqueeze(-2)
    return torch.cat((z[..., :30], z[..., 30:] * gate), -1).flatten(-2)


def fit_basis(weight, samples, states, seed):
    # Structured orthogonal P. Fit to a fixed sample of output channels to bound PTQ cost.
    rng = torch.Generator(device=weight.device).manual_seed(seed)
    groups = weight.shape[1] // 32
    eye = torch.eye(32, device=weight.device)
    init = torch.linalg.qr(torch.randn(groups, 32, 32, device=weight.device, generator=rng)).Q
    theta = nn.Parameter(torch.zeros_like(init))
    opt = torch.optim.AdamW([theta], lr=.001)
    w = weight.detach()[torch.randperm(weight.shape[0], generator=rng, device=weight.device)[:128]].float()
    x, m = samples.float(), states
    target = F.linear(x, w)
    def basis():
        skew = theta - theta.transpose(-1, -2)
        return init @ torch.linalg.solve(eye - skew, eye + skew)
    with torch.enable_grad():
        for _ in range(15):
            # Four calibration segments per batch.
            for ix in torch.randperm(x.shape[0], device=x.device, generator=rng).split(4):
                p = basis()
                y = F.linear(q4(activation(x[ix], p, m[ix])), q4(rotate(w, p).flatten(-2)))
                loss = (y - target[ix]).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite SGAT reconstruction")
                opt.zero_grad()
                loss.backward()
                opt.step()
    return basis().detach()


def fit_tac(ref, quant):
    def moments(x):
        x = x.reshape(-1, x.shape[-1] // 16, 16).transpose(0, 1).double()
        mu = x.mean(1)
        z = x - mu[:, None]
        return mu, z.mT @ z / x.shape[1]
    def power(a, exponent):
        vals, vecs = torch.linalg.eigh(a)
        return (vecs * vals.clamp(min=1e-12).pow(exponent)[:, None, :]) @ vecs.mT
    a, ca = moments(ref)
    b, cb = moments(quant)
    eye = torch.eye(16, device=b.device, dtype=b.dtype)
    damp = .0003 * cb.diagonal(dim1=-2, dim2=-1).mean(-1).clamp(min=1e-8)
    mat = power(ca, .5) @ power(cb + damp[:, None, None] * eye, -.5)
    u, s, vh = torch.linalg.svd(mat)
    mat = .45 * ((u * (.85*s + .15*s.mean(-1, keepdim=True))[:, None, :]) @ vh) + .55 * eye
    bias = a - (mat @ b.unsqueeze(-1)).squeeze(-1)
    return mat.float(), bias.float()


class StarLinear(nn.Module):
    def __init__(self, layer, p, state):
        super().__init__()
        self.state = state
        self.register_buffer("p", p.to(layer.weight))
        self.register_buffer("weight", q4(rotate(layer.weight.detach().float(), p).flatten(-2)).to(layer.weight))
        self.bias = layer.bias
        self.register_buffer("matrix", None)
        self.register_buffer("shift", None)

    def forward(self, x):
        if self.matrix is not None:
            z = torch.einsum("...gi,gji->...gj", x.float().unflatten(-1, (-1, 16)), self.matrix)
            x = (z + self.shift).flatten(-2).to(x)
        return F.linear(q4(activation(x, self.p, self.state[0]).float()).to(x), self.weight, self.bias)


def projections(model):
    for i, layer in enumerate(model.model.layers):
        for group, names in ((layer.self_attn, ("q_proj","k_proj","v_proj","o_proj")),
                             (layer.mlp, ("gate_proj","up_proj","down_proj"))):
            for name in names:
                yield f"{i}.{name}", group, name


def install(model, cfg):
    state = [None]
    orig = model.forward
    def forward(input_ids, **kw):
        state[0] = input_ids.eq(model.config.mask_token_id)
        try:
            return orig(input_ids, **kw)
        finally:
            state[0] = None
    model.forward = forward
    for key, parent, name in projections(model):
        p = cfg[key]["p"].to(model.device)
        wrapped = StarLinear(getattr(parent, name), p, state)
        if "matrix" in cfg[key]:
            wrapped.matrix = cfg[key]["matrix"].to(model.device)
            wrapped.shift = cfg[key]["shift"].to(model.device)
        setattr(parent, name, wrapped)


def calibrate(bf, quant, tokenizer, directory):
    from datasets import load_dataset
    path = directory / "calibration.pt"
    if path.exists():
        cfg = torch.load(path, weights_only=True, map_location="cpu")
        install(quant, cfg)
        return
    dataset = load_dataset("allenai/winogrande", "winogrande_xl", split="train")
    rng = torch.Generator().manual_seed(1234)
    segments = []
    for idx in torch.randperm(len(dataset), generator=rng)[:128].tolist():
        tokens = tokenizer.encode(dataset[idx]["sentence"], add_special_tokens=False)[:64]
        if len(tokens) < 4:
            raise ValueError("Short calibration sentence")
        mid = bf.config.mask_token_id
        ids = torch.tensor(tokens)
        order = torch.randperm(len(ids), generator=rng)
        cut = max(1, len(ids)//(2+idx%4))
        ids[order[:cut]] = mid
        masked = min(2,cut)
        positions = torch.cat((order[:masked], order[cut:cut+4-masked]))
        segments.append((ids[None].to(bf.device), positions.to(bf.device)))
    def collect(model, targets):
        data = {k: [] for k in targets}
        def hook(key):
            return lambda mod, args: data[key].append(args[0][0, positions].detach().cpu())
        handles = [layer.register_forward_pre_hook(hook(k)) for k, layer in targets.items()]
        try:
            with torch.no_grad():
                for ids, positions in segments:
                    pos = torch.arange(ids.shape[-1], device=model.device)[None]
                    attn = (pos[:,:,None]//32 >= pos[:,None,:]//32)[:,None]
                    model(ids, position_ids=pos, attention_mask=attn, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return {k:torch.stack(v) for k,v in data.items()}
    layers = {k:getattr(g,n) for k,g,n in projections(bf)}
    samples = collect(bf,layers)
    masks = torch.stack([ids[0, pos].eq(bf.config.mask_token_id) for ids,pos in segments])
    cfg = {}
    for i,(key, layer) in enumerate(layers.items()):
        cfg[key] = {"p":fit_basis(layer.weight,samples[key].to(bf.device),masks,2026+i).cpu()}
        if key.endswith("down_proj"):
            print("SGAT fitted through", key, flush=True)
    install(quant,cfg)
    olayers = {k:getattr(g,n) for k,g,n in projections(quant) if n=="o_proj"}
    # Quantizers-off reference with the learned gates, as specified in Appendix C.
    from contextlib import ExitStack
    from unittest.mock import patch
    with ExitStack() as stack:
        for k,g,n in projections(quant):
            layer = getattr(g,n)
            w = rotate(layers[k].weight.detach().float(), cfg[k]["p"].to(bf.device)).flatten(-2).to(layer.weight)
            def plain(x, layer=layer,w=w):
                return F.linear(activation(x,layer.p,layer.state[0]),w,layer.bias)
            stack.enter_context(patch.object(layer,"forward",plain))
        reference = collect(quant,olayers)
    actual = collect(quant,olayers)
    for key, layer in olayers.items():
        mat,shift = fit_tac(reference[key],actual[key])
        layer.matrix,layer.shift = mat.to(bf.device),shift.to(bf.device)
        cfg[key].update(matrix=mat,shift=shift)
    tmp = path.with_suffix(".tmp")
    torch.save(cfg,tmp)
    tmp.replace(path)
