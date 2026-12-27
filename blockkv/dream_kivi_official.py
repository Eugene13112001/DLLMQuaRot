"""DreamReasoner cache integration for upstream KIVI's reference pack/unpack."""
import torch
from blockkv.dream_dllm_kvq import shallow_cache
from blockkv.kvquant import kivi_ops

SETTINGS = dict(method="upstream-kivi-reference-bf16-v2", group=32, residual=128,
                bits=2, cache_dtype="bf16", revision_kivi="876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6")


class OfficialCache:
    def __init__(self, bits=2):
        if bits not in (2, 4):
            raise ValueError(f"Expected K2/V2 or K4/V4, got {bits}")
        self.bits = bits
        self.raw = None
        self.prefix = {}
        self.audited = False

    def __call__(self, model, forward, block, kw, policy):
        raw = kw["past_key_values"]
        if self.raw is not raw:
            self.raw = raw
            self.prefix.clear()
        out = shallow_cache(raw)
        length = raw.get_seq_length()
        audit = not self.audited and length >= 160
        direct = shallow_cache(raw) if audit else None
        ops = kivi_ops()
        for i, layer in enumerate(out.layers):
            for attr, end, pack, unpack in (
                ("keys", length // 128 * 128, ops.quant_and_pack_kcache, ops.unpack_and_dequant_kcache),
                ("values", max(0, length-128), ops.quant_and_pack_vcache, ops.unpack_and_dequant_vcache),
            ):
                x = getattr(layer, attr)
                assert x.dtype == torch.bfloat16
                if not end:
                    continue
                old = self.prefix.get((i, attr))
                start = old.shape[2] if old is not None else 0
                if end < start:
                    raise ValueError("Cache length decreased within one trajectory")
                if end > start:
                    packed = pack(x[:, :, start:end].contiguous(), 32, self.bits)
                    restored = unpack(*packed, 32, self.bits).to(x.dtype)
                    old = torch.cat((old, restored), dim=2) if old is not None else restored
                    self.prefix[i, attr] = old
                    if audit:
                        # Compare the incremental segment against the corresponding
                        # packed groups from a single upstream call on the full prefix.
                        ref = pack(x[:, :, :end].contiguous(), 32, self.bits)
                        for j, (ours, whole) in enumerate(zip(packed, ref)):
                            offset = start if attr == "values" else start // (32 // self.bits if j == 0 else 32)
                            if not torch.equal(ours, whole[:, :, offset:]):
                                raise ValueError(f"KIVI packed component {j} mismatch: {attr} layer {i}")
                setattr(layer, attr, torch.cat((old, x[:, :, end:]), dim=2))
                if audit:
                    ref = pack(x[:, :, :end].contiguous(), 32, self.bits)
                    expected = torch.cat((unpack(*ref, 32, self.bits).to(x.dtype), x[:, :, end:]), dim=2)
                    if not torch.equal(expected, getattr(layer, attr)) or not torch.isfinite(expected).all():
                        raise ValueError(f"KIVI reconstruction mismatch: {attr} layer {i}")
                    setattr(direct.layers[i], attr, expected)
        if audit:
            args = dict(kw, store_kv=False)
            first = forward(block, **dict(args, past_key_values=out)).logits
            second = forward(block, **dict(args, past_key_values=direct)).logits
            if not torch.equal(first, second) or not torch.isfinite(first).all():
                raise ValueError("KIVI pilot logits mismatch")
            self.audited = True
            print(f"KIVI audit passed: real prefix {length}, {len(out.layers)} layers, identical logits", flush=True)
        return out
