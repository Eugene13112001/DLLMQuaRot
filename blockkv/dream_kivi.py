"""Numerical KIVI-2 baseline on DreamReasoner's committed native prefix."""
import torch

from blockkv.dream_dllm_kvq import shallow_cache
from blockkv.kvquant import quant_keys, quant_tokens

SETTINGS = dict(method="kivi2-postrope-qdq-v1", group=32, residual=128,
                bits=2, cache_dtype="bf16", rounding_compute="fp32")


def cache_view(model, forward, block, kw, policy):
    cache = shallow_cache(kw["past_key_values"])
    for layer in cache.layers:
        k, v = layer.keys, layer.values
        length = k.shape[2]
        # K flushes complete residual chunks. V retains a sliding recent window.
        k_end = length // 128 * 128
        v_end = max(0, length - 128)
        if k_end:
            prefix = quant_keys(k[:, :, :k_end], 2, 32, "channel")
            layer.keys = torch.cat((prefix, k[:, :, k_end:]), dim=2)
        if v_end:
            prefix = quant_tokens(v[:, :, :v_end], 2, 32)
            layer.values = torch.cat((prefix, v[:, :, v_end:]), dim=2)
    return cache
