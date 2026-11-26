"""Run the original Torch operators or the FlashInfer C4 public API."""

import importlib


def to_npu_nd(tensor, device):
    return tensor.contiguous().reshape(-1).to(device).reshape(tensor.shape)


class FlashInferC4:
    def __init__(self, module):
        self.module = module

    def quant_flash_attn_metadata(self, num_heads_q, num_heads_kv, head_dim, quant_mode=5, **kwargs):
        return self.module.quant_flash_attn_metadata(
            num_heads_q, num_heads_kv, head_dim, quant_mode=quant_mode, backend='ascendc', **kwargs,
        )

    def quant_flash_attn(self, q, k, v, qs, ks, vs, quant_mode, *, p_scale=None, **kwargs):
        if quant_mode != 5 or p_scale is not None:
            raise ValueError('The FlashInfer implementation supports MXFP4 C4A4 only')
        return self.module.quant_flash_attn(q, k, v, qs, ks, vs, quant_mode=quant_mode,
                                            backend='ascendc', **kwargs)


def load_qfa_ops(package):
    import torch

    module = importlib.import_module(package)
    if package == 'flashinfer':
        return FlashInferC4(module)
    return torch.ops.cann_ops_transformer
