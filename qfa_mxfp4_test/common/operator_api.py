"""Load the ops-transformer C8 and FlashInfer C4 operator APIs."""

import ctypes
from functools import lru_cache
import importlib
import os
from pathlib import Path


OPS_C8_PACKAGE = 'cann_ops_transformer_qfac8'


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


@lru_cache(maxsize=1)
def _ops_transformer_c8():
    import torch

    # Wheel entry points share the Torch namespace. Import the selected registration
    # module explicitly so an unrelated wheel cannot silently supply these operators.
    importlib.import_module(f'{OPS_C8_PACKAGE}.ops.attention.quant_flash_attn.quant_flash_attn')
    ops = torch.ops.cann_ops_transformer
    if any(arg.name == 'quant_schema' for arg in ops.quant_flash_attn.default._schema.arguments):
        raise RuntimeError('A different QuantFlashAttn schema is registered in this process')

    # Match the ACLNN bridge's custom OPP search order for both symbols.
    required = {'aclnnQuantFlashAttnGetWorkspaceSize', 'aclnnQuantFlashAttnMetadataGetWorkspaceSize'}
    for vendor in os.environ.get('ASCEND_CUSTOM_OPP_PATH', '').split(os.pathsep):
        lib = Path(vendor) / 'op_api/lib/libcust_opapi.so'
        if not vendor or not lib.is_file():
            continue
        handle = ctypes.CDLL(str(lib))
        supplied = {symbol for symbol in required if hasattr(handle, symbol)}
        if supplied and Path(vendor).name != 'qfac8_transformer':
            raise RuntimeError(f'{lib} precedes the ops-transformer C8 provider for {sorted(supplied)}')
        required -= supplied
        if not required:
            return ops
    raise RuntimeError(f'Load the qfac8_transformer vendor in ASCEND_CUSTOM_OPP_PATH; missing {sorted(required)}')


def load_qfa_ops(package):
    import torch

    if package == OPS_C8_PACKAGE:
        return _ops_transformer_c8()
    module = importlib.import_module(package)
    if package == 'flashinfer':
        return FlashInferC4(module)
    return torch.ops.cann_ops_transformer
