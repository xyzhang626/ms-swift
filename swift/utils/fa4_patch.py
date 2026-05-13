# Copyright (c) ModelScope Contributors. All rights reserved.
"""Runtime integration for FlashAttention-4 (CuTeDSL) with Transformers.

Transformers 5.2 ships FA2/FA3 attention interfaces but not FA4. This patch registers
`flash_attention_4` as an AttentionInterface alias and teaches the shared flash attention
lazy importer to load `flash_attn.cute` functions.
"""

from __future__ import annotations

import importlib.util
from functools import wraps

_PATCHED = False


def _patch_fa4_jit_cache_key_normalization() -> None:
    """Normalize scalar tensor values before FA4 JIT cache lookup/hash.

    flash-attn-4 beta can put scalar CUDA tensors into compile keys (observed
    for the SM100 backward single-block booleans when max_seqlen is a tensor).
    Tensor hashing/equality is object-identity based, so identical kernels from
    different transformer layers miss both in-memory and persistent caches.  The
    persistent cache itself is the least invasive place to fix this: normalize
    scalar tensors to Python scalars at __contains__/__getitem__/__setitem__ and
    before computing the on-disk hash.
    """
    import torch
    from flash_attn.cute import cache_utils

    if getattr(cache_utils, '_swift_scalar_key_normalized', False):
        return

    def normalize(obj):
        if isinstance(obj, torch.Tensor) and obj.ndim == 0:
            return obj.item()
        if isinstance(obj, tuple):
            return tuple(normalize(x) for x in obj)
        if isinstance(obj, list):
            return tuple(normalize(x) for x in obj)
        if isinstance(obj, dict):
            return tuple(sorted((normalize(k), normalize(v)) for k, v in obj.items()))
        return obj

    orig_setitem = cache_utils.JITCache.__setitem__
    orig_getitem = cache_utils.JITCache.__getitem__
    orig_contains = cache_utils.JITCache.__contains__
    orig_persistent_key_to_hash = cache_utils.JITPersistentCache._key_to_hash

    def __setitem__(self, key, fn):
        return orig_setitem(self, normalize(key), fn)

    def __getitem__(self, key):
        return orig_getitem(self, normalize(key))

    def __contains__(self, key):
        return orig_contains(self, normalize(key))

    def _key_to_hash(self, key):
        return orig_persistent_key_to_hash(self, normalize(key))

    cache_utils.JITCache.__setitem__ = __setitem__
    cache_utils.JITCache.__getitem__ = __getitem__
    cache_utils.JITCache.__contains__ = __contains__
    cache_utils.JITPersistentCache._key_to_hash = _key_to_hash
    cache_utils._swift_scalar_key_normalized = True


def is_flash_attn_4_available() -> bool:
    return importlib.util.find_spec('flash_attn.cute') is not None


def ensure_flash_attention_4_registered() -> bool:
    """Register/patch Transformers so `attn_implementation='flash_attention_4'` works.

    Returns True when FA4 is importable and the patch was applied (or already applied).
    """
    global _PATCHED
    if _PATCHED:
        return True
    if not is_flash_attn_4_available():
        return False

    import transformers.modeling_flash_attention_utils as mfau
    from transformers.integrations.flash_attention import flash_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    # Let model modules accept the implementation name. Register the public wrapper
    # signature (module, query, key, value, attention_mask, ...), not the raw
    # _flash_attention_forward kernel helper. Vision attention calls use the wrapper API.
    try:
        ALL_ATTENTION_FUNCTIONS.register('flash_attention_4', flash_attention_forward)
    except Exception:
        # Already registered or older interface; direct mapping fallback.
        try:
            ALL_ATTENTION_FUNCTIONS._global_mapping['flash_attention_4'] = flash_attention_forward
        except Exception:
            pass

    if getattr(mfau, '_swift_fa4_patched', False):
        _PATCHED = True
        return True

    original_lazy_imports = mfau._lazy_imports

    @wraps(original_lazy_imports)
    def _lazy_imports_with_fa4(implementation, attention_wrapper=None):
        is_paged = isinstance(implementation, str) and implementation.startswith('paged|')
        base_impl = implementation.split('|', 1)[1] if is_paged else implementation
        if base_impl == 'flash_attention_4':
            from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
            _patch_fa4_jit_cache_key_normalization()
            if is_paged:
                # FA4 paged support is not wired into Transformers here; keep failure explicit.
                raise ValueError('paged|flash_attention_4 is not supported by the ms-swift FA4 patch yet.')
            return flash_attn_func, flash_attn_varlen_func, mfau._pad_input, mfau._unpad_input
        return original_lazy_imports(implementation, attention_wrapper)

    mfau._lazy_imports = _lazy_imports_with_fa4
    mfau._swift_fa4_patched = True
    _PATCHED = True
    return True
