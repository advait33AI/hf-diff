"""
Size Extractor — Estimates disk size, RAM, and VRAM requirements.
"""

from typing import Optional


def extract_size_info(info) -> None:
    """
    Estimate model size and memory requirements.

    Uses parameter count to estimate:
    - Disk size (safetensors/fp32)
    - RAM needed for inference
    - VRAM needed at FP16, INT8, INT4

    Parameters
    ----------
    info : ModelInfo
        Model info object to populate.
    """
    params = info.num_parameters
    if params is None:
        return

    # ── Disk size estimation ──────────────────────────────────
    # FP32: 4 bytes per param, FP16: 2 bytes, safetensors ≈ FP16 usually
    fp32_size_mb = (params * 4) / (1024 ** 2)
    fp16_size_mb = (params * 2) / (1024 ** 2)

    # If safetensors file exists, it's typically FP16 or BF16
    if info.has_safetensors:
        info.safetensors_size_mb = round(fp16_size_mb, 1)
    else:
        info.safetensors_size_mb = round(fp32_size_mb, 1)

    # ── RAM estimation ────────────────────────────────────────
    # RAM ≈ model weights + overhead (~20% for KV cache, activations)
    info.estimated_ram_mb = round(fp16_size_mb * 1.2, 1)

    # ── VRAM estimation ───────────────────────────────────────
    # FP16: 2 bytes/param + ~25% overhead for activations/KV cache
    info.estimated_vram_fp16_mb = round((params * 2) / (1024 ** 2) * 1.25, 1)

    # INT8: 1 byte/param + overhead
    info.estimated_vram_int8_mb = round((params * 1) / (1024 ** 2) * 1.25, 1)

    # INT4: 0.5 bytes/param + overhead
    info.estimated_vram_int4_mb = round((params * 0.5) / (1024 ** 2) * 1.25, 1)
