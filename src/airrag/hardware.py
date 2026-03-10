"""GPU auto-detection and hardware profiling. No torch dependency."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass


@dataclass
class GPUInfo:
    available: bool
    n_gpu_layers: int  # 0 = CPU only, 99 = all layers on GPU
    name: str = "none"
    vram_mb: int = 0

    @property
    def recommended_model_size(self) -> str:
        """Recommend model size based on available VRAM."""
        if self.vram_mb >= 8000:
            return "7B"
        elif self.vram_mb >= 5000:
            return "7B"  # Q4_K_M 7B fits in ~5GB
        elif self.vram_mb >= 3000:
            return "4B"
        elif self.vram_mb > 0:
            return "1B"
        return "4B"  # CPU fallback — 4B is manageable

    def summary(self) -> str:
        if not self.available:
            return "No GPU detected — running on CPU"
        return f"GPU: {self.name} ({self.vram_mb}MB VRAM) — recommend {self.recommended_model_size} model"


def detect_gpu() -> GPUInfo:
    """Detect GPU without importing torch. Tries multiple methods."""

    # Method 1: nvidia-smi (works on Windows + Linux with NVIDIA drivers)
    info = _try_nvidia_smi()
    if info:
        return info

    # Method 2: Check if llama-cpp-python has GPU support compiled in
    info = _try_llama_cpp_check()
    if info:
        return info

    # No GPU found
    return GPUInfo(available=False, n_gpu_layers=0)


def _try_nvidia_smi() -> GPUInfo | None:
    """Query nvidia-smi for GPU info."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            line = result.stdout.strip().split("\n")[0]
            parts = [p.strip() for p in line.split(",")]
            name = parts[0] if len(parts) > 0 else "NVIDIA GPU"
            vram_mb = int(parts[1]) if len(parts) > 1 else 0
            return GPUInfo(
                available=True,
                n_gpu_layers=99,
                name=name,
                vram_mb=vram_mb,
            )
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return None


def _try_llama_cpp_check() -> GPUInfo | None:
    """Check if llama-cpp-python was built with GPU support."""
    try:
        from llama_cpp import llama_supports_gpu_offload

        if llama_supports_gpu_offload():
            return GPUInfo(
                available=True,
                n_gpu_layers=99,
                name="GPU (detected via llama.cpp)",
                vram_mb=0,  # unknown
            )
    except (ImportError, Exception):
        pass
    return None


def resolve_gpu_layers(configured: int) -> int:
    """Resolve n_gpu_layers from config value.

    -1 = auto-detect (default)
     0 = force CPU
    99 = force all GPU
    """
    if configured == -1:
        gpu = detect_gpu()
        return gpu.n_gpu_layers
    return configured
