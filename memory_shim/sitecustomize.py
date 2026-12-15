"""Memory shim for the Maraghi build sandbox (1993MB RAM, no swap).

Python imports `sitecustomize` automatically at interpreter start, so putting
this directory first on PYTHONPATH is enough to apply everything below:

    PYTHONPATH=/path/to/repo/memory_shim python3 scripts/align_surah.py ...

What it does
  1. Pins BLAS / OpenMP / CTranslate2 to one thread. Whisper on a small box
     spends memory per thread and gains almost nothing from more than one.
  2. Reduces the glibc malloc arena count, which is the usual cause of a
     steady RSS creep when decoding long audio.
  3. Optionally caps the process address space, but only when the caller asks
     for it with MARAGHI_MEM_CAP_MB (a hard cap can break legitimate mmap of
     large files, so it is never applied by default).

Nothing here touches audio, the model or the output files.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CT2_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

_cap_mb = os.environ.get("MARAGHI_MEM_CAP_MB")
if _cap_mb:
    try:
        import resource

        cap = int(_cap_mb) * 1024 * 1024
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if soft == resource.RLIM_INFINITY or soft > cap:
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    except (ImportError, ValueError, OSError):
        pass
