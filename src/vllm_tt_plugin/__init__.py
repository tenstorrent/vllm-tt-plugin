# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

"""Tenstorrent backend plugin for vLLM."""

# Tune glibc malloc early (before threads spawn and create non-main arenas
# whose 64 MiB HEAP_MAX_SIZE forces 79 MB WAV arrays into mmap/munmap).
try:
    import ctypes as _ctypes

    _libc = _ctypes.CDLL("libc.so.6")
    _libc.mallopt(-8, 1)  # M_ARENA_MAX = 1 (all threads share main brk arena)
    _libc.mallopt(-4, 0)  # M_MMAP_MAX = 0 (avoid mmap/munmap page-fault storms)
    _libc.mallopt(-1, -1)  # M_TRIM_THRESHOLD = -1 (keep brk heap warm)
    _libc.mallopt(-3, 128 * 1024 * 1024)  # M_MMAP_THRESHOLD = 128 MiB
    del _libc, _ctypes
except Exception:
    pass
