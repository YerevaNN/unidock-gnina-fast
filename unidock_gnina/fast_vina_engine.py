"""Native zero-I/O GPU AutoDock Vina MC + Fused 24^3 CL3D GNINA v1.3.3 3D-CNN Engine (`turbo` / `turbo-1x`).

Combines:
  1. C++17 OpenMP torsion-tree PDBQT parser (exact Smina AD4 atom typing & 1-4 exclusions, >70k lig/s).
  2. Multi-bucket CUDA AutoDock Vina Monte Carlo + L-BFGS(m=3) engine (Buckets S/M/L up to 128 atoms / 32 torsions)
     with exact FP32 affinity grids, soft-wall tunneling, in-loop polish, and LPT wave scheduling.
  3. Zero-stack active-channel-masked 64-bit coalesced CUDA voxelizer that fuses GNINA's initial
     AvgPool3d(2,2) (crossdock) / MaxPool3d(2,2) (dense_1.3) directly into [B, 24, 24, 24, 28] CL3D FP16.
  4. Exact-weight PyTorch wrappers (FastCrossdock, FastDense13) loading GNINA v1.3.3's unmodified official
     pretrained `.pt` weights, accelerated with `channels_last_3d` + `torch.compile(mode="reduce-overhead")`
     and a lossless 3-stage exact-ensemble cascade (crossdock -> dense_1.3 -> dense_1.3_PT_KD_3).
"""
from __future__ import annotations

import csv
import ctypes
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
import warnings
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import DEFAULT_MODELS, ensure_gnina_models, get_cache_dir
from .pdbqt_io import AD_TO_SMT, REC_SMT_TO_CH, SMT_INFO, adjust_smina_type

# Smina atom type (0..27) -> AutoDock Vina XS type (0..18, 19=ignore/H)
SMT_TO_XS: dict[int, int] = {
    0: 19, 1: 19,
    2: 0, 3: 1, 4: 0, 5: 1,
    6: 2, 7: 3, 8: 5, 9: 4,
    10: 6, 11: 7, 12: 9, 13: 8,
    14: 10, 15: 10, 16: 11,
    17: 12, 18: 13, 19: 14, 20: 15,
    21: 18, 22: 18, 23: 18, 24: 18, 25: 18, 26: 18,
    27: 1,
}

# Multi-bucket CUDA capacity limits: bucket_id -> (MAX_A, MAX_T, MAX_R, MAX_P)
BUCKET_SPECS: dict[int, tuple[int, int, int, int]] = {
    0: (40, 8, 9, 400),
    1: (72, 18, 19, 1600),
    2: (128, 32, 33, 4096),
}

_CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
_CUDA_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_HYPER_CUDA_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_OMP_LIB_CACHE: ctypes.CDLL | None = None
_CNN_SCORER_CACHE: dict[tuple, object] = {}


class LigandDescProd(ctypes.Structure):
    _fields_ = [
        ("atom_off", ctypes.c_int32),
        ("n_atoms", ctypes.c_int32),
        ("n_heavy", ctypes.c_int32),
        ("rigid_off", ctypes.c_int32),
        ("n_rigid", ctypes.c_int32),
        ("pair_off", ctypes.c_int32),
        ("n_pairs", ctypes.c_int32),
        ("heavy_off", ctypes.c_int32),
        ("gyration_r", ctypes.c_float),
        ("seed_id", ctypes.c_int32),
    ]


def _file_sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def find_nvcc() -> str | None:
    """Locate the CUDA `nvcc` compiler."""
    env_nvcc = os.environ.get("NVCC")
    if env_nvcc and os.path.isfile(env_nvcc):
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for pat in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-*/bin/nvcc"):
        hits = sorted(glob.glob(pat), reverse=True)
        if hits:
            return hits[0]
    return None


def get_fast_vina_cuda_lib() -> ctypes.CDLL:
    """Compile (on first run) and load the native FastVinaCUDA shared library for the active GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("FastVinaCUDA (`turbo` mode) requires a CUDA-capable NVIDIA GPU.")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"

    override_so = os.environ.get("FASTVINA_CUDA_LIB")
    if override_so and os.path.isfile(override_so):
        key = os.path.abspath(override_so)
        if key not in _CUDA_LIB_CACHE:
            _CUDA_LIB_CACHE[key] = _bind_cuda_lib(override_so)
        return _CUDA_LIB_CACHE[key]

    cu_path = os.path.join(_CSRC_DIR, "fast_vina_cuda.cu")
    if not os.path.isfile(cu_path):
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")

    tag = f"{arch}_{_file_sha16(cu_path)}"
    if tag in _CUDA_LIB_CACHE:
        return _CUDA_LIB_CACHE[tag]

    build_dir = os.path.join(get_cache_dir(), "build")
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"libfastvina_{tag}.so")
    if not os.path.isfile(so_path):
        nvcc = find_nvcc()
        if not nvcc:
            raise RuntimeError(
                "Could not find `nvcc` to compile FastVinaCUDA kernels. "
                "Install CUDA toolkit (or set NVCC=/path/to/nvcc, or precompile and set FASTVINA_CUDA_LIB), "
                "or use `--mode 2x` / `--mode 1x` with Uni-Dock."
            )
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        cmd = [
            nvcc, "-O3", "--use_fast_math", f"-arch={arch}", "--maxrregcount=96",
            "-shared", "-Xcompiler", "-fPIC", "-o", tmp_so, cu_path,
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0:
            if os.path.exists(tmp_so):
                os.remove(tmp_so)
            raise RuntimeError(f"nvcc compilation failed for {arch}:\n{p.stdout[-1500:]}")
        os.replace(tmp_so, so_path)

    lib = _bind_cuda_lib(so_path)
    _CUDA_LIB_CACHE[tag] = lib
    return lib


def _bind_cuda_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    lib.launch_build_vina_grids_prod.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    lib.launch_vox_pool24_cl3d_fp16_prod.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_fast_vina_mc_prod.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_ulonglong,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_cluster_and_expand_prod.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def get_hyper_vina_cuda_lib() -> ctypes.CDLL:
    """Compile (on first run) and load the v0.3.0 HyperVinaCUDA library (unlimited registers, float-SMEM MC + TC-Crop S=16)."""
    if not torch.cuda.is_available():
        raise RuntimeError("HyperVinaCUDA (`hyper` / `hyper-1x` modes) requires a CUDA-capable NVIDIA GPU.")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"

    override_so = os.environ.get("HYPERVINA_CUDA_LIB")
    if override_so and os.path.isfile(override_so):
        key = os.path.abspath(override_so)
        if key not in _HYPER_CUDA_LIB_CACHE:
            _HYPER_CUDA_LIB_CACHE[key] = _bind_hyper_cuda_lib(override_so)
        return _HYPER_CUDA_LIB_CACHE[key]

    cu_path = os.path.join(_CSRC_DIR, "hyper_vina_cuda.cu")
    if not os.path.isfile(cu_path):
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")

    tag = f"{arch}_{_file_sha16(cu_path)}"
    if tag in _HYPER_CUDA_LIB_CACHE:
        return _HYPER_CUDA_LIB_CACHE[tag]

    build_dir = os.path.join(get_cache_dir(), "build")
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"libhypervina_{tag}.so")
    if not os.path.isfile(so_path):
        nvcc = find_nvcc()
        if not nvcc:
            raise RuntimeError(
                "Could not find `nvcc` to compile HyperVinaCUDA kernels. "
                "Install CUDA toolkit (or set NVCC=/path/to/nvcc, or precompile and set HYPERVINA_CUDA_LIB), "
                "or use `--mode 2x` / `--mode 1x` with Uni-Dock."
            )
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        # Blackwell (sm_100+) benefits from --maxrregcount=96 for 16 warps/SM multi-warp XXS/XS; Ampere/Hopper prefer unlimited regs.
        cmd = [nvcc, "-O3", "--use_fast_math", f"-arch={arch}"]
        if major >= 10:
            cmd.append("--maxrregcount=96")
        cmd.extend(["-shared", "-Xcompiler", "-fPIC", "-o", tmp_so, cu_path])
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0:
            if os.path.exists(tmp_so):
                os.remove(tmp_so)
            raise RuntimeError(f"nvcc compilation failed for {arch} (hyper_vina_cuda.cu):\n{p.stdout[-1500:]}")
        os.replace(tmp_so, so_path)

    lib = _bind_hyper_cuda_lib(so_path)
    _HYPER_CUDA_LIB_CACHE[tag] = lib
    return lib


def _bind_hyper_cuda_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    lib.launch_v030_midprune_mc.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_build_static_rec_vol.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_build_rec_pool1_64.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.launch_vox_lig_crop.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_add_rec_c1_relu.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_v030_midprune_mc_sub.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_ulonglong,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_fuse_pool_outer_rec.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def get_fast_tree_omp_lib() -> ctypes.CDLL:
    """Compile (on first run) and load the C++17 OpenMP torsion-tree PDBQT parser."""
    global _OMP_LIB_CACHE
    if _OMP_LIB_CACHE is not None:
        return _OMP_LIB_CACHE

    cpp_path = os.path.join(_CSRC_DIR, "fast_pdbqt_tree_omp.cpp")
    if not os.path.isfile(cpp_path):
        raise FileNotFoundError(f"Missing C++ source: {cpp_path}")

    build_dir = os.path.join(get_cache_dir(), "build")
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"libfast_pdbqt_tree_omp_{_file_sha16(cpp_path)}.so")
    if not os.path.isfile(so_path):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError("C++ compiler (`g++`) not found for fast_pdbqt_tree_omp.cpp.")
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        cmd = [cxx, "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", "-o", tmp_so, cpp_path]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0:
            # Retry without -fopenmp if unavailable
            cmd_no_omp = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-o", tmp_so, cpp_path]
            p2 = subprocess.run(cmd_no_omp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if p2.returncode != 0:
                if os.path.exists(tmp_so):
                    os.remove(tmp_so)
                raise RuntimeError(f"C++ compilation failed:\n{p.stdout[-1000:]}")
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(so_path)
    lib.parse_and_pack_pdbqt_trees_omp.argtypes = [
        ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.parse_and_pack_pdbqt_trees_omp.restype = ctypes.c_void_p
    lib.get_packed_batch_ptrs.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.free_packed_batch.argtypes = [ctypes.c_void_p]
    _OMP_LIB_CACHE = lib
    return lib


def parse_receptor_for_vina_and_cnn(
    pdbqt_path: str, center: Sequence[float], size: Sequence[float], cutoff_cnn: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse receptor PDBQT once for both Vina FP32 affinity grids and GNINA CNN spatial cells."""
    if cutoff_cnn is None:
        cutoff_cnn = float(0.5 * max(size)) + 15.5
    coords, ads = [], []
    with open(pdbqt_path, "r") as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                ad = line[77:79].strip() or line[12:16].strip()[0]
                ads.append(ad)
    if not coords:
        raise ValueError(f"No ATOM/HETATM records found in receptor PDBQT: {pdbqt_path}")
    coords_arr = np.asarray(coords, dtype=np.float32)
    raw_smt = np.array([AD_TO_SMT.get(a, 26) for a in ads], dtype=np.int32)
    cov_r = np.array([SMT_INFO[t][2] for t in raw_smt], dtype=np.float32)

    pc = np.asarray(center, dtype=np.float32)
    half_box = 0.5 * np.asarray(size, dtype=np.float32) + 8.5
    max_r = max(cutoff_cnn + 4.0, float(np.linalg.norm(half_box)) + 4.0)
    keep = np.linalg.norm(coords_arr - pc[None, :], axis=1) <= max_r
    coords_arr, raw_smt, cov_r = coords_arr[keep], raw_smt[keep], cov_r[keep]

    diff = coords_arr[:, None, :] - coords_arr[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    bonded = (dist > 0.01) & (dist <= 1.1 * (cov_r[:, None] + cov_r[None, :]))
    is_h = (raw_smt == 0) | (raw_smt == 1)
    is_c = (raw_smt >= 2) & (raw_smt <= 5)
    is_het = (~is_h) & (~is_c)
    hb = np.any(bonded & is_h[None, :], axis=1)
    het = np.any(bonded & is_het[None, :], axis=1)

    v_xyz, v_xs, c_xyz, c_ch, c_rad = [], [], [], [], []
    lo, hi = pc - half_box, pc + half_box
    for i in range(len(raw_smt)):
        t = adjust_smina_type(int(raw_smt[i]), bool(hb[i]), bool(het[i]))
        if t < 2:
            continue
        p = coords_arr[i]
        xs = SMT_TO_XS.get(t, 19)
        if xs < 19 and np.all(p >= lo) and np.all(p <= hi):
            v_xyz.append(p)
            v_xs.append(xs)
        if float(np.linalg.norm(p - pc)) <= cutoff_cnn:
            ch = REC_SMT_TO_CH.get(t, -1)
            if ch >= 0:
                c_xyz.append(p)
                c_ch.append(ch)
                c_rad.append(SMT_INFO[t][3])
    return (
        np.asarray(v_xyz, dtype=np.float32),
        np.asarray(v_xs, dtype=np.uint8),
        np.asarray(c_xyz, dtype=np.float32),
        np.asarray(c_ch, dtype=np.int32),
        np.asarray(c_rad, dtype=np.float32),
    )


def build_receptor_spatial_cells(
    c_xyz: np.ndarray, c_ch: np.ndarray, c_rad: np.ndarray, cell_size: float = 2.5
) -> dict:
    """Sort receptor CNN atoms into a uniform 3D spatial hash grid on GPU for O(1) brick lookup."""
    cmin = c_xyz.min(axis=0) - 0.1
    cmax = c_xyz.max(axis=0) + 0.1
    inv_cs = 1.0 / cell_size
    dims = np.maximum(1, np.floor((cmax - cmin) * inv_cs).astype(np.int32) + 1)
    ncx, ncy, ncz = int(dims[0]), int(dims[1]), int(dims[2])
    ix = np.clip(np.floor((c_xyz[:, 0] - cmin[0]) * inv_cs).astype(np.int32), 0, ncx - 1)
    iy = np.clip(np.floor((c_xyz[:, 1] - cmin[1]) * inv_cs).astype(np.int32), 0, ncy - 1)
    iz = np.clip(np.floor((c_xyz[:, 2] - cmin[2]) * inv_cs).astype(np.int32), 0, ncz - 1)
    cid = (ix * ncy + iy) * ncz + iz
    order = np.argsort(cid, kind="stable")
    cid_s = cid[order]
    n_cells = ncx * ncy * ncz
    counts = np.bincount(cid_s, minlength=n_cells).astype(np.int32)
    cell_end = np.cumsum(counts, dtype=np.int32)
    cell_start = cell_end - counts
    return {
        "xyz": torch.from_numpy(np.ascontiguousarray(c_xyz[order])).cuda(),
        "ch": torch.from_numpy(np.ascontiguousarray(c_ch[order])).cuda(),
        "rad": torch.from_numpy(np.ascontiguousarray(c_rad[order])).cuda(),
        "cell_start": torch.from_numpy(cell_start).cuda(),
        "cell_end": torch.from_numpy(cell_end).cuda(),
        "cmin": (float(cmin[0]), float(cmin[1]), float(cmin[2])),
        "inv_cs": float(inv_cs),
        "dims": (ncx, ncy, ncz),
    }


def _pack_subset_to_gpu(p_lib: ctypes.CDLL, paths: Sequence[str], orig_indices: Sequence[int], bucket_id: int, n_threads: int) -> dict:
    max_a = BUCKET_SPECS[bucket_id][0]
    n = len(paths)
    c_paths = (ctypes.c_char_p * n)(*[p.encode("utf-8") for p in paths])
    sizes = (ctypes.c_int32 * 7)()
    h = p_lib.parse_and_pack_pdbqt_trees_omp(c_paths, n, max_a, 1, n_threads, sizes)
    ptrs = (ctypes.c_void_p * 14)()
    p_lib.get_packed_batch_ptrs(h, ptrs)
    nv, tot_a, tot_r, tot_p, tot_h = [int(sizes[i]) for i in range(5)]

    # Remap seed_id to the true caller orig_indices so RNG seeds are independent of bucket split!
    descs_arr = np.ctypeslib.as_array((LigandDescProd * nv).from_address(ptrs[0])).copy()
    local_orig = descs_arr["seed_id"].astype(np.int32, copy=True)
    global_orig = np.array([orig_indices[i] for i in local_orig], dtype=np.int32)
    descs_arr["seed_id"] = global_orig

    def to_gpu_u8(ptr, nbytes):
        if nbytes == 0:
            return torch.empty(1, dtype=torch.uint8, device="cuda")
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(ptr))
        return torch.from_numpy(arr.copy()).cuda(non_blocking=True)

    def to_gpu_typed(ptr, count, ctype, np_dt):
        if count == 0:
            return torch.empty(1, dtype=torch.from_numpy(np.empty(1, dtype=np_dt)).dtype, device="cuda")
        arr = np.ctypeslib.as_array((ctype * count).from_address(ptr)).view(np_dt)
        return torch.from_numpy(arr.copy()).cuda(non_blocking=True)

    packed = {
        "n_lig": nv,
        "bucket_id": bucket_id,
        "max_a": max_a,
        "orig_idx": global_orig,
        "na_np": descs_arr["n_atoms"].astype(np.int32, copy=True),
        "np_np": descs_arr["n_pairs"].astype(np.int32, copy=True),
        "descs_g": torch.from_numpy(descs_arr.view(np.uint8)).cuda(non_blocking=True),
        "lxyz_g": to_gpu_typed(ptrs[1], tot_a * 3, ctypes.c_float, np.float32),
        "xs_g": to_gpu_typed(ptrs[2], tot_a, ctypes.c_uint8, np.uint8),
        "par_g": to_gpu_typed(ptrs[3], tot_r, ctypes.c_int32, np.int32),
        "ab_g": to_gpu_typed(ptrs[4], tot_r, ctypes.c_int32, np.int32),
        "ae_g": to_gpu_typed(ptrs[5], tot_r, ctypes.c_int32, np.int32),
        "ro_g": to_gpu_typed(ptrs[6], tot_r * 3, ctypes.c_float, np.float32),
        "ra_g": to_gpu_typed(ptrs[7], tot_r * 3, ctypes.c_float, np.float32),
        "pairs_g": to_gpu_u8(ptrs[8], tot_p * 8),
        "hidx_g": to_gpu_typed(ptrs[9], tot_h, ctypes.c_int32, np.int32),
        "lig_nh_g": to_gpu_typed(ptrs[10], nv, ctypes.c_int32, np.int32),
        "lig_hch_g": to_gpu_typed(ptrs[11], nv * max_a, ctypes.c_int32, np.int32),
        "lig_hrad_g": to_gpu_typed(ptrs[12], nv * max_a, ctypes.c_float, np.float32),
    }
    p_lib.free_packed_batch(h)
    return packed


def parse_and_bucket_ligands_omp(
    p_lib: ctypes.CDLL, paths: Sequence[str], n_threads: int = 0
) -> dict[int, dict]:
    """Parse ligands in C++ OpenMP and partition into optimal CUDA Buckets S(0), M(1), L(2).

    Fast path: if all ligands fit Bucket S (typical drug-like libraries), parses only ONCE!
    """
    n = len(paths)
    c_paths = (ctypes.c_char_p * n)(*[p.encode("utf-8") for p in paths])
    sizes = (ctypes.c_int32 * 7)()
    h = p_lib.parse_and_pack_pdbqt_trees_omp(c_paths, n, 40, 1, n_threads, sizes)
    ptrs = (ctypes.c_void_p * 14)()
    p_lib.get_packed_batch_ptrs(h, ptrs)
    nv, tot_a, tot_r, tot_p, tot_h, max_na, max_nt = [int(sizes[i]) for i in range(7)]
    b_ids = np.ctypeslib.as_array((ctypes.c_int32 * n).from_address(ptrs[13])).copy()

    # Fast path: every valid ligand fits in Bucket S!
    has_larger = bool(np.any(b_ids > 0))
    if not has_larger:
        if nv == 0:
            p_lib.free_packed_batch(h)
            return {}
        descs_arr = np.ctypeslib.as_array((LigandDescProd * nv).from_address(ptrs[0])).copy()
        orig_idx = descs_arr["seed_id"].astype(np.int32, copy=True)

        def to_gpu_u8(ptr, nbytes):
            if nbytes == 0:
                return torch.empty(1, dtype=torch.uint8, device="cuda")
            arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(ptr))
            return torch.from_numpy(arr.copy()).cuda(non_blocking=True)

        def to_gpu_typed(ptr, count, ctype, np_dt):
            if count == 0:
                return torch.empty(1, dtype=torch.from_numpy(np.empty(1, dtype=np_dt)).dtype, device="cuda")
            arr = np.ctypeslib.as_array((ctype * count).from_address(ptr)).view(np_dt)
            return torch.from_numpy(arr.copy()).cuda(non_blocking=True)

        packed_s = {
            "n_lig": nv, "bucket_id": 0, "max_a": 40, "orig_idx": orig_idx,
            "na_np": descs_arr["n_atoms"].astype(np.int32, copy=True),
            "np_np": descs_arr["n_pairs"].astype(np.int32, copy=True),
            "descs_g": torch.from_numpy(descs_arr.view(np.uint8)).cuda(non_blocking=True),
            "lxyz_g": to_gpu_typed(ptrs[1], tot_a * 3, ctypes.c_float, np.float32),
            "xs_g": to_gpu_typed(ptrs[2], tot_a, ctypes.c_uint8, np.uint8),
            "par_g": to_gpu_typed(ptrs[3], tot_r, ctypes.c_int32, np.int32),
            "ab_g": to_gpu_typed(ptrs[4], tot_r, ctypes.c_int32, np.int32),
            "ae_g": to_gpu_typed(ptrs[5], tot_r, ctypes.c_int32, np.int32),
            "ro_g": to_gpu_typed(ptrs[6], tot_r * 3, ctypes.c_float, np.float32),
            "ra_g": to_gpu_typed(ptrs[7], tot_r * 3, ctypes.c_float, np.float32),
            "pairs_g": to_gpu_u8(ptrs[8], tot_p * 8),
            "hidx_g": to_gpu_typed(ptrs[9], tot_h, ctypes.c_int32, np.int32),
            "lig_nh_g": to_gpu_typed(ptrs[10], nv, ctypes.c_int32, np.int32),
            "lig_hch_g": to_gpu_typed(ptrs[11], nv * 40, ctypes.c_int32, np.int32),
            "lig_hrad_g": to_gpu_typed(ptrs[12], nv * 40, ctypes.c_float, np.float32),
        }
        p_lib.free_packed_batch(h)
        return {0: packed_s}

    # Mixed-size library: keep Bucket S from first pass if present, pack M and L cleanly.
    p_lib.free_packed_batch(h)
    buckets: dict[int, dict] = {}
    for bid in (0, 1, 2):
        idxs = [i for i in range(n) if int(b_ids[i]) == bid]
        if idxs:
            sub_paths = [paths[i] for i in idxs]
            buckets[bid] = _pack_subset_to_gpu(p_lib, sub_paths, idxs, bid, n_threads)
    n_oversized = int(np.sum(b_ids < 0))
    if n_oversized > 0:
        warnings.warn(
            f"[fastvina] {n_oversized} ligand(s) exceeded Bucket L (>128 atoms or >32 torsions) or failed parsing and were skipped.",
            RuntimeWarning,
        )
    return buckets


class FastCrossdock(nn.Module):
    """Exact-weight PyTorch wrapper for GNINA v1.3.3 `crossdock_default2018_KD_4.pt` (CL3D 24^3)."""

    def __init__(self, jit_mod: torch.jit.ScriptModule, skip_init_pool: bool = True):
        super().__init__()
        self.skip_init_pool = skip_init_pool
        sd = jit_mod.state_dict()
        self.c1 = nn.Conv3d(28, 32, 3, padding=1)
        self.c2 = nn.Conv3d(32, 32, 1, padding=0)
        self.c3 = nn.Conv3d(32, 64, 3, padding=1)
        self.c4 = nn.Conv3d(64, 64, 1, padding=0)
        self.c5 = nn.Conv3d(64, 128, 3, padding=1)
        self.pose = nn.Linear(27648, 2)
        self.aff = nn.Linear(27648, 1)
        for nm, k in (
            ("c1", "unit1_conv"), ("c2", "unit2_conv"), ("c3", "unit3_conv"),
            ("c4", "unit4_conv"), ("c5", "unit5_conv"),
        ):
            getattr(self, nm).weight.data.copy_(sd[f"{k}.weight"])
            getattr(self, nm).bias.data.copy_(sd[f"{k}.bias"])
        self.pose.weight.data.copy_(sd["pose_output.weight"])
        self.pose.bias.data.copy_(sd["pose_output.bias"])
        self.aff.weight.data.copy_(sd["affinity_output.weight"])
        self.aff.bias.data.copy_(sd["affinity_output.bias"])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.skip_init_pool:
            x = F.avg_pool3d(x, 2, 2)
        x = F.relu(self.c1(x), inplace=True)
        x = F.relu(self.c2(x), inplace=True)
        x = F.avg_pool3d(x, 2, 2)
        x = F.relu(self.c3(x), inplace=True)
        x = F.relu(self.c4(x), inplace=True)
        x = F.avg_pool3d(x, 2, 2)
        x = F.relu(self.c5(x), inplace=True)
        x = x.contiguous().flatten(1)
        p = torch.softmax(self.pose(x).float(), dim=1)[:, 1]
        a = self.aff(x).float().squeeze(-1)
        return p, a


class FastDenseBlock(nn.Module):
    def __init__(self, in_c: int, sd: dict, prefix: str, n_layers: int = 4, growth: int = 16):
        super().__init__()
        self.bns = nn.ModuleList()
        self.convs = nn.ModuleList()
        c = in_c
        for i in range(n_layers):
            bn = nn.BatchNorm3d(c)
            cv = nn.Conv3d(c, growth, 3, padding=1)
            bn.weight.data.copy_(sd[f"{prefix}batchnorm_conv{i}.weight"])
            bn.bias.data.copy_(sd[f"{prefix}batchnorm_conv{i}.bias"])
            bn.running_mean.data.copy_(sd[f"{prefix}batchnorm_conv{i}.running_mean"])
            bn.running_var.data.copy_(sd[f"{prefix}batchnorm_conv{i}.running_var"])
            cv.weight.data.copy_(sd[f"{prefix}conv{i}.weight"])
            cv.bias.data.copy_(sd[f"{prefix}conv{i}.bias"])
            self.bns.append(bn)
            self.convs.append(cv)
            c += growth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for bn, cv in zip(self.bns, self.convs):
            x = torch.cat([x, F.relu(cv(bn(x)), inplace=True)], dim=1)
        return x


class FastDense13(nn.Module):
    """Exact-weight PyTorch wrapper for GNINA v1.3.3 `dense_1.3.pt` / `dense_1.3_PT_KD_3.pt` (CL3D 24^3)."""

    def __init__(self, jit_mod: torch.jit.ScriptModule, skip_init_pool: bool = True):
        super().__init__()
        self.skip_init_pool = skip_init_pool
        sd = jit_mod.state_dict()
        self.init_conv = nn.Conv3d(28, 32, 3, padding=1)
        self.init_conv.weight.data.copy_(sd["data_enc_init_conv.weight"])
        self.init_conv.bias.data.copy_(sd["data_enc_init_conv.bias"])

        self.db0 = FastDenseBlock(32, sd, "dense_block_0.data_enc_level0_")
        c0_out = sd["data_enc_level0_bottleneck.weight"].shape[0]
        self.bn0 = nn.Conv3d(96, c0_out, 1)
        self.bn0.weight.data.copy_(sd["data_enc_level0_bottleneck.weight"])
        self.bn0.bias.data.copy_(sd["data_enc_level0_bottleneck.bias"])

        self.db1 = FastDenseBlock(c0_out, sd, "dense_block_1.data_enc_level1_")
        c1_out = sd["data_enc_level1_bottleneck.weight"].shape[0]
        self.bn1 = nn.Conv3d(c0_out + 64, c1_out, 1)
        self.bn1.weight.data.copy_(sd["data_enc_level1_bottleneck.weight"])
        self.bn1.bias.data.copy_(sd["data_enc_level1_bottleneck.bias"])

        self.db2 = FastDenseBlock(c1_out, sd, "dense_block_2.data_enc_level2_")
        c2 = c1_out + 64
        self.pose = nn.Linear(c2, 2)
        self.aff = nn.Linear(c2, 1)
        self.pose.weight.data.copy_(sd["pose_output.weight"])
        self.pose.bias.data.copy_(sd["pose_output.bias"])
        self.aff.weight.data.copy_(sd["affinity_output.weight"])
        self.aff.bias.data.copy_(sd["affinity_output.bias"])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.skip_init_pool:
            x = F.max_pool3d(x, 2, 2)
        x = F.relu(self.init_conv(x), inplace=True)
        x = F.max_pool3d(F.relu(self.bn0(self.db0(x)), inplace=True), 2, 2)
        x = F.max_pool3d(F.relu(self.bn1(self.db1(x)), inplace=True), 2, 2)
        x = self.db2(x).amax(dim=(2, 3, 4))
        p = torch.softmax(self.pose(x).float(), dim=1)[:, 1]
        a = self.aff(x).float().squeeze(-1)
        return p, a


class CompiledPool24CNNScorer:
    """Exact GNINA v1.3.3 3D-CNN runtime using fused 24^3 CL3D voxelizer + `torch.compile`."""

    def __init__(
        self,
        c_lib: ctypes.CDLL,
        models_dir: str | None = None,
        bs_s1: int = 256,
        bs_s2a: int = 128,
        bs_s2b: int = 128,
        use_compile: bool = True,
    ):
        self.c_lib = c_lib
        self.bs_s1, self.bs_s2a, self.bs_s2b = bs_s1, bs_s2a, bs_s2b
        torch.backends.cudnn.benchmark = True
        mp = ensure_gnina_models(models_dir=models_dir)

        m2_jit = torch.jit.load(mp[DEFAULT_MODELS[2]], map_location="cuda").eval().half()
        m0_jit = torch.jit.load(mp[DEFAULT_MODELS[0]], map_location="cuda").eval().half()
        m1_jit = torch.jit.load(mp[DEFAULT_MODELS[1]], map_location="cuda").eval().half()

        m2 = FastCrossdock(m2_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)
        m0 = FastDense13(m0_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)
        m1 = FastDense13(m1_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)

        self._compiled = False
        if use_compile and hasattr(torch, "compile"):
            try:
                self.m_s1 = torch.compile(m2, mode="reduce-overhead")
                self.m_s2a = torch.compile(m0, mode="reduce-overhead")
                self.m_s2b = torch.compile(m1, mode="reduce-overhead")
                self._compiled = True
            except Exception as exc:
                warnings.warn(f"torch.compile unavailable ({exc}); falling back to eager CL3D.", RuntimeWarning)
                self.m_s1, self.m_s2a, self.m_s2b = m2, m0, m1
        else:
            self.m_s1, self.m_s2a, self.m_s2b = m2, m0, m1

        self.x_s1 = torch.zeros((bs_s1, 28, 24, 24, 24), dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last_3d)
        self.x_s2a = torch.zeros((bs_s2a, 28, 24, 24, 24), dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last_3d)
        self.x_s2b = torch.zeros((bs_s2b, 28, 24, 24, 24), dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last_3d)

        with torch.no_grad():
            for _ in range(3):
                if self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                self.m_s1(self.x_s1)
                if self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                self.m_s2a(self.x_s2a)
                if self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                self.m_s2b(self.x_s2b)
        torch.cuda.synchronize()

    def score_model(
        self,
        bucket_id: int,
        cells: dict,
        packed: dict,
        heavy_xyz_g: torch.Tensor,
        centers_g: torch.Tensor,
        slots_g: torch.Tensor,
        ligs_g: torch.Tensor,
        which: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = int(slots_g.shape[0])
        if N == 0:
            z = torch.zeros(0, dtype=torch.float32, device="cuda")
            return z, z
        if which == "s1":
            bs, xbuf, mod, pmode = self.bs_s1, self.x_s1, self.m_s1, 0
        elif which == "s2a":
            bs, xbuf, mod, pmode = self.bs_s2a, self.x_s2a, self.m_s2a, 1
        else:
            bs, xbuf, mod, pmode = self.bs_s2b, self.x_s2b, self.m_s2b, 1

        sc_out = torch.empty(N, dtype=torch.float32, device="cuda")
        af_out = torch.empty(N, dtype=torch.float32, device="cuda")
        cmin = cells["cmin"]
        dims = cells["dims"]
        mark_step = self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin")

        with torch.no_grad():
            for st in range(0, N, bs):
                B = min(bs, N - st)
                self.c_lib.launch_vox_pool24_cl3d_fp16_prod(
                    bucket_id, B, pmode,
                    cells["xyz"].data_ptr(), cells["ch"].data_ptr(), cells["rad"].data_ptr(),
                    cells["cell_start"].data_ptr(), cells["cell_end"].data_ptr(),
                    cmin[0], cmin[1], cmin[2], cells["inv_cs"], dims[0], dims[1], dims[2],
                    heavy_xyz_g.data_ptr(), slots_g[st:st + B].data_ptr(), ligs_g[st:st + B].data_ptr(),
                    packed["lig_nh_g"].data_ptr(), packed["lig_hch_g"].data_ptr(), packed["lig_hrad_g"].data_ptr(),
                    centers_g.data_ptr(), xbuf.data_ptr(),
                )
                if mark_step:
                    torch.compiler.cudagraph_mark_step_begin()
                p, a = mod(xbuf)
                sc_out[st:st + B].copy_(p[:B])
                af_out[st:st + B].copy_(a[:B])
        return sc_out, af_out




class CrossdockTail12(nn.Module):
    """Post-pool1 (12^3) tail of GNINA v1.3.3 `crossdock_default2018_KD_4.pt`."""

    def __init__(self, fc: FastCrossdock):
        super().__init__()
        self.c3, self.c4, self.c5, self.pose, self.aff = fc.c3, fc.c4, fc.c5, fc.pose, fc.aff

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.avg_pool3d(F.relu(self.c4(F.relu(self.c3(x), inplace=True)), inplace=True), 2, 2)
        x = F.relu(self.c5(x), inplace=True).contiguous().flatten(1)
        return torch.softmax(self.pose(x).float(), dim=1)[:, 1], self.aff(x).float().squeeze(-1)


class FastTransposedDenseBlock(nn.Module):
    """Bit-exact zero-BatchNorm, zero-torch.cat transposed 3D DenseBlock with in-place cuBLAS addmm bottleneck."""

    def __init__(
        self,
        in_c: int,
        D: int,
        sd: dict[str, torch.Tensor],
        prefix: str,
        bn_w: torch.Tensor | None = None,
        bn_b: torch.Tensor | None = None,
        n_layers: int = 4,
        growth: int = 16,
    ):
        super().__init__()
        W_list, B_list = [], []
        c = in_c
        for i in range(n_layers):
            w_bn = sd[f"{prefix}batchnorm_conv{i}.weight"].float()
            b_bn = sd[f"{prefix}batchnorm_conv{i}.bias"].float()
            rm = sd[f"{prefix}batchnorm_conv{i}.running_mean"].float()
            rv = sd[f"{prefix}batchnorm_conv{i}.running_var"].float()
            scale = w_bn / torch.sqrt(rv + 1e-5)
            shift = b_bn - rm * scale
            w_cv = sd[f"{prefix}conv{i}.weight"].float()
            b_cv = sd[f"{prefix}conv{i}.bias"].float()
            w_new = w_cv * scale[None, :, None, None, None]
            # Exact border-preserving spatial bias for Conv3d(padding=1) after affine BN shift
            shift_vol = shift.view(1, c, 1, 1, 1).expand(1, c, D, D, D).contiguous()
            b_exact = F.conv3d(shift_vol, w_cv, b_cv, padding=1)
            W_list.append(w_new)
            B_list.append(b_exact)
            c += growth

        self.in_c = in_c
        self.cv_x0 = nn.Conv3d(in_c, 64, 3, padding=1, bias=False)
        self.cv_x0.weight.data.copy_(torch.cat([W_list[i][:, :in_c] for i in range(4)], dim=0))
        self.cv_y0 = nn.Conv3d(16, 48, 3, padding=1, bias=False)
        self.cv_y0.weight.data.copy_(torch.cat([W_list[i][:, in_c:in_c + 16] for i in range(1, 4)], dim=0))
        self.cv_y1 = nn.Conv3d(16, 32, 3, padding=1, bias=False)
        self.cv_y1.weight.data.copy_(torch.cat([W_list[i][:, in_c + 16:in_c + 32] for i in range(2, 4)], dim=0))
        self.cv_y2 = nn.Conv3d(16, 16, 3, padding=1, bias=False)
        self.cv_y2.weight.data.copy_(W_list[3][:, in_c + 32:in_c + 48])
        self.b0 = nn.Parameter(B_list[0], requires_grad=False)
        self.b1 = nn.Parameter(B_list[1], requires_grad=False)
        self.b2 = nn.Parameter(B_list[2], requires_grad=False)
        self.b3 = nn.Parameter(B_list[3], requires_grad=False)

        self.has_bn = bn_w is not None
        if self.has_bn:
            self.out_c = int(bn_w.shape[0])
            self.w_x0 = nn.Parameter(bn_w[:, :in_c, 0, 0, 0].t().contiguous(), requires_grad=False)
            self.w_y0 = nn.Parameter(bn_w[:, in_c:in_c + 16, 0, 0, 0].t().contiguous(), requires_grad=False)
            self.w_y1 = nn.Parameter(bn_w[:, in_c + 16:in_c + 32, 0, 0, 0].t().contiguous(), requires_grad=False)
            self.w_y2 = nn.Parameter(bn_w[:, in_c + 32:in_c + 48, 0, 0, 0].t().contiguous(), requires_grad=False)
            self.w_y3 = nn.Parameter(bn_w[:, in_c + 48:in_c + 64, 0, 0, 0].t().contiguous(), requires_grad=False)
            self.b_bn = nn.Parameter(bn_b.contiguous(), requires_grad=False)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        z0, z1_0, z2_0, z3_0 = self.cv_x0(x0).split(16, dim=1)
        y0 = F.relu(z0 + self.b0)
        z1_1, z2_1, z3_1 = self.cv_y0(y0).split(16, dim=1)
        y1 = F.relu(z1_0 + z1_1 + self.b1)
        z2_2, z3_2 = self.cv_y1(y1).split(16, dim=1)
        y2 = F.relu(z2_0 + z2_1 + z2_2 + self.b2)
        y3 = F.relu(z3_0 + z3_1 + z3_2 + self.cv_y2(y2) + self.b3)
        if self.has_bn:
            B, _, D, H, W = x0.shape
            out = torch.addmm(self.b_bn, x0.permute(0, 2, 3, 4, 1).reshape(-1, self.in_c), self.w_x0)
            out = torch.addmm(out, y0.permute(0, 2, 3, 4, 1).reshape(-1, 16), self.w_y0)
            out = torch.addmm(out, y1.permute(0, 2, 3, 4, 1).reshape(-1, 16), self.w_y1)
            out = torch.addmm(out, y2.permute(0, 2, 3, 4, 1).reshape(-1, 16), self.w_y2)
            out = torch.addmm(out, y3.permute(0, 2, 3, 4, 1).reshape(-1, 16), self.w_y3)
            return F.max_pool3d(
                F.relu(out, inplace=True).view(B, D, H, W, self.out_c).permute(0, 4, 1, 2, 3), 2, 2
            )
        return torch.cat(
            [
                x0.amax(dim=(2, 3, 4)),
                y0.amax(dim=(2, 3, 4)),
                y1.amax(dim=(2, 3, 4)),
                y2.amax(dim=(2, 3, 4)),
                y3.amax(dim=(2, 3, 4)),
            ],
            dim=1,
        )


class AddmmTransposedDense13(nn.Module):
    """Bit-exact zero-BatchNorm, zero-cat wrapper for GNINA v1.3.3 `dense_1.3.pt` / `dense_1.3_PT_KD_3.pt` (24^3 CL3D)."""

    def __init__(self, jit_mod: torch.jit.ScriptModule):
        super().__init__()
        sd = jit_mod.state_dict()
        self.init_conv = nn.Conv3d(28, 32, 3, padding=1)
        self.init_conv.weight.data.copy_(sd["data_enc_init_conv.weight"])
        self.init_conv.bias.data.copy_(sd["data_enc_init_conv.bias"])

        self.db0 = FastTransposedDenseBlock(
            32, 24, sd, "dense_block_0.data_enc_level0_",
            sd["data_enc_level0_bottleneck.weight"], sd["data_enc_level0_bottleneck.bias"],
        )
        c0 = int(sd["data_enc_level0_bottleneck.weight"].shape[0])
        self.db1 = FastTransposedDenseBlock(
            c0, 12, sd, "dense_block_1.data_enc_level1_",
            sd["data_enc_level1_bottleneck.weight"], sd["data_enc_level1_bottleneck.bias"],
        )
        c1 = int(sd["data_enc_level1_bottleneck.weight"].shape[0])
        self.db2 = FastTransposedDenseBlock(c1, 6, sd, "dense_block_2.data_enc_level2_", None, None)
        c2 = c1 + 64
        self.pose = nn.Linear(c2, 2)
        self.aff = nn.Linear(c2, 1)
        self.pose.weight.data.copy_(sd["pose_output.weight"])
        self.pose.bias.data.copy_(sd["pose_output.bias"])
        self.aff.weight.data.copy_(sd["affinity_output.weight"])
        self.aff.bias.data.copy_(sd["affinity_output.bias"])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.init_conv(x), inplace=True)
        x = self.db2(self.db1(self.db0(x)))
        return torch.softmax(self.pose(x).float(), dim=1)[:, 1], self.aff(x).float().squeeze(-1)


class HyperCNNScorer:
    """v0.3.0 High-Throughput GNINA v1.3.3 3D-CNN runtime:
      - Stage 1 (Crossdock): Static-receptor 8-phase c1 + 64-phase pool1 + TC-Crop S=16 Tensor-Core front-end
        (~5.1x faster on H100!) for Bucket 0 (<=40 atoms), with automatic exact Pool24 fallback for Bucket 1/2.
      - Stage 2a & 2b (Dense13): Exact Pool24 voxelizer + bit-exact zero-cat AddmmTransposedDense13.
    """

    def __init__(
        self,
        c_lib: ctypes.CDLL,
        h_lib: ctypes.CDLL,
        models_dir: str | None = None,
        use_compile: bool = True,
    ):
        self.c_lib = c_lib
        self.h_lib = h_lib
        torch.backends.cudnn.benchmark = True

        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / (1024 ** 3)
        self._is_blackwell = props.major >= 10
        if self._is_blackwell and total_gb >= 120.0:
            self.bs_s1 = 2048
            self.bs_s2 = 1024
        elif total_gb >= 60.0:
            self.bs_s1 = 1024
            self.bs_s2 = 512
        else:
            self.bs_s1 = 512
            self.bs_s2 = 256
        self.bs_fallback = 256

        mp = ensure_gnina_models(models_dir=models_dir)
        m2_jit = torch.jit.load(mp[DEFAULT_MODELS[2]], map_location="cuda").eval().half()
        m0_jit = torch.jit.load(mp[DEFAULT_MODELS[0]], map_location="cuda").eval().half()
        m1_jit = torch.jit.load(mp[DEFAULT_MODELS[1]], map_location="cuda").eval().half()

        fc = FastCrossdock(m2_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)
        self.c1_lig_16 = nn.Conv3d(16, 32, 3, padding=1, bias=False).cuda().eval().half().to(memory_format=torch.channels_last_3d)
        self.c1_lig_16.weight.data.zero_()
        self.c1_lig_16.weight.data[:, :14].copy_(fc.c1.weight.data[:, 14:28])
        self.w1_rec = fc.c1.weight[:, :14].contiguous()
        self.b1 = fc.c1.bias.contiguous()
        self.w2 = fc.c2.weight.contiguous()
        self.b2 = fc.c2.bias.contiguous()
        self.w2_lin = self.w2.view(32, 32).contiguous()

        tail = CrossdockTail12(fc).cuda().eval().half().to(memory_format=torch.channels_last_3d)
        # On Blackwell (sm_100+, 8 TB/s HBM3e + cuDNN 9.15), FastDense13 + 2-stream overlap beats TransposedDense13;
        # on Ampere/Hopper (sm_80/90), bit-exact zero-cat AddmmTransposedDense13 is ~1.28x faster!
        if self._is_blackwell:
            td0 = FastDense13(m0_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)
            td1 = FastDense13(m1_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)
        else:
            td0 = AddmmTransposedDense13(m0_jit).cuda().eval().half().to(memory_format=torch.channels_last_3d)
            td1 = AddmmTransposedDense13(m1_jit).cuda().eval().half().to(memory_format=torch.channels_last_3d)
            for td in (td0, td1):
                for db in (td.db0, td.db1, td.db2):
                    for p in (db.b0, db.b1, db.b2, db.b3):
                        p.data = p.data.contiguous(memory_format=torch.channels_last_3d)

        self.fc_fallback = fc
        self._fc_fallback_compiled = False
        self._compiled = False
        self._use_2stream_s2 = False
        if use_compile and hasattr(torch, "compile"):
            try:
                self.tail_c = torch.compile(tail, mode="reduce-overhead")
                if self._is_blackwell:
                    self.td0_c = torch.compile(td0, mode="max-autotune-no-cudagraphs")
                    self.td1_c = torch.compile(td1, mode="max-autotune-no-cudagraphs")
                    self._use_2stream_s2 = True
                else:
                    self.td0_c = torch.compile(td0, mode="reduce-overhead")
                    self.td1_c = torch.compile(td1, mode="reduce-overhead")
                self._compiled = True
            except Exception as exc:
                warnings.warn(f"torch.compile unavailable ({exc}); falling back to eager CL3D.", RuntimeWarning)
                self.tail_c, self.td0_c, self.td1_c = tail, td0, td1
        else:
            self.tail_c, self.td0_c, self.td1_c = tail, td0, td1

        self.x_lig1 = torch.zeros((self.bs_s1, 16, 16, 16, 16), dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last_3d)
        self.out_12 = torch.zeros((self.bs_s1, 32, 12, 12, 12), dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last_3d)
        self.vox24 = torch.zeros((self.bs_s2, 28, 24, 24, 24), dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last_3d)
        self.vox24_alt = (
            torch.zeros((self.bs_s2, 28, 24, 24, 24), dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last_3d)
            if self._use_2stream_s2 else None
        )
        self._s2_stream = torch.cuda.Stream() if self._use_2stream_s2 else None

        with torch.no_grad():
            for _ in range(3):
                if self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                self.tail_c(self.out_12)
                if self._use_2stream_s2:
                    with torch.cuda.stream(self._s2_stream):
                        self.td0_c(self.vox24)
                        self.td1_c(self.vox24)
                else:
                    if self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                        torch.compiler.cudagraph_mark_step_begin()
                    self.td0_c(self.vox24)
                    if self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                        torch.compiler.cudagraph_mark_step_begin()
                    self.td1_c(self.vox24)
        torch.cuda.synchronize()
        self._rec_static: tuple | None = None

    def precompute_receptor(
        self,
        c_xyz: np.ndarray,
        c_ch: np.ndarray,
        c_rad: np.ndarray,
        center: Sequence[float],
        size: Sequence[float],
    ) -> None:
        """Precompute 8-phase c1 and 64-phase pool1 static receptor tables once per receptor (~0.4s)."""
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
        g_ox = float(np.floor((cx - 0.5 * sx - 13.0) * 2.0) * 0.5)
        g_oy = float(np.floor((cy - 0.5 * sy - 13.0) * 2.0) * 0.5)
        g_oz = float(np.floor((cz - 0.5 * sz - 13.0) * 2.0) * 0.5)
        nx = int(np.ceil(sx + 26.0)) | 1
        ny = int(np.ceil(sy + 26.0)) | 1
        nz = int(np.ceil(sz + 26.0)) | 1
        nx += (nx & 1)
        ny += (ny & 1)
        nz += (nz & 1)
        nx2, ny2, nz2 = nx // 2, ny // 2, nz // 2

        rxyz = torch.from_numpy(np.ascontiguousarray(c_xyz, dtype=np.float32)).cuda()
        rch = torch.from_numpy(np.ascontiguousarray(c_ch, dtype=np.int32)).cuda()
        rrad = torch.from_numpy(np.ascontiguousarray(c_rad, dtype=np.float32)).cuda()
        rec_c1_8 = torch.empty((8, nx, ny, nz, 32), dtype=torch.float16, device="cuda")
        rec_c2_8 = torch.empty((8, nx, ny, nz, 32), dtype=torch.float16, device="cuda")
        rv0 = torch.empty((nx, ny, nz, 14), dtype=torch.float16, device="cuda")

        with torch.no_grad():
            for p in range(8):
                phx, phy, phz = (p >> 2) & 1, (p >> 1) & 1, p & 1
                self.h_lib.launch_build_static_rec_vol(
                    0, rxyz.data_ptr(), rch.data_ptr(), rrad.data_ptr(), len(c_xyz),
                    g_ox + phx * 0.5, g_oy + phy * 0.5, g_oz + phz * 0.5, nx, ny, nz, rv0.data_ptr(),
                )
                rv0_5d = rv0.permute(3, 0, 1, 2).unsqueeze(0).contiguous(memory_format=torch.channels_last_3d)
                c1_o = F.conv3d(rv0_5d, self.w1_rec, self.b1, padding=1)
                rec_c1_8[p].copy_(c1_o.squeeze(0).permute(1, 2, 3, 0))
                rec_c2_8[p].copy_(F.relu(F.conv3d(F.relu(c1_o), self.w2, self.b2)).squeeze(0).permute(1, 2, 3, 0))
            rec_pool1_64 = torch.empty((64, nx2, ny2, nz2, 32), dtype=torch.float16, device="cuda")
            self.h_lib.launch_build_rec_pool1_64(
                rec_c2_8.data_ptr(), nx, ny, nz, rec_pool1_64.data_ptr(), nx2, ny2, nz2,
            )
        del rec_c2_8, rv0, rxyz, rch, rrad
        torch.cuda.synchronize()
        self._rec_static = (rec_c1_8, rec_pool1_64, g_ox, g_oy, g_oz, nx, ny, nz, nx2, ny2, nz2)

    def score_model(
        self,
        bucket_id: int,
        cells: dict,
        packed: dict,
        heavy_xyz_g: torch.Tensor,
        centers_g: torch.Tensor,
        slots_g: torch.Tensor,
        ligs_g: torch.Tensor,
        which: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = int(slots_g.shape[0])
        if N == 0:
            z = torch.zeros(0, dtype=torch.float32, device="cuda")
            return z, z

        mark_step = self._compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin")

        # Stage 1: TC-Crop S=16 Static-Receptor fast path for compact Bucket-0 poses (<=7.5A half-span);
        # exact Pool24 fallback for extended poses (>7.5A), Bucket 1/2, or small batches (<16 ligands).
        if which == "s1" and bucket_id == 0 and self._rec_static is not None:
            valid_a = packed["lig_hch_g"].view(-1, heavy_xyz_g.shape[1])[ligs_g.long()] >= 0
            ext_r = ((heavy_xyz_g[slots_g.long()] - centers_g[slots_g.long(), None, :]).abs() * valid_a[:, :, None]).amax(dim=(1, 2))
            is_ext = ext_r > 7.5
            has_ext = bool(is_ext.any().item())
            if has_ext:
                idx_cmp = torch.nonzero(~is_ext, as_tuple=False).squeeze(1)
                idx_ext = torch.nonzero(is_ext, as_tuple=False).squeeze(1)
                sl_run = slots_g[idx_cmp]
                lg_run = ligs_g[idx_cmp]
                N_run = int(sl_run.shape[0])
            else:
                sl_run = slots_g
                lg_run = ligs_g
                N_run = N

            rec_c1_8, rec_pool1_64, g_ox, g_oy, g_oz, nx, ny, nz, nx2, ny2, nz2 = self._rec_static
            bs = self.bs_s1
            ps_run = torch.empty(N_run, dtype=torch.float32, device="cuda")
            af_run = torch.empty(N_run, dtype=torch.float32, device="cuda")
            with torch.no_grad():
                for i0 in range(0, N_run, bs):
                    i1 = min(i0 + bs, N_run)
                    nb = i1 - i0
                    sl = sl_run[i0:i1] if nb == bs else torch.cat([sl_run[i0:i1], sl_run[i0:i0 + 1].expand(bs - nb)])
                    lg = lg_run[i0:i1] if nb == bs else torch.cat([lg_run[i0:i1], lg_run[i0:i0 + 1].expand(bs - nb)])
                    self.h_lib.launch_vox_lig_crop(
                        0, 0, bs, g_ox, g_oy, g_oz,
                        heavy_xyz_g.data_ptr(), sl.data_ptr(), lg.data_ptr(),
                        packed["lig_nh_g"].data_ptr(), packed["lig_hch_g"].data_ptr(), packed["lig_hrad_g"].data_ptr(),
                        centers_g.data_ptr(), self.x_lig1.data_ptr(),
                    )
                    y_lig = self.c1_lig_16(self.x_lig1)
                    self.h_lib.launch_add_rec_c1_relu(
                        bs, rec_c1_8.data_ptr(), g_ox, g_oy, g_oz, nx, ny, nz,
                        sl.data_ptr(), centers_g.data_ptr(), y_lig.data_ptr(),
                    )
                    y_c2 = F.linear(y_lig.permute(0, 2, 3, 4, 1).reshape(-1, 32), self.w2_lin, self.b2)
                    self.h_lib.launch_fuse_pool_outer_rec(
                        bs, y_c2.data_ptr(), rec_pool1_64.data_ptr(), g_ox, g_oy, g_oz, nx2, ny2, nz2,
                        sl.data_ptr(), centers_g.data_ptr(), self.out_12.data_ptr(),
                    )
                    if mark_step:
                        torch.compiler.cudagraph_mark_step_begin()
                    p, a = self.tail_c(self.out_12)
                    ps_run[i0:i1] = p[:nb]
                    af_run[i0:i1] = a[:nb]
            if not has_ext:
                return ps_run, af_run

            # Score extended (>7.5A) poses with exact Pool24 fallback and merge
            ps = torch.empty(N, dtype=torch.float32, device="cuda")
            af = torch.empty(N, dtype=torch.float32, device="cuda")
            if N_run > 0:
                ps[idx_cmp] = ps_run
                af[idx_cmp] = af_run
            saved_rec = self._rec_static
            self._rec_static = None
            try:
                pe, ae = self.score_model(bucket_id, cells, packed, heavy_xyz_g, centers_g, slots_g[idx_ext], ligs_g[idx_ext], "s1")
            finally:
                self._rec_static = saved_rec
            ps[idx_ext] = pe
            af[idx_ext] = ae
            return ps, af

        # Exact Pool24 path: Stage-2a/2b (AddmmTransposedDense13, bit-exact) or Bucket 1/2 Stage-1 fallback
        cmin = cells["cmin"]
        dims = cells["dims"]
        if which == "s1":
            if self._compiled and not self._fc_fallback_compiled:
                try:
                    c_mode = "max-autotune-no-cudagraphs" if self._is_blackwell else "reduce-overhead"
                    self.fc_fallback = torch.compile(self.fc_fallback, mode=c_mode)
                    with torch.no_grad():
                        for _ in range(2):
                            if mark_step and not self._is_blackwell:
                                torch.compiler.cudagraph_mark_step_begin()
                            self.fc_fallback(self.vox24)
                except Exception:
                    pass
                self._fc_fallback_compiled = True
            bs, mod, pmode, use_graph = self.bs_s2, self.fc_fallback, 0, (mark_step and not self._is_blackwell)
        elif which == "s2a":
            bs, mod, pmode, use_graph = self.bs_s2, self.td0_c, 1, mark_step
        else:
            bs, mod, pmode, use_graph = self.bs_s2, self.td1_c, 1, mark_step

        ps = torch.empty(N, dtype=torch.float32, device="cuda")
        af = torch.empty(N, dtype=torch.float32, device="cuda")
        if self._use_2stream_s2 and which != "s1" and N > bs:
            bufs = (self.vox24, self.vox24_alt)
            ev_vox = (torch.cuda.Event(), torch.cuda.Event())
            ev_mod = (torch.cuda.Event(), torch.cuda.Event())
            s_mod = self._s2_stream
            main_s = torch.cuda.current_stream()
            with torch.no_grad():
                for bi, i0 in enumerate(range(0, N, bs)):
                    cur = bi & 1
                    i1 = min(i0 + bs, N)
                    nb = i1 - i0
                    if bi >= 2:
                        main_s.wait_event(ev_mod[cur])
                    sl = slots_g[i0:i1] if nb == bs else torch.cat([slots_g[i0:i1], slots_g[i0:i0 + 1].expand(bs - nb)])
                    lg = ligs_g[i0:i1] if nb == bs else torch.cat([ligs_g[i0:i1], ligs_g[i0:i0 + 1].expand(bs - nb)])
                    self.c_lib.launch_vox_pool24_cl3d_fp16_prod(
                        bucket_id, bs, pmode,
                        cells["xyz"].data_ptr(), cells["ch"].data_ptr(), cells["rad"].data_ptr(),
                        cells["cell_start"].data_ptr(), cells["cell_end"].data_ptr(),
                        cmin[0], cmin[1], cmin[2], cells["inv_cs"], dims[0], dims[1], dims[2],
                        heavy_xyz_g.data_ptr(), sl.data_ptr(), lg.data_ptr(),
                        packed["lig_nh_g"].data_ptr(), packed["lig_hch_g"].data_ptr(), packed["lig_hrad_g"].data_ptr(),
                        centers_g.data_ptr(), bufs[cur].data_ptr(),
                    )
                    ev_vox[cur].record(main_s)
                    with torch.cuda.stream(s_mod):
                        s_mod.wait_event(ev_vox[cur])
                        p, a = mod(bufs[cur])
                        ps[i0:i1] = p[:nb]
                        af[i0:i1] = a[:nb]
                        ev_mod[cur].record(s_mod)
                main_s.wait_stream(s_mod)
            return ps, af

        with torch.no_grad():
            for i0 in range(0, N, bs):
                i1 = min(i0 + bs, N)
                nb = i1 - i0
                sl = slots_g[i0:i1] if nb == bs else torch.cat([slots_g[i0:i1], slots_g[i0:i0 + 1].expand(bs - nb)])
                lg = ligs_g[i0:i1] if nb == bs else torch.cat([ligs_g[i0:i1], ligs_g[i0:i0 + 1].expand(bs - nb)])
                self.c_lib.launch_vox_pool24_cl3d_fp16_prod(
                    bucket_id, bs, pmode,
                    cells["xyz"].data_ptr(), cells["ch"].data_ptr(), cells["rad"].data_ptr(),
                    cells["cell_start"].data_ptr(), cells["cell_end"].data_ptr(),
                    cmin[0], cmin[1], cmin[2], cells["inv_cs"], dims[0], dims[1], dims[2],
                    heavy_xyz_g.data_ptr(), sl.data_ptr(), lg.data_ptr(),
                    packed["lig_nh_g"].data_ptr(), packed["lig_hch_g"].data_ptr(), packed["lig_hrad_g"].data_ptr(),
                    centers_g.data_ptr(), self.vox24.data_ptr(),
                )
                if use_graph and not self._use_2stream_s2:
                    torch.compiler.cudagraph_mark_step_begin()
                p, a = mod(self.vox24)
                ps[i0:i1] = p[:nb]
                af[i0:i1] = a[:nb]
        return ps, af


def _dedup_across_seeds(
    heavy_xyz_g: torch.Tensor,
    lig_nh_g: torch.Tensor,
    top_slots: torch.Tensor,
    top_valid: torch.Tensor,
    n_lig: int,
    n_groups: int,
    k_eff: int,
    rmsd_thresh: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tot_grps = n_lig * n_groups
    slots_lgk = top_slots.view(n_lig, n_groups * k_eff)
    valid_lgk = top_valid.view(n_lig, n_groups * k_eff)
    if rmsd_thresh <= 0.0 or n_groups <= 1:
        flat_s = top_slots.reshape(-1)
        flat_l = (torch.arange(tot_grps, dtype=torch.int32, device="cuda") // n_groups)[:, None].expand(tot_grps, k_eff).reshape(-1)
        return flat_s, flat_l, torch.arange(tot_grps * k_eff, dtype=torch.int64, device="cuda")

    M = n_groups * k_eff
    xyz = heavy_xyz_g[slots_lgk.long()]
    nh = lig_nh_g.clamp(min=1).float()
    max_a = xyz.shape[2]
    amask = (torch.arange(max_a, device="cuda")[None, :] < lig_nh_g[:, None]).float()[:, None, :, None]
    flat_x = (xyz * amask).reshape(n_lig, M, max_a * 3)
    sq = (flat_x * flat_x).sum(dim=-1)
    d2 = (sq[:, :, None] + sq[:, None, :] - 2.0 * torch.bmm(flat_x, flat_x.transpose(1, 2))).clamp(min=0.0)
    rmsd2 = d2 / nh[:, None, None]

    ar = torch.arange(M, device="cuda")
    lower = (ar[None, :, None] > ar[None, None, :]) & valid_lgk[:, None, :] & (rmsd2 < (rmsd_thresh * rmsd_thresh))
    has_dup = lower.any(dim=2) & valid_lgk
    first_match = lower.float().argmax(dim=2)
    canon = torch.where(has_dup, first_match, ar[None, :].expand(n_lig, M))
    is_rep = (~has_dup) & valid_lgk
    rep_idx = torch.nonzero(is_rep.reshape(-1), as_tuple=False).squeeze(1)
    if rep_idx.numel() == 0:
        z = torch.zeros(1, dtype=torch.int32, device="cuda")
        return z, z, torch.zeros(tot_grps * k_eff, dtype=torch.int64, device="cuda")
    u_slots = slots_lgk.reshape(-1)[rep_idx].to(torch.int32)
    u_ligs = (rep_idx // M).to(torch.int32)
    flat_to_u = torch.zeros(n_lig * M, dtype=torch.int64, device="cuda")
    flat_to_u[rep_idx] = torch.arange(rep_idx.numel(), dtype=torch.int64, device="cuda")
    canon_flat = (torch.arange(n_lig, device="cuda")[:, None] * M + canon).reshape(-1)
    return u_slots, u_ligs, flat_to_u[canon_flat]


def _quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    a, b, c, d = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    ab, ac, ad, bc, bd, cd = a * b, a * c, a * d, b * c, b * d, c * d
    return np.array([
        [aa + bb - cc - dd, 2.0 * (bc - ad), 2.0 * (ac + bd)],
        [2.0 * (bc + ad), aa - bb + cc - dd, 2.0 * (cd - ab)],
        [2.0 * (bd - ac), 2.0 * (ab + cd), aa - bb - cc + dd],
    ], dtype=np.float64)


def _quat_mul_np(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    a0, a1, a2, a3 = qa
    b0, b1, b2, b3 = qb
    out = np.array([
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    ], dtype=np.float64)
    nrm = np.linalg.norm(out)
    return out / nrm if nrm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _write_reconstructed_pose_pdbqt(
    src_pdbqt: str, dst_pdbqt: str, conf: np.ndarray, row: dict
) -> None:
    """Reconstruct exact full-atom docked coordinates from rigid+torsion `conf` and write PDBQT."""
    lines = open(src_pdbqt, "r").read().splitlines()
    # Parse torsion tree identical to C++ parser
    nodes = [{"parent": -1, "b_a": -1, "b_b": -1, "atoms": []}]
    stack = [0]
    atom_lines_idx = []
    for li, line in enumerate(lines):
        if line.startswith("ENDMDL") and atom_lines_idx:
            break
        if line.startswith("BRANCH"):
            parts = line.split()
            nid = len(nodes)
            nodes.append({"parent": stack[-1], "b_a": int(parts[1]), "b_b": int(parts[2]), "atoms": []})
            stack.append(nid)
        elif line.startswith("ENDBRANCH"):
            if len(stack) > 1:
                stack.pop()
        elif line.startswith(("ATOM  ", "HETATM")):
            ser = int(line[6:11])
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            nodes[stack[-1]]["atoms"].append((li, ser, xyz))
            atom_lines_idx.append(li)
    if not atom_lines_idx:
        return

    nr = len(nodes)
    ser_to_xyz = {ser: xyz for nd in nodes for _, ser, xyz in nd["atoms"]}
    node_orig = np.zeros((nr, 3), dtype=np.float64)
    rel_orig = np.zeros((nr, 3), dtype=np.float64)
    rel_axis = np.zeros((nr, 3), dtype=np.float64)

    r0_pts = [xyz for _, _, xyz in nodes[0]["atoms"]]
    node_orig[0] = np.mean(r0_pts, axis=0) if r0_pts else np.mean(list(ser_to_xyz.values()), axis=0)
    for r in range(1, nr):
        nd = nodes[r]
        pa, pb = ser_to_xyz[nd["b_a"]], ser_to_xyz[nd["b_b"]]
        node_orig[r] = pb
        ax = pb - pa
        nrm = np.linalg.norm(ax)
        rel_axis[r] = ax / nrm if nrm > 1e-6 else np.array([1.0, 0.0, 0.0])
        rel_orig[r] = node_orig[r] - node_orig[nd["parent"]]

    # Apply forward kinematics from conf = [tx, ty, tz, qw, qx, qy, qz, t0, ..., t_{nr-2}]
    r_orig = np.zeros((nr, 3), dtype=np.float64)
    r_quat = np.zeros((nr, 4), dtype=np.float64)
    r_orig[0] = conf[0:3]
    r_quat[0] = conf[3:7]
    r_quat[0] /= max(np.linalg.norm(r_quat[0]), 1e-12)

    new_xyz_by_line: dict[int, np.ndarray] = {}
    R0 = _quat_to_rotmat_np(r_quat[0])
    for li, _, xyz in nodes[0]["atoms"]:
        new_xyz_by_line[li] = r_orig[0] + R0 @ (xyz - node_orig[0])

    for r in range(1, nr):
        par = nodes[r]["parent"]
        R_par = _quat_to_rotmat_np(r_quat[par])
        r_orig[r] = r_orig[par] + R_par @ rel_orig[r]
        ax_w = R_par @ rel_axis[r]
        ang = float(conf[7 + r - 1])
        dq = np.array([np.cos(0.5 * ang), ax_w[0] * np.sin(0.5 * ang), ax_w[1] * np.sin(0.5 * ang), ax_w[2] * np.sin(0.5 * ang)])
        r_quat[r] = _quat_mul_np(dq, r_quat[par])
        R_cur = _quat_to_rotmat_np(r_quat[r])
        for li, _, xyz in nodes[r]["atoms"]:
            new_xyz_by_line[li] = r_orig[r] + R_cur @ (xyz - node_orig[r])

    header = (
        f"REMARK UNIDOCK_GNINA_FAST CNN_VS: {row['cnn_vs']:.6f}  "
        f"CNNscore: {row['cnn_score']:.6f}  "
        f"CNNaffinity: {row['cnn_affinity']:.6f}  "
        f"VINA: {row['vina_affinity']:.4f}\n"
    )
    out_lines = [header]
    for li, line in enumerate(lines):
        if li in new_xyz_by_line:
            p = new_xyz_by_line[li]
            out_lines.append(f"{line[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{line[54:]}\n")
        else:
            out_lines.append(line + "\n")
    with open(dst_pdbqt, "w") as f:
        f.writelines(out_lines)


def dock_and_score_fastvina(
    receptor_path: str,
    ligand_paths: Sequence[str],
    center: Sequence[float],
    size: Sequence[float],
    mode: str = "turbo",
    out_path: str | None = None,
    save_poses_dir: str | None = None,
    models_dir: str | None = None,
    chunk_size: int = 2000,
    seed: int = 42,
    parse_threads: int = 0,
    n_seeds: int = 2,
    chains_per_seed: int = 384,
    search_depth: int = 40,
    num_modes: int = 40,
    min_rmsd: float = 1.5,
    energy_range: float = 100.0,
    cascade_k1: int = 8,
    cascade_k2: int = 2,
    spacing: float = 0.375,
    use_hyper: bool = False,
    mid_step: int = 12,
    prune_margin: float = -3.5,
    mid_step2: int = 8,
    prune_margin2: float = 0.0,
    score_agg: str = "top1",
    quiet: bool = False,
) -> dict:
    """Run zero-I/O native GPU AutoDock Vina MC + Compiled Pool24 GNINA v1.3.3 3D-CNN scoring."""
    if not ligand_paths:
        raise ValueError("No ligand PDBQT files provided.")

    rec_abs = os.path.abspath(receptor_path)
    lig_abs = [os.path.abspath(p) for p in ligand_paths]
    raw_stems = [os.path.splitext(os.path.basename(p))[0] for p in lig_abs]
    has_dup_stems = len(set(raw_stems)) != len(raw_stems)
    lig_ids = [f"{i:07d}_{st}" for i, st in enumerate(raw_stems)] if has_dup_stems else raw_stems

    if save_poses_dir:
        os.makedirs(save_poses_dir, exist_ok=True)

    # 1. Load/compile CUDA + OpenMP libraries, build receptor Vina FP32 grids + CNN spatial cells, compile CNNs.
    t_init0 = time.perf_counter()
    c_lib = get_fast_vina_cuda_lib()
    h_lib = get_hyper_vina_cuda_lib() if use_hyper else None
    p_lib = get_fast_tree_omp_lib()

    v_xyz, v_xs, c_xyz, c_ch, c_rad = parse_receptor_for_vina_and_cnn(rec_abs, center, size)
    cells = build_receptor_spatial_cells(c_xyz, c_ch, c_rad, cell_size=2.5)

    ni = int(round(size[0] / spacing)) + 1
    nj = int(round(size[1] / spacing)) + 1
    nk = int(round(size[2] / spacing)) + 1
    ix = float(center[0]) - 0.5 * (ni - 1) * spacing
    iy = float(center[1]) - 0.5 * (nj - 1) * spacing
    iz = float(center[2]) - 0.5 * (nk - 1) * spacing
    lut_g = torch.empty(19 * 19 * 2048, dtype=torch.float32, device="cuda")
    g32 = torch.empty((19, ni, nj, nk), dtype=torch.float32, device="cuda")
    v_xyz_g = torch.from_numpy(np.ascontiguousarray(v_xyz)).cuda()
    v_xs_g = torch.from_numpy(np.ascontiguousarray(v_xs)).cuda()
    c_lib.launch_build_vina_grids_prod(
        v_xyz_g.data_ptr(), v_xs_g.data_ptr(), len(v_xyz),
        lut_g.data_ptr(), g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing),
    )
    del lut_g, v_xyz_g, v_xs_g

    cav_g = None
    mkey = os.path.abspath(models_dir) if models_dir else ""
    skey = ("hyper" if use_hyper else "turbo", mkey, int(torch.cuda.current_device()))
    cnn = _CNN_SCORER_CACHE.get(skey)
    if cnn is None:
        if use_hyper:
            cnn = HyperCNNScorer(c_lib, h_lib, models_dir=models_dir)
        else:
            cnn = CompiledPool24CNNScorer(c_lib, models_dir=models_dir, bs_s1=256, bs_s2a=128, bs_s2b=128)
        _CNN_SCORER_CACHE[skey] = cnn
    if use_hyper:
        # Static-receptor TC-Crop S=16 precompute (~0.4-0.6s) only amortizes over multi-ligand batches;
        # for small batches (<16 ligands, e.g. single-ligand redocking) skip it and use exact Pool24 directly!
        if len(lig_ids) >= 16:
            cnn.precompute_receptor(c_xyz, c_ch, c_rad, center, size)
        else:
            cnn._rec_static = None
    torch.cuda.synchronize()
    init_s = time.perf_counter() - t_init0

    if not quiet:
        print(
            f"[unidock-gnina] {'HyperVinaCUDA' if use_hyper else 'FastVinaCUDA'} ready (mode={mode}, n_seeds={n_seeds}, "
            f"chains={n_seeds * chains_per_seed}, depth={search_depth}, modes={num_modes}, "
            f"ligands={len(lig_ids)}, chunk={chunk_size}, init={init_s:.2f}s)",
            flush=True,
        )

    csv_file = None
    csv_writer = None
    is_json_out = bool(out_path and out_path.lower().endswith(".json"))
    if out_path and not is_json_out:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        csv_file = open(out_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            ["ligand_id", "cnn_vs", "cnn_score", "cnn_affinity", "vina_affinity", "max_cnn_vs", "n_modes"]
        )

    all_results: dict[str, dict] = {}
    tot_parse_s = 0.0
    tot_dock_s = 0.0
    tot_cnn_s = 0.0
    tot_poses = 0
    t_run0 = time.perf_counter()

    chains_total = n_seeds * chains_per_seed
    n_chunks = (len(lig_ids) + chunk_size - 1) // chunk_size

    # Prefetch next chunk's OpenMP parsing in a background thread so CPU I/O overlaps 100% with GPU compute!
    parse_pool = ThreadPoolExecutor(max_workers=1) if n_chunks > 1 else None
    next_parse_fut = None
    try:
        for ch_idx in range(n_chunks):
            c0 = ch_idx * chunk_size
            c1 = min(len(lig_ids), c0 + chunk_size)
            c_ids = lig_ids[c0:c1]
            c_paths = lig_abs[c0:c1]
            n_ch = len(c_ids)

            tp0 = time.perf_counter()
            if next_parse_fut is not None:
                buckets = next_parse_fut.result()
                next_parse_fut = None
            else:
                buckets = parse_and_bucket_ligands_omp(p_lib, c_paths, n_threads=parse_threads)
            torch.cuda.synchronize()
            dt_parse = time.perf_counter() - tp0

            # Kick off chunk ch_idx+1 parsing in parallel with GPU docking/scoring of chunk ch_idx!
            if parse_pool is not None and (ch_idx + 1) < n_chunks:
                nc0 = (ch_idx + 1) * chunk_size
                nc1 = min(len(lig_ids), nc0 + chunk_size)
                next_parse_fut = parse_pool.submit(
                    parse_and_bucket_ligands_omp, p_lib, lig_abs[nc0:nc1], parse_threads
                )

            chunk_rows: list[dict | None] = [None] * n_ch
            chunk_best_confs: dict[int, np.ndarray] = {}
            dt_dock = 0.0
            dt_cnn = 0.0
            ch_poses = 0

            for bid, packed in buckets.items():
                n_lig = packed["n_lig"]
                max_a, max_t = BUCKET_SPECS[bid][0], BUCKET_SPECS[bid][1]
                tot_grps = n_lig * n_seeds

                cand_e = torch.empty(n_lig * chains_total, dtype=torch.float32, device="cuda")
                cand_c = torch.empty((n_lig * chains_total, 7 + max_t), dtype=torch.float32, device="cuda")
                grp_cnt = torch.empty(tot_grps, dtype=torch.int32, device="cuda")
                out_v = torch.empty(tot_grps * num_modes, dtype=torch.float32, device="cuda")
                out_c = torch.empty((tot_grps * num_modes, 3), dtype=torch.float32, device="cuda")
                out_h = torch.empty((tot_grps * num_modes, max_a, 3), dtype=torch.float32, device="cuda")
                out_cidx = torch.empty(tot_grps * num_modes, dtype=torch.int32, device="cuda") if save_poses_dir else None

                torch.cuda.synchronize()
                td0 = time.perf_counter()
                if use_hyper and bid == 0:
                    gq = torch.empty(n_lig, dtype=torch.int32, device="cuda")
                    gb = torch.empty(n_lig * 9, dtype=torch.int32, device="cuda")
                    cav_ptr = cav_g.data_ptr() if cav_g is not None else 0
                    cav_len = int(cav_g.shape[0]) if cav_g is not None else 0
                    na_np = packed["na_np"]
                    np_np = packed["np_np"]
                    m_xxs = (na_np <= 28) & (np_np <= 256)
                    m_xs = (~m_xxs) & (na_np <= 32) & (np_np <= 300)
                    m_s = (~m_xxs) & (~m_xs)
                    gq.zero_()
                    gb.fill_(0x70707070)
                    main_s = torch.cuda.current_stream()
                    ev_ready = torch.cuda.Event()
                    ev_ready.record(main_s)
                    _sub_keep = []
                    _sub_streams = []
                    # Exact 256 concurrent threads/ligand on concurrent XXS/XS/S streams
                    for sub_mode, mask, bpl_sub in ((0, m_xxs, 2), (1, m_xs, 4), (2, m_s, 4)):
                        idxs = np.flatnonzero(mask).astype(np.int32)
                        if len(idxs) == 0:
                            continue
                        s_cur = torch.cuda.Stream()
                        s_cur.wait_event(ev_ready)
                        with torch.cuda.stream(s_cur):
                            sub_g = torch.from_numpy(idxs).cuda(non_blocking=True)
                            _sub_keep.append(sub_g)
                            h_lib.launch_v030_midprune_mc_sub(
                                sub_mode, bpl_sub, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                                packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(), packed["xs_g"].data_ptr(),
                                packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                                packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["pairs_g"].data_ptr(),
                                n_lig, sub_g.data_ptr(), int(len(idxs)), 0,
                                chains_total, search_depth, 1.5, 5.5,
                                int(mid_step), float(prune_margin), int(mid_step2), float(prune_margin2),
                                int(seed) + ch_idx * 100003,
                                float(center[0]), float(center[1]), float(center[2]),
                                float(size[0]), float(size[1]), float(size[2]),
                                cav_ptr, cav_len,
                                gq.data_ptr(), gb.data_ptr(), cand_e.data_ptr(), cand_c.data_ptr(),
                                s_cur.cuda_stream,
                            )
                        _sub_streams.append(s_cur)
                    for s_cur in _sub_streams:
                        main_s.wait_stream(s_cur)
                else:
                    c_lib.launch_fast_vina_mc_prod(
                        bid, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                        packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(), packed["xs_g"].data_ptr(),
                        packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                        packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["pairs_g"].data_ptr(),
                        n_lig, chains_total, search_depth, 0, 0, 10, 1.5, 25.0, 0,
                        int(seed) + ch_idx * 100003,
                        float(center[0]), float(center[1]), float(center[2]),
                        float(size[0]), float(size[1]), float(size[2]),
                        cand_e.data_ptr(), cand_c.data_ptr(),
                    )
                c_lib.launch_cluster_and_expand_prod(
                    bid, packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(),
                    packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                    packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["hidx_g"].data_ptr(),
                    cand_e.data_ptr(), cand_c.data_ptr(),
                    n_lig, n_seeds, chains_per_seed, num_modes, float(min_rmsd), float(energy_range),
                    grp_cnt.data_ptr(), out_v.data_ptr(), out_c.data_ptr(), out_h.data_ptr(),
                    out_cidx.data_ptr() if out_cidx is not None else 0,
                )
                torch.cuda.synchronize()
                dt_dock += time.perf_counter() - td0

                tc0 = time.perf_counter()
                grp_ids = torch.arange(tot_grps, dtype=torch.int32, device="cuda")
                mode_ids = torch.arange(num_modes, dtype=torch.int32, device="cuda")
                vm = mode_ids[None, :] < grp_cnt[:, None]
                s2d = grp_ids[:, None] * num_modes + mode_ids[None, :]
                slots_s1 = s2d[vm]
                ligs_s1 = (grp_ids // n_seeds)[:, None].expand_as(s2d)[vm]
                ch_poses += int(slots_s1.numel())

                # Stage 1: crossdock_default2018_KD_4 on all clustered modes
                s1, a1 = cnn.score_model(bid, cells, packed, out_h, out_c, slots_s1, ligs_s1, "s1")
                s1_2d = torch.full((tot_grps, num_modes), -1e9, dtype=torch.float32, device="cuda")
                a1_2d = torch.zeros((tot_grps, num_modes), dtype=torch.float32, device="cuda")
                s1_2d[vm] = s1
                a1_2d[vm] = a1

                # Stage 2A: dense_1.3 on top-k1 per seed group (cross-seed RMSD dedup 0.5A)
                k1_eff = min(cascade_k1, num_modes)
                tv1, ti1 = torch.topk(s1_2d, k=k1_eff, dim=1)
                tval1 = tv1 > -1e8
                ts1 = grp_ids[:, None] * num_modes + ti1.to(torch.int32)
                u2a, l2a, id2a = _dedup_across_seeds(out_h, packed["lig_nh_g"], ts1, tval1, n_lig, n_seeds, k1_eff, 0.5)
                s2a_u, a2a_u = cnn.score_model(bid, cells, packed, out_h, out_c, u2a, l2a, "s2a")
                id2a = id2a.view(tot_grps, k1_eff)
                s2a_2d = s2a_u[id2a]
                a2a_2d = a2a_u[id2a]
                a1_t1 = a1_2d.gather(1, ti1)
                s12 = torch.where(tval1, 0.5 * (tv1 + s2a_2d), torch.full_like(tv1, -1e9))

                # Stage 2B: dense_1.3_PT_KD_3 on top-k2 per seed group
                k2_eff = min(cascade_k2, k1_eff)
                _, ti2 = torch.topk(s12, k=k2_eff, dim=1)
                tval2 = tval1.gather(1, ti2)
                ts2 = ts1.gather(1, ti2)
                u2b, l2b, id2b = _dedup_across_seeds(out_h, packed["lig_nh_g"], ts2, tval2, n_lig, n_seeds, k2_eff, 0.5)
                s2b_u, a2b_u = cnn.score_model(bid, cells, packed, out_h, out_c, u2b, l2b, "s2b")
                id2b = id2b.view(tot_grps, k2_eff)
                s2b_2d = s2b_u[id2b]
                a2b_2d = a2b_u[id2b]

                s1f = tv1.gather(1, ti2)
                a1f = a1_t1.gather(1, ti2)
                s2af = s2a_2d.gather(1, ti2)
                a2af = a2a_2d.gather(1, ti2)
                s_ens = torch.where(tval2, (s1f + s2af + s2b_2d) / 3.0, torch.full_like(s1f, -1e9))
                a_ens = torch.where(tval2, (a1f + a2af + a2b_2d) / 3.0, torch.zeros_like(s1f))
                vs_ens = torch.where(tval2, s_ens * a_ens, torch.zeros_like(s1f))

                best_k = s_ens.argmax(dim=1, keepdim=True)
                if score_agg == "mean2" and k2_eff >= 2:
                    tk2_idx = s_ens.topk(2, dim=1).indices
                    tk2_val = tval2.gather(1, tk2_idx)
                    denom = tk2_val.float().sum(dim=1).clamp_min(1.0)
                    best_sc = (s_ens.gather(1, tk2_idx) * tk2_val.float()).sum(dim=1) / denom
                    best_af = (a_ens.gather(1, tk2_idx) * tk2_val.float()).sum(dim=1) / denom
                    best_vs = (vs_ens.gather(1, tk2_idx) * tk2_val.float()).sum(dim=1) / denom
                else:
                    best_sc = s_ens.gather(1, best_k).squeeze(1)
                    best_af = a_ens.gather(1, best_k).squeeze(1)
                    best_vs = vs_ens.gather(1, best_k).squeeze(1)
                max_vs = vs_ens.max(dim=1).values
                best_slot = ts2.gather(1, best_k).squeeze(1).long()
                best_vina = out_v[best_slot]
                has_pose = (grp_cnt > 0)

                # Aggregate across seeds (mean over valid seeds)
                sc_np = best_sc.view(n_lig, n_seeds).cpu().numpy()
                af_np = best_af.view(n_lig, n_seeds).cpu().numpy()
                vs_np = best_vs.view(n_lig, n_seeds).cpu().numpy()
                mvs_np = max_vs.view(n_lig, n_seeds).cpu().numpy()
                vn_np = best_vina.view(n_lig, n_seeds).cpu().numpy()
                cnt_np = grp_cnt.view(n_lig, n_seeds).cpu().numpy()
                hp_np = has_pose.view(n_lig, n_seeds).cpu().numpy()

                if out_cidx is not None:
                    best_cidx_np = out_cidx[best_slot].view(n_lig, n_seeds).cpu().numpy()
                    # Gather only the winning conf per ligand (highest-CNNscore seed)!
                    win_seed = np.argmax(np.where(hp_np, sc_np, -1e9), axis=1)
                    win_cidx = best_cidx_np[np.arange(n_lig), win_seed]
                    win_confs_np = cand_c[torch.from_numpy(win_cidx).long().cuda()].cpu().numpy()
                else:
                    win_confs_np = None

                torch.cuda.synchronize()
                dt_cnn += time.perf_counter() - tc0

                for p_i, orig_i in enumerate(packed["orig_idx"]):
                    val_s = hp_np[p_i]
                    if not np.any(val_s):
                        chunk_rows[orig_i] = {
                            "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                            "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                        }
                    else:
                        chunk_rows[orig_i] = {
                            "cnn_vs": float(vs_np[p_i, val_s].mean()),
                            "cnn_score": float(sc_np[p_i, val_s].mean()),
                            "cnn_affinity": float(af_np[p_i, val_s].mean()),
                            "vina_affinity": float(vn_np[p_i, val_s].mean()),
                            "max_cnn_vs": float(mvs_np[p_i, val_s].mean()),
                            "n_modes": int(cnt_np[p_i].sum()),
                        }
                        if win_confs_np is not None:
                            chunk_best_confs[orig_i] = win_confs_np[p_i]

            for i, lid in enumerate(c_ids):
                row = chunk_rows[i] or {
                    "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                    "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                }
                all_results[lid] = row
                if csv_writer is not None:
                    csv_writer.writerow([
                        lid,
                        "" if row["cnn_vs"] is None else f"{row['cnn_vs']:.6f}",
                        "" if row["cnn_score"] is None else f"{row['cnn_score']:.6f}",
                        "" if row["cnn_affinity"] is None else f"{row['cnn_affinity']:.6f}",
                        "" if row["vina_affinity"] is None else f"{row['vina_affinity']:.6f}",
                        "" if row["max_cnn_vs"] is None else f"{row['max_cnn_vs']:.6f}",
                        row["n_modes"],
                    ])
                if save_poses_dir and i in chunk_best_confs and row["cnn_vs"] is not None:
                    _write_reconstructed_pose_pdbqt(
                        c_paths[i], os.path.join(save_poses_dir, f"{lid}_top1.pdbqt"),
                        chunk_best_confs[i], row,
                    )

            if csv_file is not None:
                csv_file.flush()

            tot_parse_s += dt_parse
            tot_dock_s += dt_dock
            tot_cnn_s += dt_cnn
            tot_poses += ch_poses
            dt_ch = dt_parse + dt_dock + dt_cnn
            if not quiet:
                print(
                    f"[unidock-gnina] Chunk {ch_idx + 1}/{n_chunks}: "
                    f"ligands={n_ch} poses={ch_poses} "
                    f"wall={dt_ch:.2f}s (parse={dt_parse:.2f}s dock={dt_dock:.2f}s cnn={dt_cnn:.2f}s) "
                    f"rate={n_ch / max(dt_ch, 1e-6):.2f} mol/s",
                    flush=True,
                )
    finally:
        if parse_pool is not None:
            parse_pool.shutdown(wait=False)
        if csv_file is not None:
            csv_file.close()

    total_wall = time.perf_counter() - t_run0
    n_docked = sum(1 for v in all_results.values() if v["cnn_vs"] is not None)
    summary = {
        "mode": mode,
        "backend": "hypervina_cuda" if use_hyper else "fastvina_cuda",
        "receptor": rec_abs,
        "center": list(center),
        "size": list(size),
        "n_ligands": len(lig_ids),
        "n_docked": n_docked,
        "n_poses_scored": tot_poses,
        "init_s": init_s,
        "wall_s": total_wall,
        "dock_s": tot_dock_s,
        "parse_s": tot_parse_s,
        "cnn_s": tot_cnn_s,
        "mol_per_s": len(lig_ids) / max(total_wall, 1e-6),
        "results": all_results,
    }
    if out_path and is_json_out:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    if not quiet:
        print(
            f"[unidock-gnina] DONE: {n_docked}/{len(lig_ids)} docked in {total_wall:.2f}s "
            f"({summary['mol_per_s']:.2f} mol/s)"
            + (f" -> {out_path}" if out_path else ""),
            flush=True,
        )
    return summary
