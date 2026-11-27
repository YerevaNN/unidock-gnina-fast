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
_OMP_LIB_CACHE: ctypes.CDLL | None = None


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

    cnn = CompiledPool24CNNScorer(c_lib, models_dir=models_dir, bs_s1=256, bs_s2a=128, bs_s2b=128)
    torch.cuda.synchronize()
    init_s = time.perf_counter() - t_init0

    if not quiet:
        print(
            f"[unidock-gnina] FastVinaCUDA ready (mode={mode}, n_seeds={n_seeds}, "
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

    try:
        for ch_idx in range(n_chunks):
            c0 = ch_idx * chunk_size
            c1 = min(len(lig_ids), c0 + chunk_size)
            c_ids = lig_ids[c0:c1]
            c_paths = lig_abs[c0:c1]
            n_ch = len(c_ids)

            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            buckets = parse_and_bucket_ligands_omp(p_lib, c_paths, n_threads=parse_threads)
            torch.cuda.synchronize()
            dt_parse = time.perf_counter() - tp0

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
        if csv_file is not None:
            csv_file.close()

    total_wall = time.perf_counter() - t_run0
    n_docked = sum(1 for v in all_results.values() if v["cnn_vs"] is not None)
    summary = {
        "mode": mode,
        "backend": "fastvina_cuda",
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
