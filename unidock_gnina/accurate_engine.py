"""High-accuracy, high-throughput docking & consensus scoring engine (`accurate` mode, v0.4).

Combines four cleanly decoupled, GPU-accelerated stages:
  1. AccurateVinaCUDA MC search (`LBFGS_M=8`, DOF-adaptive search depth `48 + 4*nt`, balanced
     rigid + multi-torsion crankshaft + coupled MC moves, full chain budgets `512/768/1024 x 2`;
     warp-cooperative 32-threads/chain kernel for low-batch latency, 1-thread/chain for batch VS).
  2. GPU-native pooled PosePool clustering (cross-seed dedup on GPU, adaptive `min_rmsd`,
     `max_modes=80`, `dVina <= 6.0 kcal/mol`, `Vina <= 0` clash filter).
  3. Batched orthogonal consensus scoring:
       - Exact GNINA v1.3.3 3D-CNN 3-model ensemble via HyperCNNScorer (unpadded eager Pool24
         for low-batch <= 80 poses, compiled TC-Crop S=16 + AddmmTransposedDense13 for batches)
       - Zero-dependency factorized GenScore `GT_ft_0.5` 3-model GraphTransformer ensemble
         (strictly blind docking-box pocket `box_pad=2.0 A`, parallel CPU graph build + batched GPU MDN)
       - Exact AutoDock Vina physics energy
     Ranked within-ligand by parameter-free `z(GNINA) + z(GenScore) + 0.5 * z(-Vina)`.
  4. Fused warp-parallel CUDA Stage-4 torsion-tree Top-1 polish minimizing
     `-E_GenScore_smooth + 2.0 * E_Vina + PB_steric_wall(0.80)` in exact internal coordinates
     (preserves covalent bond lengths, angles, rings, and chirality by construction).
"""
from __future__ import annotations

import csv
import ctypes
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
import time
from typing import Sequence

import numpy as np
import torch

from .fast_vina_engine import (
    BUCKET_SPECS,
    HyperCNNScorer,
    _CNN_SCORER_CACHE,
    _CSRC_DIR,
    _file_sha16,
    _write_reconstructed_pose_pdbqt,
    build_receptor_spatial_cells,
    find_nvcc,
    get_fast_tree_omp_lib,
    get_fast_vina_cuda_lib,
    get_hyper_vina_cuda_lib,
    parse_and_bucket_ligands_omp,
    parse_receptor_for_vina_and_cnn,
)
from .genscore_scorer import FactorizedGenScoreScorer
from .models import get_cache_dir

_ACC_CUDA_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_GENSCORE_SCORER_CACHE: dict[tuple, FactorizedGenScoreScorer] = {}
_TRITON_DUAL_DENSE_CACHE: dict[tuple, object] = {}


def get_accurate_vina_cuda_lib() -> ctypes.CDLL:
    """Compile (on first run) and load the native AccurateVinaCUDA shared library."""
    if not torch.cuda.is_available():
        raise RuntimeError("AccurateVinaCUDA (`accurate` mode) requires a CUDA-capable NVIDIA GPU.")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"

    override_so = os.environ.get("ACCURATE_VINA_CUDA_LIB")
    if override_so and os.path.isfile(override_so):
        key = os.path.abspath(override_so)
        if key not in _ACC_CUDA_LIB_CACHE:
            _ACC_CUDA_LIB_CACHE[key] = _bind_accurate_cuda_lib(override_so)
        return _ACC_CUDA_LIB_CACHE[key]

    cu_path = os.path.join(_CSRC_DIR, "accurate_vina_cuda.cu")
    if not os.path.isfile(cu_path):
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")

    tag = f"{arch}_{_file_sha16(cu_path)}"
    if tag in _ACC_CUDA_LIB_CACHE:
        return _ACC_CUDA_LIB_CACHE[tag]

    build_dir = os.path.join(get_cache_dir(), "build")
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"libaccurate_vina_{tag}.so")
    if not os.path.isfile(so_path):
        nvcc = find_nvcc()
        if not nvcc:
            raise RuntimeError("Could not find `nvcc` to compile AccurateVinaCUDA kernels.")
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        # Do NOT cap registers via --maxrregcount: LBFGS_M=8 runs ~2x faster without DRAM spills!
        cmd = [
            nvcc, "-O3", "-std=c++17", "--use_fast_math", f"-arch={arch}",
            "-shared", "-Xcompiler", "-fPIC", "-o", tmp_so, cu_path,
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0:
            if os.path.exists(tmp_so):
                os.remove(tmp_so)
            raise RuntimeError(f"nvcc compilation failed for accurate_vina_cuda ({arch}):\n{p.stdout[-1500:]}")
        os.replace(tmp_so, so_path)

    lib = _bind_accurate_cuda_lib(so_path)
    _ACC_CUDA_LIB_CACHE[tag] = lib
    return lib


def _bind_accurate_cuda_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    lib.launch_accurate_vina_mc.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_uint64,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_accurate_vina_mc_stream.argtypes = list(lib.launch_accurate_vina_mc.argtypes) + [
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_cluster_and_expand_accurate.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_refine_genscore_vina_cuda.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_gs_posepool_dedup_gpu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def _zscore_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)


def _greedy_rmsd_dedup(coords_np: np.ndarray, order_idxs: np.ndarray, min_rmsd: float = 1.25, max_keep: int = 32) -> list[int]:
    """Greedy heavy-atom RMSD deduplication on [M, A, 3] numpy coordinates."""
    kept: list[int] = []
    kept_pts: list[np.ndarray] = []
    r2_thr = float(min_rmsd * min_rmsd)
    for idx in order_idxs:
        pts = coords_np[int(idx)]
        ok = True
        for kp in kept_pts:
            diff = pts - kp
            if float(np.mean(np.sum(diff * diff, axis=-1))) < r2_thr:
                ok = False
                break
        if ok:
            kept.append(int(idx))
            kept_pts.append(pts)
            if len(kept) >= max_keep:
                break
    return kept


def _score_gnina_3models(
    cnn: HyperCNNScorer,
    bid: int,
    cells: dict,
    packed: dict,
    heavy_xyz_g: torch.Tensor,
    centers_g: torch.Tensor,
    slots_g: torch.Tensor,
    ligs_g: torch.Tensor,
    triton_dual_dense=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score poses with exact 3-model GNINA v1.3.3 ensemble.
    Uses unpadded exact Pool24 eager pass when N <= 80 (avoids 3x-256x padding waste on 1-lig & Stage-4),
    and full compiled HyperCNNScorer (TC-Crop S=16 + CUDA graphs) for larger batches."""
    n = int(slots_g.shape[0])
    if n == 0:
        z = torch.zeros(0, dtype=torch.float32, device="cuda")
        return z, z
    if n <= 80:
        # Bucket to fixed shapes {1, 16, 32, 64, 80} so cuDNN benchmark never re-tunes per-N!
        nb = 1 if n == 1 else (16 if n <= 16 else (32 if n <= 32 else (64 if n <= 64 else 80)))
        sl = slots_g if n == nb else torch.cat([slots_g, slots_g[:1].expand(nb - n)])
        lg = ligs_g if n == nb else torch.cat([ligs_g, ligs_g[:1].expand(nb - n)])
        cmin = cells["cmin"]
        dims = cells["dims"]
        vox = cnn.vox24[:nb]
        fc_mod = getattr(cnn.fc_fallback, "_orig_mod", cnn.fc_fallback)
        td0_mod = getattr(cnn.td0_c, "_orig_mod", cnn.td0_c)
        td1_mod = getattr(cnn.td1_c, "_orig_mod", cnn.td1_c)
        with torch.no_grad():
            cnn.c_lib.launch_vox_pool24_cl3d_fp16_prod(
                bid, nb, 0,
                cells["xyz"].data_ptr(), cells["ch"].data_ptr(), cells["rad"].data_ptr(),
                cells["cell_start"].data_ptr(), cells["cell_end"].data_ptr(),
                cmin[0], cmin[1], cmin[2], cells["inv_cs"], dims[0], dims[1], dims[2],
                heavy_xyz_g.data_ptr(), sl.data_ptr(), lg.data_ptr(),
                packed["lig_nh_g"].data_ptr(), packed["lig_hch_g"].data_ptr(), packed["lig_hrad_g"].data_ptr(),
                centers_g.data_ptr(), vox.data_ptr(),
            )
            s1, a1 = fc_mod(vox)
            cnn.c_lib.launch_vox_pool24_cl3d_fp16_prod(
                bid, nb, 1,
                cells["xyz"].data_ptr(), cells["ch"].data_ptr(), cells["rad"].data_ptr(),
                cells["cell_start"].data_ptr(), cells["cell_end"].data_ptr(),
                cmin[0], cmin[1], cmin[2], cells["inv_cs"], dims[0], dims[1], dims[2],
                heavy_xyz_g.data_ptr(), sl.data_ptr(), lg.data_ptr(),
                packed["lig_nh_g"].data_ptr(), packed["lig_hch_g"].data_ptr(), packed["lig_hrad_g"].data_ptr(),
                centers_g.data_ptr(), vox.data_ptr(),
            )
            s2a, a2a = td0_mod(vox)
            s2b, a2b = td1_mod(vox)
        return ((s1 + s2a + s2b) / 3.0)[:n], ((a1 + a2a + a2b) / 3.0)[:n]

    s1, a1 = cnn.score_model(bid, cells, packed, heavy_xyz_g, centers_g, slots_g, ligs_g, "s1")
    if triton_dual_dense is not None:
        s2a, a2a, s2b, a2b = triton_dual_dense.score_both(
            bid, cells, packed, heavy_xyz_g, centers_g, slots_g, ligs_g
        )
    else:
        s2a, a2a = cnn.score_model(bid, cells, packed, heavy_xyz_g, centers_g, slots_g, ligs_g, "s2a")
        s2b, a2b = cnn.score_model(bid, cells, packed, heavy_xyz_g, centers_g, slots_g, ligs_g, "s2b")
    return (s1 + s2a + s2b) / 3.0, (a1 + a2a + a2b) / 3.0


def dock_and_score_accurate(
    receptor_path: str,
    ligand_paths: Sequence[str],
    center: Sequence[float],
    size: Sequence[float],
    out_path: str | None = None,
    save_poses_dir: str | None = None,
    models_dir: str | None = None,
    genscore_models_dir: str | None = None,
    chunk_size: int = 1024,
    seed: int = 42,
    parse_threads: int = 0,
    n_seeds: int = 2,
    chains_by_bucket: tuple[int, int, int] = (512, 768, 1024),
    depth_by_bucket: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = ((48, 4), (48, 4), (48, 4)),
    num_modes: int = 80,
    min_rmsd_by_bucket: tuple[float, float, float] = (1.25, 1.50, 1.75),
    energy_range: float = 6.0,
    spacing: float = 0.375,
    box_pad: float = 2.0,
    refine_top1: bool = True,
    refine_lambda_vina: float = 2.0,
    refine_steps: int = 50,
    pol_start: int = 6,
    fast_exp: int = 0,
    mid_frac1: float = 0.50,
    prune_margin1: float = 5.5,
    mid_frac2: float = 0.0,
    prune_margin2: float = 0.0,
    cnn_cascade_topk: int = 24,
    genscore_n_models: int = 3,
    gs_guided_cluster: bool = True,
    use_compile: bool = True,
    quiet: bool = False,
) -> dict:
    """Run high-accuracy, GPU-fused 4-stage docking + GNINA/GenScore/Vina consensus + CUDA polish."""
    if not ligand_paths:
        raise ValueError("No ligand PDBQT files provided.")

    rec_abs = os.path.abspath(receptor_path)
    lig_abs = [os.path.abspath(p) for p in ligand_paths]
    raw_stems = [os.path.splitext(os.path.basename(p))[0] for p in lig_abs]
    has_dup_stems = len(set(raw_stems)) != len(raw_stems)
    lig_ids = [f"{i:07d}_{st}" for i, st in enumerate(raw_stems)] if has_dup_stems else raw_stems

    if save_poses_dir:
        os.makedirs(save_poses_dir, exist_ok=True)

    t_init0 = time.perf_counter()
    c_lib = get_fast_vina_cuda_lib()
    h_lib = get_hyper_vina_cuda_lib()
    a_lib = get_accurate_vina_cuda_lib()
    p_lib = get_fast_tree_omp_lib()

    v_xyz, v_xs, c_xyz, c_ch, c_rad = parse_receptor_for_vina_and_cnn(rec_abs, center, size)
    cells = build_receptor_spatial_cells(c_xyz, c_ch, c_rad, cell_size=2.5)

    # Pre-filter receptor heavy atoms for Stage-4 steric-clash wall to box + 4.0 A (~10x fewer atoms!)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    hx, hy, hz = 0.5 * float(size[0]) + 4.0, 0.5 * float(size[1]) + 4.0, 0.5 * float(size[2]) + 4.0
    in_clash_box = (
        (np.abs(c_xyz[:, 0] - cx) <= hx)
        & (np.abs(c_xyz[:, 1] - cy) <= hy)
        & (np.abs(c_xyz[:, 2] - cz) <= hz)
    )
    rec_clash_xyz_g = torch.from_numpy(np.ascontiguousarray(c_xyz[in_clash_box], dtype=np.float32)).cuda()
    rec_clash_rad_g = torch.from_numpy(np.ascontiguousarray(c_rad[in_clash_box], dtype=np.float32)).cuda()
    n_rec_clash = int(rec_clash_xyz_g.size(0))

    ni = int(round(size[0] / spacing)) + 1
    nj = int(round(size[1] / spacing)) + 1
    nk = int(round(size[2] / spacing)) + 1
    ix = cx - 0.5 * (ni - 1) * spacing
    iy = cy - 0.5 * (nj - 1) * spacing
    iz = cz - 0.5 * (nk - 1) * spacing
    lut_g = torch.empty(19 * 19 * 2048, dtype=torch.float32, device="cuda")
    g32 = torch.empty((19, ni, nj, nk), dtype=torch.float32, device="cuda")
    v_xyz_g = torch.from_numpy(np.ascontiguousarray(v_xyz)).cuda()
    v_xs_g = torch.from_numpy(np.ascontiguousarray(v_xs)).cuda()
    c_lib.launch_build_vina_grids_prod(
        v_xyz_g.data_ptr(), v_xs_g.data_ptr(), len(v_xyz),
        lut_g.data_ptr(), g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing),
    )
    del lut_g, v_xyz_g, v_xs_g

    dev_idx = int(torch.cuda.current_device())
    mkey = os.path.abspath(models_dir) if models_dir else ""
    skey = ("hyper", mkey, dev_idx)
    cnn = _CNN_SCORER_CACHE.get(skey)
    if cnn is None:
        cnn = HyperCNNScorer(c_lib, h_lib, models_dir=models_dir, use_compile=use_compile)
        _CNN_SCORER_CACHE[skey] = cnn
    if len(lig_ids) >= 16:
        cnn.precompute_receptor(c_xyz, c_ch, c_rad, center, size)
    else:
        cnn._rec_static = None

    triton_dual_dense = None
    if len(lig_ids) >= 8:
        tkey = (mkey, dev_idx, bool(use_compile), int(cnn.bs_s2))
        triton_dual_dense = _TRITON_DUAL_DENSE_CACHE.get(tkey)
        if triton_dual_dense is None:
            try:
                from .triton_accurate_mega import HAS_TRITON, TritonDualDense13Scorer
                if HAS_TRITON:
                    td0_raw = getattr(cnn.td0_c, "_orig_mod", cnn.td0_c)
                    td1_raw = getattr(cnn.td1_c, "_orig_mod", cnn.td1_c)
                    triton_dual_dense = TritonDualDense13Scorer(
                        c_lib, td0_raw, td1_raw, bs=cnn.bs_s2, use_compile=use_compile
                    )
                    _TRITON_DUAL_DENSE_CACHE[tkey] = triton_dual_dense
            except Exception:
                triton_dual_dense = None

    gs_key = (os.path.abspath(genscore_models_dir) if genscore_models_dir else "", genscore_n_models, dev_idx)
    gs = _GENSCORE_SCORER_CACHE.get(gs_key)
    if gs is None:
        gs = FactorizedGenScoreScorer(models_dir=genscore_models_dir, n_models=genscore_n_models, device="cuda")
        _GENSCORE_SCORER_CACHE[gs_key] = gs

    pocket_cache = gs.precompute_receptor(rec_abs, center, size, box_pad=box_pad)
    ppos_c = pocket_cache["pos_clean"].contiguous()
    n_res_p = int(pocket_cache["n_res"])
    max_res_a = int(pocket_cache["max_atoms"])
    torch.cuda.synchronize()
    t_init = time.perf_counter() - t_init0

    csv_file = None
    csv_writer = None
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        csv_file = open(out_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["ligand_id", "cnn_vs", "cnn_score", "cnn_affinity", "genscore", "vina_affinity", "n_modes"])

    n_total = len(lig_abs)
    eff_gs_cluster = bool(gs_guided_cluster)
    eff_mid_frac1 = 0.0 if eff_gs_cluster else float(mid_frac1)
    eff_prune_margin1 = 0.0 if eff_gs_cluster else float(prune_margin1)
    eff_chunk_size = min(chunk_size, 256) if eff_gs_cluster else chunk_size
    n_threads = parse_threads if parse_threads > 0 else min(16, os.cpu_count() or 4)
    all_results: dict[str, dict] = {}
    t_dock_all0 = time.perf_counter()
    tot_mc_s = tot_score_s = tot_ref_s = 0.0

    try:
        for ch_start in range(0, n_total, eff_chunk_size):
            ch_end = min(ch_start + eff_chunk_size, n_total)
            c_paths = lig_abs[ch_start:ch_end]
            c_ids = lig_ids[ch_start:ch_end]
            n_ch = len(c_paths)

            buckets = parse_and_bucket_ligands_omp(p_lib, c_paths, n_threads=n_threads)
            chunk_rows: list[dict | None] = [None] * n_ch
            chunk_best_confs: dict[int, np.ndarray] = {}

            # Pre-split Bucket 0 into concurrent 2-stream XXS (<=28a,<=6t,<=200p) || S when beneficial!
            work_items: list[tuple[int, dict, torch.Tensor | None, torch.Tensor | None]] = []
            # Background CPU executor to hide 100% of RDKit/obabel GenScore graph building behind GPU MC!
            _gs_bg_pool = ThreadPoolExecutor(max_workers=1)
            try:
                for bid, packed in buckets.items():
                    max_a, max_t, _, _ = BUCKET_SPECS[bid]
                    n_lig = packed["n_lig"]
                    cps = chains_by_bucket[bid]
                    chains_tot = n_seeds * cps
                    base_d, dpr = depth_by_bucket[bid]
                    use_fast_split = (
                        bid == 0
                        and n_lig >= 16
                        and fast_exp == 0
                    )
                    if use_fast_split:
                        descs_np = packed["descs_g"].cpu().numpy().view(np.int32).reshape(-1, 10)
                        xxs_mask = (
                            (descs_np[:, 1] <= 28)
                            & ((descs_np[:, 4] - 1) <= 6)
                            & (descs_np[:, 6] <= 200)
                        )
                        n_xxs = int(xxs_mask.sum())
                        n_non = n_lig - n_xxs
                        if n_xxs >= 8 and n_non >= 8:
                            orig_arr = packed["orig_idx"]
                            xxs_orig = [orig_arr[i] for i in range(n_lig) if xxs_mask[i]]
                            non_orig = [orig_arr[i] for i in range(n_lig) if not xxs_mask[i]]
                            pk_non = parse_and_bucket_ligands_omp(
                                p_lib, [c_paths[oi] for oi in non_orig], n_threads=n_threads
                            )[0]
                            pk_xxs = parse_and_bucket_ligands_omp(
                                p_lib, [c_paths[oi] for oi in xxs_orig], n_threads=n_threads
                            )[0]
                            # Remap orig_idx back to exact chunk indices!
                            pk_non["orig_idx"] = [non_orig[i] for i in pk_non["orig_idx"]]
                            pk_xxs["orig_idx"] = [xxs_orig[i] for i in pk_xxs["orig_idx"]]

                            # Launch CPU GenScore graph build for BOTH sub-batches asynchronously NOW!
                            non_paths_b = [c_paths[oi] for oi in pk_non["orig_idx"]]
                            xxs_paths_b = [c_paths[oi] for oi in pk_xxs["orig_idx"]]
                            fut_both = _gs_bg_pool.submit(
                                gs.build_ligand_graphs_batch, non_paths_b + xxs_paths_b, n_threads
                            )

                            t_mc0 = time.perf_counter()
                            ce_non = torch.empty((pk_non["n_lig"], chains_tot), dtype=torch.float32, device="cuda")
                            cc_non = torch.empty((pk_non["n_lig"], chains_tot, 7 + max_t), dtype=torch.float32, device="cuda")
                            q_non = torch.empty(pk_non["n_lig"], dtype=torch.int32, device="cuda")
                            bo_non = torch.empty(pk_non["n_lig"] * 9, dtype=torch.int32, device="cuda")

                            ce_xxs = torch.empty((pk_xxs["n_lig"], chains_tot), dtype=torch.float32, device="cuda")
                            cc_xxs = torch.empty((pk_xxs["n_lig"], chains_tot, 7 + max_t), dtype=torch.float32, device="cuda")
                            q_xxs = torch.empty(pk_xxs["n_lig"], dtype=torch.int32, device="cuda")
                            bo_xxs = torch.empty(pk_xxs["n_lig"] * 9, dtype=torch.int32, device="cuda")

                            s1_mc, s2_mc = torch.cuda.Stream(), torch.cuda.Stream()
                            ev_ready = torch.cuda.Event()
                            ev_ready.record(torch.cuda.current_stream())
                            s1_mc.wait_event(ev_ready)
                            s2_mc.wait_event(ev_ready)

                            a_lib.launch_accurate_vina_mc_stream(
                                0, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                                pk_non["descs_g"].data_ptr(), pk_non["lxyz_g"].data_ptr(), pk_non["xs_g"].data_ptr(),
                                pk_non["par_g"].data_ptr(), pk_non["ab_g"].data_ptr(), pk_non["ae_g"].data_ptr(),
                                pk_non["ro_g"].data_ptr(), pk_non["ra_g"].data_ptr(), pk_non["pairs_g"].data_ptr(),
                                pk_non["n_lig"], chains_tot, base_d, dpr, 0, 0, 10, 10.0, 25.0,
                                1, 1.2, 1.2, int(pol_start), int(fast_exp),
                                float(eff_mid_frac1), float(eff_prune_margin1), float(mid_frac2), float(prune_margin2),
                                q_non.data_ptr(), bo_non.data_ptr(), 0, int(seed),
                                cx, cy, cz, float(size[0]), float(size[1]), float(size[2]),
                                ce_non.data_ptr(), cc_non.data_ptr(), 7 + max_t, s1_mc.cuda_stream,
                            )
                            a_lib.launch_accurate_vina_mc_stream(
                                -1, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                                pk_xxs["descs_g"].data_ptr(), pk_xxs["lxyz_g"].data_ptr(), pk_xxs["xs_g"].data_ptr(),
                                pk_xxs["par_g"].data_ptr(), pk_xxs["ab_g"].data_ptr(), pk_xxs["ae_g"].data_ptr(),
                                pk_xxs["ro_g"].data_ptr(), pk_xxs["ra_g"].data_ptr(), pk_xxs["pairs_g"].data_ptr(),
                                pk_xxs["n_lig"], chains_tot, base_d, dpr, 0, 0, 10, 10.0, 25.0,
                                1, 1.2, 1.2, int(pol_start), int(fast_exp),
                                float(eff_mid_frac1), float(eff_prune_margin1), float(mid_frac2), float(prune_margin2),
                                q_xxs.data_ptr(), bo_xxs.data_ptr(), 0, int(seed),
                                cx, cy, cz, float(size[0]), float(size[1]), float(size[2]),
                                ce_xxs.data_ptr(), cc_xxs.data_ptr(), 7 + max_t, s2_mc.cuda_stream,
                            )
                            torch.cuda.synchronize()
                            tot_mc_s += time.perf_counter() - t_mc0
                            all_g = fut_both.result()
                            pk_non["_pre_gs_graphs"] = all_g[: pk_non["n_lig"]]
                            pk_xxs["_pre_gs_graphs"] = all_g[pk_non["n_lig"] :]
                            work_items.append((0, pk_non, ce_non, cc_non))
                            work_items.append((0, pk_xxs, ce_xxs, cc_xxs))
                            continue
                        elif n_xxs == n_lig:
                            packed["_mc_bid"] = -1
                    work_items.append((bid, packed, None, None))

                for bid, packed, pre_ce, pre_cc in work_items:
                    max_a, max_t, _, _ = BUCKET_SPECS[bid]
                    n_lig = packed["n_lig"]
                    cps = chains_by_bucket[bid]
                    chains_tot = n_seeds * cps
                    base_d, dpr = depth_by_bucket[bid]

                    # ------------------------------------------------------------
                    # STAGE 1 + 2: AccurateVinaCUDA MC + GPU Pooled Clustering
                    # ------------------------------------------------------------
                    fut_gs_graphs = None
                    pre_graphs = packed.pop("_pre_gs_graphs", None)
                    if pre_graphs is None:
                        b_paths_bg = [c_paths[orig_i] for orig_i in packed["orig_idx"]]
                        fut_gs_graphs = _gs_bg_pool.submit(
                            gs.build_ligand_graphs_batch, b_paths_bg, n_threads
                        )

                    t_mc0 = time.perf_counter()
                    if pre_ce is not None and pre_cc is not None:
                        cand_e, cand_c = pre_ce, pre_cc
                    else:
                        cand_e = torch.empty((n_lig, chains_tot), dtype=torch.float32, device="cuda")
                        cand_c = torch.empty((n_lig, chains_tot, 7 + max_t), dtype=torch.float32, device="cuda")
                        lig_next_chain = torch.empty(n_lig, dtype=torch.int32, device="cuda")
                        lig_best_ord = torch.empty(n_lig * 9, dtype=torch.int32, device="cuda")
                        mc_bid = int(packed.pop("_mc_bid", bid))
                        a_lib.launch_accurate_vina_mc_stream(
                            mc_bid, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                            packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(), packed["xs_g"].data_ptr(),
                            packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                            packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["pairs_g"].data_ptr(),
                            n_lig, chains_tot, base_d, dpr, 0, 0, 10, 10.0, 25.0,
                            1, 1.2, 1.2,
                            int(pol_start), int(fast_exp),
                            float(eff_mid_frac1), float(eff_prune_margin1), float(mid_frac2), float(prune_margin2),
                            lig_next_chain.data_ptr(), lig_best_ord.data_ptr(),
                            0, int(seed),
                            cx, cy, cz, float(size[0]), float(size[1]), float(size[2]),
                            cand_e.data_ptr(), cand_c.data_ptr(), 7 + max_t, 0,
                        )

                    # GPU pooled cross-seed clustering (n_seed_groups=1, cands_per_group=chains_tot, no_clash=1!)
                    # In pose-prediction mode (eff_gs_cluster), expand up to 512 0.5A modes within a clean 4.5 kcal/mol
                    # physics window and select the diverse union of Top-32 Hybrid U Top-32 GenScore U Top-32 Vina!
                    exp_max_m = 512 if eff_gs_cluster else num_modes
                    exp_min_r = 0.50 if eff_gs_cluster else float(min_rmsd_by_bucket[bid])
                    exp_er = min(float(energy_range), 4.5) if eff_gs_cluster else float(energy_range)
                    grp_cnt = torch.zeros(n_lig, dtype=torch.int32, device="cuda")
                    out_v = torch.empty(n_lig * exp_max_m, dtype=torch.float32, device="cuda")
                    out_ctr = torch.empty((n_lig * exp_max_m, 3), dtype=torch.float32, device="cuda")
                    out_h = torch.empty((n_lig * exp_max_m, max_a, 3), dtype=torch.float32, device="cuda")
                    out_cidx = torch.empty(n_lig * exp_max_m, dtype=torch.int32, device="cuda")
                    a_lib.launch_cluster_and_expand_accurate(
                        bid, packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(),
                        packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                        packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["hidx_g"].data_ptr(),
                        cand_e.data_ptr(), cand_c.data_ptr(),
                        n_lig, 1, chains_tot, exp_max_m, exp_min_r, exp_er, 1,
                        grp_cnt.data_ptr(), out_v.data_ptr(), out_ctr.data_ptr(), out_h.data_ptr(),
                        out_cidx.data_ptr(), 0,
                    )
                    torch.cuda.synchronize()
                    tot_mc_s += time.perf_counter() - t_mc0

                    # ------------------------------------------------------------
                    # STAGE 3: Batched HyperCNN (3-model exact) + Batched GenScore
                    # ------------------------------------------------------------
                    t_sc0 = time.perf_counter()
                    cnts_np = grp_cnt.cpu().numpy()
                    total_modes = int(cnts_np.sum())
                    if total_modes == 0:
                        if fut_gs_graphs is not None:
                            fut_gs_graphs.result()
                        for orig_i in packed["orig_idx"]:
                            chunk_rows[orig_i] = {
                                "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                                "genscore": None, "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                            }
                        continue

                    # Build flat index arrays for ALL valid modes across ALL ligands in this bucket!
                    slots_list, ligs_list = [], []
                    pose_offs = [0]
                    for p_i in range(n_lig):
                        cnt = int(cnts_np[p_i])
                        if cnt > 0:
                            base_s = p_i * exp_max_m
                            slots_list.append(np.arange(base_s, base_s + cnt, dtype=np.int32))
                            ligs_list.append(np.full(cnt, p_i, dtype=np.int32))
                        pose_offs.append(pose_offs[-1] + cnt)
                    slots_g = torch.from_numpy(np.concatenate(slots_list)).cuda()
                    ligs_g = torch.from_numpy(np.concatenate(ligs_list)).cuda()

                    # Collect overlapped CPU ligand graphs -> single Triton MDN head + single Triton AABB pose score!
                    v_all_np = out_v[slots_g.long()].cpu().numpy()
                    cidx_all_np = out_cidx[slots_g.long()].cpu().numpy()
                    gs_graphs = pre_graphs if pre_graphs is not None else fut_gs_graphs.result()
                    all_pi, all_sig, all_mu, nl_counts = gs.compute_mdn_from_graphs(gs_graphs)
                    n_gauss = int(all_pi.shape[-1])
                    lig_nh_np = packed["lig_nh_g"].cpu().numpy()

                    mdn_atom_offs = []
                    atom_off = 0
                    safe_na = []
                    for p_i in range(n_lig):
                        nl = nl_counts[p_i]
                        mdn_atom_offs.append(atom_off)
                        safe_na.append(min(int(lig_nh_np[p_i]), int(nl)))
                        atom_off += nl

                    lig_safe_na_g = torch.tensor(safe_na, dtype=torch.int32, device="cuda")
                    lig_aoff_g = torch.tensor(mdn_atom_offs, dtype=torch.int32, device="cuda")
                    gs_s_all = gs.score_poses_batch_triton(
                        out_h, slots_g, ligs_g, lig_safe_na_g, lig_aoff_g,
                        all_pi, all_sig, all_mu, dist_thresh=5.0,
                    ).cpu().numpy()

                    if eff_gs_cluster:
                        # GenScore-guided diverse hybrid PosePool on GPU: Top-32 Hybrid U Top-32 GenScore U Top-32 Vina!
                        # Zero D2H copy of heavy coordinates (out_h); 100% exact greedy RMSD order on GPU!
                        max_cand = int(cnts_np.max())
                        max_keep = 32
                        ord_np = np.zeros((n_lig, 3, max_cand), dtype=np.int32)
                        for p_i in range(n_lig):
                            p0, p1 = pose_offs[p_i], pose_offs[p_i + 1]
                            cnt = p1 - p0
                            if cnt <= 0:
                                continue
                            gs_p = gs_s_all[p0:p1]
                            v_p = v_all_np[p0:p1]
                            hyb_p = _zscore_np(gs_p) + 0.5 * _zscore_np(-v_p)
                            ord_np[p_i, 0, :cnt] = np.argsort(-hyb_p).astype(np.int32)
                            ord_np[p_i, 1, :cnt] = np.argsort(-gs_p).astype(np.int32)
                            ord_np[p_i, 2, :cnt] = np.argsort(v_p).astype(np.int32)
                        ord_g = torch.from_numpy(ord_np).cuda()
                        kept_g = torch.empty((n_lig, 3, max_keep), dtype=torch.int32, device="cuda")
                        nkept_g = torch.zeros((n_lig, 3), dtype=torch.int32, device="cuda")
                        a_lib.launch_gs_posepool_dedup_gpu(
                            out_h.data_ptr(), grp_cnt.data_ptr(), packed["lig_nh_g"].data_ptr(),
                            ord_g.data_ptr(), n_lig, exp_max_m, max_cand, max_a,
                            1.25, max_keep, kept_g.data_ptr(), nkept_g.data_ptr(),
                        )
                        kept_np = kept_g.cpu().numpy()
                        nkept_np = nkept_g.cpu().numpy()
                        slots_np = slots_g.cpu().numpy()
                        sel_g_idxs = []
                        keep_offs = [0]
                        for p_i in range(n_lig):
                            p0, p1 = pose_offs[p_i], pose_offs[p_i + 1]
                            if p1 == p0:
                                keep_offs.append(keep_offs[-1])
                                continue
                            seen_loc: set[int] = set()
                            union_loc: list[int] = []
                            for li_list in range(3):
                                nk_l = int(nkept_np[p_i, li_list])
                                for ci_k in range(nk_l):
                                    li = int(kept_np[p_i, li_list, ci_k])
                                    if li not in seen_loc:
                                        seen_loc.add(li)
                                        union_loc.append(li)
                            sel_g_idxs.append(p0 + np.asarray(union_loc, dtype=np.int64))
                            keep_offs.append(keep_offs[-1] + len(union_loc))
                        sel_idx_np = np.concatenate(sel_g_idxs)
                        sel_idx_g = torch.from_numpy(sel_idx_np).cuda()
                        sel_slots_g = torch.from_numpy(slots_np[sel_idx_np]).cuda()
                        sel_ligs_g = ligs_g[sel_idx_g]
                        gn_s_t, gn_a_t = _score_gnina_3models(
                            cnn, bid, cells, packed, out_h, out_ctr, sel_slots_g, sel_ligs_g,
                            triton_dual_dense=triton_dual_dense,
                        )
                        gn_s_sub = gn_s_t.cpu().numpy()
                        gn_a_sub = gn_a_t.cpu().numpy()
                        gs_s_sub = gs_s_all[sel_idx_np]
                        v_sub = v_all_np[sel_idx_np]
                        cidx_sub = cidx_all_np[sel_idx_np]
                    else:
                        # Two-tier exact GNINA 3-CNN cascade for large-batch virtual screening:
                        # Tier 1: s1 (crossdock_default2018_KD_4) on all modes (~1/3 CNN cost)
                        # Tier 2: TritonDualDense13 (s2a+s2b) on Top-K preliminary consensus modes per ligand!
                        use_cascade = (cnn_cascade_topk > 0) and (total_modes > n_lig * cnn_cascade_topk)
                        if use_cascade:
                            s1_t, a1_t = cnn.score_model(bid, cells, packed, out_h, out_ctr, slots_g, ligs_g, "s1")
                            s1_all = s1_t.cpu().numpy()
                            a1_all = a1_t.cpu().numpy()
                            keep_global_idxs = []
                            keep_offs = [0]
                            for p_i in range(n_lig):
                                p0, p1 = pose_offs[p_i], pose_offs[p_i + 1]
                                nm = p1 - p0
                                if nm == 0:
                                    keep_offs.append(keep_offs[-1])
                                    continue
                                if nm <= cnn_cascade_topk:
                                    loc = np.arange(nm, dtype=np.int32)
                                else:
                                    prelim = _zscore_np(s1_all[p0:p1]) + _zscore_np(gs_s_all[p0:p1]) + 0.5 * _zscore_np(-v_all_np[p0:p1])
                                    loc = np.argpartition(prelim, -cnn_cascade_topk)[-cnn_cascade_topk:]
                                keep_global_idxs.append(p0 + loc)
                                keep_offs.append(keep_offs[-1] + len(loc))
                            k_idx_np = np.concatenate(keep_global_idxs).astype(np.int64)
                            k_idx_g = torch.from_numpy(k_idx_np).cuda()
                            k_slots_g = slots_g[k_idx_g]
                            k_ligs_g = ligs_g[k_idx_g]
                            if triton_dual_dense is not None:
                                s2a_t, a2a_t, s2b_t, a2b_t = triton_dual_dense.score_both(
                                    bid, cells, packed, out_h, out_ctr, k_slots_g, k_ligs_g
                                )
                            else:
                                s2a_t, a2a_t = cnn.score_model(bid, cells, packed, out_h, out_ctr, k_slots_g, k_ligs_g, "s2a")
                                s2b_t, a2b_t = cnn.score_model(bid, cells, packed, out_h, out_ctr, k_slots_g, k_ligs_g, "s2b")
                            gn_s_sub = ((s1_t[k_idx_g] + s2a_t + s2b_t) / 3.0).cpu().numpy()
                            gn_a_sub = ((a1_t[k_idx_g] + a2a_t + a2b_t) / 3.0).cpu().numpy()
                            gs_s_sub = gs_s_all[k_idx_np]
                            v_sub = v_all_np[k_idx_np]
                            cidx_sub = cidx_all_np[k_idx_np]
                        else:
                            gn_s_t, gn_a_t = _score_gnina_3models(
                                cnn, bid, cells, packed, out_h, out_ctr, slots_g, ligs_g,
                                triton_dual_dense=triton_dual_dense,
                            )
                            gn_s_sub = gn_s_t.cpu().numpy()
                            gn_a_sub = gn_a_t.cpu().numpy()
                            gs_s_sub = gs_s_all
                            v_sub = v_all_np
                            cidx_sub = cidx_all_np
                            keep_offs = pose_offs

                    # Select winning Top-1 pose per ligand via parameter-free consensus
                    win_p_idxs = []
                    win_cidxs = []
                    win_mdn_offs = []
                    win_meta = {}
                    for p_i, orig_i in enumerate(packed["orig_idx"]):
                        k0, k1 = keep_offs[p_i], keep_offs[p_i + 1]
                        n_orig_m = pose_offs[p_i + 1] - pose_offs[p_i]
                        if k1 == k0:
                            chunk_rows[orig_i] = {
                                "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                                "genscore": None, "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                            }
                            continue
                        gn_s = gn_s_sub[k0:k1]
                        gn_a = gn_a_sub[k0:k1]
                        gs_s = gs_s_sub[k0:k1]
                        v_cl = v_sub[k0:k1]
                        ens = _zscore_np(gn_s) + _zscore_np(gs_s) + 0.5 * _zscore_np(-v_cl)
                        best_k = int(np.argmax(ens))
                        win_p_idxs.append(p_i)
                        win_cidxs.append(int(cidx_sub[k0 + best_k]))
                        win_mdn_offs.append(mdn_atom_offs[p_i] * n_res_p * n_gauss)
                        win_meta[p_i] = (
                            orig_i,
                            float(gn_s[best_k]), float(gn_a[best_k]),
                            float(gs_s[best_k]), float(v_cl[best_k]),
                            float(np.max(gn_s * gn_a)), int(n_orig_m),
                        )
                    torch.cuda.synchronize()
                    tot_score_s += time.perf_counter() - t_sc0

                    # ------------------------------------------------------------
                    # STAGE 4: Fused Batched CUDA Torsion-Tree Top-1 Polish!
                    # ------------------------------------------------------------
                    n_win = len(win_p_idxs)
                    if n_win == 0:
                        continue

                    cand_c_flat = cand_c.view(n_lig * chains_tot, 7 + max_t)
                    win_cidx_g = torch.tensor(win_cidxs, dtype=torch.long, device="cuda")
                    win_confs_g = cand_c_flat[win_cidx_g].contiguous()

                    if refine_top1:
                        t_r0 = time.perf_counter()
                        ref_confs_g = torch.empty_like(win_confs_g)
                        ref_h_g = torch.empty((n_win, max_a, 3), dtype=torch.float32, device="cuda")
                        ref_v_g = torch.empty(n_win, dtype=torch.float32, device="cuda")
                        mdn_off_g = torch.tensor(win_mdn_offs, dtype=torch.int32, device="cuda")
                        plig_g = torch.tensor(win_p_idxs, dtype=torch.int32, device="cuda")

                        a_lib.launch_refine_genscore_vina_cuda(
                            bid, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                            packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(), packed["xs_g"].data_ptr(),
                            packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                            packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(),
                            packed["hidx_g"].data_ptr(), packed["pairs_g"].data_ptr(),
                            packed["lig_hrad_g"].data_ptr(),
                            rec_clash_xyz_g.data_ptr(), rec_clash_rad_g.data_ptr(), n_rec_clash,
                            ppos_c.data_ptr(), n_res_p, max_res_a,
                            all_pi.data_ptr(), all_sig.data_ptr(), all_mu.data_ptr(),
                            mdn_off_g.data_ptr(), n_gauss, plig_g.data_ptr(),
                            win_confs_g.data_ptr(), n_win,
                            float(refine_lambda_vina), int(refine_steps), 0.06,
                            2.0, 0.6, 0.8, 0.80, 50.0,
                            ref_confs_g.data_ptr(), ref_h_g.data_ptr(), ref_v_g.data_ptr(),
                        )

                        # Re-score all refined Top-1 poses in ONE batched CNN call!
                        win_nh_g = packed["lig_nh_g"][plig_g.long()].clamp(min=1)
                        atom_ar = torch.arange(max_a, device="cuda").unsqueeze(0)
                        h_mask = (atom_ar < win_nh_g.unsqueeze(1)).unsqueeze(-1).to(ref_h_g.dtype)
                        ref_ctrs_g = (ref_h_g * h_mask).sum(dim=1) / win_nh_g.unsqueeze(-1).to(ref_h_g.dtype)
                        r_slots_g = torch.arange(n_win, dtype=torch.int32, device="cuda")
                        r_gn_s_t, r_gn_a_t = _score_gnina_3models(cnn, bid, cells, packed, ref_h_g, ref_ctrs_g, r_slots_g, plig_g, triton_dual_dense=triton_dual_dense)
                        r_gn_s_np = r_gn_s_t.cpu().numpy()
                        r_gn_a_np = r_gn_a_t.cpu().numpy()
                        r_v_np = ref_v_g.cpu().numpy()
                        ref_confs_np = ref_confs_g.cpu().numpy()
                        r_gs_all = gs.score_poses_batch_triton(
                            ref_h_g, r_slots_g, plig_g, lig_safe_na_g, lig_aoff_g,
                            all_pi, all_sig, all_mu, dist_thresh=5.0,
                        ).cpu().numpy()

                        for wi, p_i in enumerate(win_p_idxs):
                            orig_i, _, _, _, _, max_vs, n_m = win_meta[p_i]
                            r_gs = float(r_gs_all[wi])
                            w_s, w_a = float(r_gn_s_np[wi]), float(r_gn_a_np[wi])
                            chunk_rows[orig_i] = {
                                "cnn_vs": w_s * w_a,
                                "cnn_score": w_s,
                                "cnn_affinity": w_a,
                                "genscore": r_gs,
                                "vina_affinity": float(r_v_np[wi]),
                                "max_cnn_vs": max_vs,
                                "n_modes": n_m,
                            }
                            chunk_best_confs[orig_i] = ref_confs_np[wi]
                        torch.cuda.synchronize()
                        tot_ref_s += time.perf_counter() - t_r0
                    else:
                        win_confs_np = win_confs_g.cpu().numpy()
                        for wi, p_i in enumerate(win_p_idxs):
                            orig_i, w_s, w_a, w_gs, w_v, max_vs, n_m = win_meta[p_i]
                            chunk_rows[orig_i] = {
                                "cnn_vs": w_s * w_a,
                                "cnn_score": w_s,
                                "cnn_affinity": w_a,
                                "genscore": w_gs,
                                "vina_affinity": w_v,
                                "max_cnn_vs": max_vs,
                                "n_modes": n_m,
                            }
                            chunk_best_confs[orig_i] = win_confs_np[wi]

            finally:
                _gs_bg_pool.shutdown(wait=False)

            for i, lid in enumerate(c_ids):
                row = chunk_rows[i] or {
                    "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                    "genscore": None, "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                }
                all_results[lid] = row
                if csv_writer is not None:
                    csv_writer.writerow([
                        lid,
                        "" if row["cnn_vs"] is None else f"{row['cnn_vs']:.6f}",
                        "" if row["cnn_score"] is None else f"{row['cnn_score']:.6f}",
                        "" if row["cnn_affinity"] is None else f"{row['cnn_affinity']:.6f}",
                        "" if row["genscore"] is None else f"{row['genscore']:.6f}",
                        "" if row["vina_affinity"] is None else f"{row['vina_affinity']:.6f}",
                        row["n_modes"],
                    ])
                if save_poses_dir and i in chunk_best_confs and row["cnn_vs"] is not None:
                    _write_reconstructed_pose_pdbqt(
                        c_paths[i], os.path.join(save_poses_dir, f"{lid}_top1.pdbqt"),
                        chunk_best_confs[i], row,
                    )
            if csv_file is not None:
                csv_file.flush()
    finally:
        if csv_file is not None:
            csv_file.close()

    tot_s = time.perf_counter() - t_dock_all0
    if not quiet:
        print(
            f"[accurate] Done {n_total} ligands in {tot_s:.2f}s (init={t_init:.2f}s, "
            f"mc={tot_mc_s:.2f}s, score={tot_score_s:.2f}s, refine={tot_ref_s:.2f}s; "
            f"{n_total / max(tot_s, 1e-6):.2f} mol/s)"
        )
    return {
        "results": all_results,
        "n_total": n_total,
        "n_scored": sum(1 for r in all_results.values() if r["cnn_vs"] is not None),
        "init_s": t_init,
        "total_s": tot_s,
        "mc_s": tot_mc_s,
        "score_s": tot_score_s,
        "refine_s": tot_ref_s,
        "mol_per_s": n_total / max(tot_s, 1e-6),
    }
