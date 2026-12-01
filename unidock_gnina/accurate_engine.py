"""High-accuracy docking & consensus scoring engine (`accurate` mode, v0.4).

Combines four cleanly decoupled, scorer-agnostic / synergistic stages:
  1. AccurateVinaCUDA MC search (`LBFGS_M=8`, DOF-adaptive `search_depth = 48 + 4*n_rot`,
     balanced rigid + multi-torsion crankshaft + coupled moves, flexible chain budgets 512/768/1024).
  2. Physics-clean pooled PosePool clustering (cross-seed dedup, adaptive `min_rmsd = 1.25/1.50/1.75 A`,
     `max_modes = 80`, `dVina <= 6.0 kcal/mol`, `Vina <= 0` clash filter).
  3. Orthogonal consensus scoring:
       - Exact GNINA v1.3.3 3D-CNN 3-model ensemble (Pool24, zero cascade)
       - Zero-dependency factorized GenScore `GT_ft_0.5` 3-model GraphTransformer ensemble
         (strictly blind docking-box pocket `box_pad=2.0 A`, PDBQT-only ligand graph)
       - Exact AutoDock Vina physics energy
     Ranked within-ligand by parameter-free `z(GNINA) + z(GenScore) + 0.5 * z(-Vina)`.
  4. Scorer-agnostic GPU differentiable torsion-tree Top-1 polish minimizing
     `-E_GenScore_smooth + 2.0 * E_Vina + PB_steric_wall(0.80)` in exact internal coordinates
     (preserves covalent bond lengths, angles, rings, and chirality by construction).
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import os
import subprocess
import time
from typing import Sequence

import numpy as np
import torch

from .fast_vina_engine import (
    BUCKET_SPECS,
    CompiledPool24CNNScorer,
    _CNN_SCORER_CACHE,
    _CSRC_DIR,
    _file_sha16,
    _write_reconstructed_pose_pdbqt,
    build_receptor_spatial_cells,
    find_nvcc,
    get_fast_tree_omp_lib,
    get_fast_vina_cuda_lib,
    parse_and_bucket_ligands_omp,
    parse_receptor_for_vina_and_cnn,
)
from .genscore_scorer import FactorizedGenScoreScorer
from .models import get_cache_dir
from .torsion_refiner import (
    extract_ligand_tree,
    genscore_smooth_energy_batch,
    refine_poses_torsion_tree,
)

_ACC_CUDA_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_GENSCORE_SCORER_CACHE: dict[tuple, FactorizedGenScoreScorer] = {}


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
        cmd = [
            nvcc, "-O3", "--use_fast_math", f"-arch={arch}",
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
        ctypes.c_int, ctypes.c_uint64,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_cluster_and_expand_accurate.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def _zscore_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)


def _greedy_cluster_pool(
    h: np.ndarray,
    v: np.ndarray,
    min_rmsd: float,
    max_modes: int,
    energy_range: float,
    no_clash: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled cross-seed greedy Vina-sorted RMSD clustering with physics clash filter."""
    order = np.argsort(v)
    v_s = v[order]
    min_v = float(v_s[0])
    mask = v_s <= (min_v + energy_range)
    if no_clash and min_v <= 0.0:
        mask &= (v_s <= 0.0)
    order = order[mask]
    if len(order) == 0:
        return np.asarray([int(np.argmin(v))], dtype=np.int32), np.asarray([1], dtype=np.int32)

    nh = h.shape[1]
    h_s = h[order].reshape(len(order), -1)
    thresh = min_rmsd * min_rmsd * nh

    kept_idx = [int(order[0])]
    kept_vecs = np.empty((max_modes, h_s.shape[1]), dtype=np.float32)
    kept_vecs[0] = h_s[0]
    csizes = [1]
    nk = 1
    for i in range(1, len(order)):
        vec = h_s[i]
        d2 = np.sum((kept_vecs[:nk] - vec) ** 2, axis=1)
        m = int(np.argmin(d2))
        if d2[m] < thresh:
            csizes[m] += 1
        elif nk < max_modes:
            kept_vecs[nk] = vec
            kept_idx.append(int(order[i]))
            csizes.append(1)
            nk += 1
    return np.asarray(kept_idx, dtype=np.int32), np.asarray(csizes, dtype=np.int32)


def _score_gnina_exact_all(
    cnn: CompiledPool24CNNScorer,
    bid: int,
    cells: dict,
    packed: dict,
    lig_idx_in_packed: int,
    h_np: np.ndarray,
    max_a: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Score all P poses [P, nh, 3] with exact 3-model GNINA Pool24 CNN (zero cascade)."""
    P, nh, _ = h_np.shape
    heavy_g = torch.zeros((P, max_a, 3), dtype=torch.float32, device="cuda")
    heavy_g[:, :nh, :] = torch.from_numpy(np.ascontiguousarray(h_np, dtype=np.float32)).cuda()
    ctrs_g = heavy_g[:, :nh, :].mean(dim=1).contiguous()
    slots_g = torch.arange(P, dtype=torch.int32, device="cuda")
    ligs_g = torch.full((P,), lig_idx_in_packed, dtype=torch.int32, device="cuda")
    s1, a1 = cnn.score_model(bid, cells, packed, heavy_g, ctrs_g, slots_g, ligs_g, "s1")
    s2a, a2a = cnn.score_model(bid, cells, packed, heavy_g, ctrs_g, slots_g, ligs_g, "s2a")
    s2b, a2b = cnn.score_model(bid, cells, packed, heavy_g, ctrs_g, slots_g, ligs_g, "s2b")
    s_ens = ((s1 + s2a + s2b) / 3.0).cpu().numpy()
    a_ens = ((a1 + a2a + a2b) / 3.0).cpu().numpy()
    return s_ens, a_ens


def dock_and_score_accurate(
    receptor_path: str,
    ligand_paths: Sequence[str],
    center: Sequence[float],
    size: Sequence[float],
    out_path: str | None = None,
    save_poses_dir: str | None = None,
    models_dir: str | None = None,
    genscore_models_dir: str | None = None,
    chunk_size: int = 256,
    seed: int = 42,
    parse_threads: int = 0,
    n_seeds: int = 2,
    chains_by_bucket: tuple[int, int, int] = (512, 768, 1024),
    base_search_depth: int = 48,
    depth_per_rot: int = 4,
    num_modes: int = 80,
    min_rmsd_by_bucket: tuple[float, float, float] = (1.25, 1.50, 1.75),
    energy_range: float = 6.0,
    spacing: float = 0.375,
    box_pad: float = 2.0,
    refine_top1: bool = True,
    refine_lambda_vina: float = 2.0,
    refine_steps: int = 50,
    genscore_n_models: int = 3,
    use_compile: bool = False,
    quiet: bool = False,
) -> dict:
    """Run high-accuracy 4-stage GPU docking + GNINA/GenScore/Vina consensus + torsion-tree polish."""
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
    a_lib = get_accurate_vina_cuda_lib()
    p_lib = get_fast_tree_omp_lib()

    v_xyz, v_xs, c_xyz, c_ch, c_rad = parse_receptor_for_vina_and_cnn(rec_abs, center, size)
    cells = build_receptor_spatial_cells(c_xyz, c_ch, c_rad, cell_size=2.5)
    rec_xyz_g = torch.from_numpy(np.ascontiguousarray(c_xyz, dtype=np.float32)).cuda()
    rec_rad_g = torch.from_numpy(np.ascontiguousarray(c_rad, dtype=np.float32)).cuda()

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

    dev_idx = int(torch.cuda.current_device())
    mkey = os.path.abspath(models_dir) if models_dir else ""
    skey = ("accurate_cnn", mkey, use_compile, dev_idx)
    cnn = _CNN_SCORER_CACHE.get(skey)
    if cnn is None:
        cnn = CompiledPool24CNNScorer(c_lib, models_dir=models_dir, bs_s1=256, bs_s2a=128, bs_s2b=128, use_compile=use_compile)
        _CNN_SCORER_CACHE[skey] = cnn

    gs_key = (os.path.abspath(genscore_models_dir) if genscore_models_dir else "", genscore_n_models, dev_idx)
    gs = _GENSCORE_SCORER_CACHE.get(gs_key)
    if gs is None:
        gs = FactorizedGenScoreScorer(models_dir=genscore_models_dir, n_models=genscore_n_models, device="cuda")
        _GENSCORE_SCORER_CACHE[gs_key] = gs

    pocket_cache = gs.precompute_receptor(rec_abs, center, size, box_pad=box_pad)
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
    n_threads = parse_threads if parse_threads > 0 else min(16, os.cpu_count() or 4)
    all_results: dict[str, dict] = {}
    t_dock_all0 = time.perf_counter()
    tot_mc_s = tot_score_s = tot_ref_s = 0.0

    try:
        for ch_start in range(0, n_total, chunk_size):
            ch_end = min(ch_start + chunk_size, n_total)
            c_paths = lig_abs[ch_start:ch_end]
            c_ids = lig_ids[ch_start:ch_end]
            n_ch = len(c_paths)

            buckets = parse_and_bucket_ligands_omp(p_lib, c_paths, n_threads=n_threads)
            chunk_rows: list[dict | None] = [None] * n_ch
            chunk_best_confs: dict[int, np.ndarray] = {}

            for bid, packed in buckets.items():
                max_a, max_t, _, _ = BUCKET_SPECS[bid]
                n_lig = packed["n_lig"]
                cps = chains_by_bucket[bid]
                chains_tot = n_seeds * cps

                # Stage 1: AccurateVinaCUDA MC search
                t_mc0 = time.perf_counter()
                cand_e = torch.empty((n_lig, chains_tot), dtype=torch.float32, device="cuda")
                cand_c = torch.empty((n_lig, chains_tot, 7 + max_t), dtype=torch.float32, device="cuda")
                a_lib.launch_accurate_vina_mc(
                    bid, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                    packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(), packed["xs_g"].data_ptr(),
                    packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                    packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["pairs_g"].data_ptr(),
                    n_lig, chains_tot, base_search_depth, depth_per_rot, 0, 0, 10, 10.0, 25.0,
                    1, 1.2, 1.2, 0, int(seed),
                    float(center[0]), float(center[1]), float(center[2]),
                    float(size[0]), float(size[1]), float(size[2]),
                    cand_e.data_ptr(), cand_c.data_ptr(),
                )
                # Expand all raw chains per seed group on GPU (fast vectorized FK)
                n_grp = n_lig * n_seeds
                grp_cnt = torch.zeros(n_grp, dtype=torch.int32, device="cuda")
                out_v = torch.empty(n_grp * cps, dtype=torch.float32, device="cuda")
                out_ctr = torch.empty((n_grp * cps, 3), dtype=torch.float32, device="cuda")
                out_h = torch.empty((n_grp * cps, max_a, 3), dtype=torch.float32, device="cuda")
                out_cidx = torch.empty(n_grp * cps, dtype=torch.int32, device="cuda")
                out_csz = torch.zeros(n_grp * cps, dtype=torch.int32, device="cuda")
                a_lib.launch_cluster_and_expand_accurate(
                    bid, packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(),
                    packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                    packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["hidx_g"].data_ptr(),
                    cand_e.data_ptr(), cand_c.data_ptr(),
                    n_lig, n_seeds, cps, cps, 0.0, 1e6,
                    grp_cnt.data_ptr(), out_v.data_ptr(), out_ctr.data_ptr(), out_h.data_ptr(),
                    out_cidx.data_ptr(), out_csz.data_ptr(),
                )
                torch.cuda.synchronize()
                tot_mc_s += time.perf_counter() - t_mc0

                cnts_np = grp_cnt.cpu().numpy().reshape(n_lig, n_seeds)
                v_np = out_v.cpu().numpy().reshape(n_lig, n_seeds, cps)
                h_np_all = out_h.cpu().numpy().reshape(n_lig, n_seeds, cps, max_a, 3)
                cidx_np = out_cidx.cpu().numpy().reshape(n_lig, n_seeds, cps)
                confs_np = cand_c.cpu().numpy().reshape(n_lig * chains_tot, 7 + max_t)
                lig_nh_np = packed["lig_nh_g"].cpu().numpy()
                lig_hrad_g = packed["lig_hrad_g"].view(n_lig, max_a)

                for p_i, orig_i in enumerate(packed["orig_idx"]):
                    nh = int(lig_nh_np[p_i])
                    raw_h_parts, raw_v_parts, raw_ci_parts = [], [], []
                    for s in range(n_seeds):
                        cnt = int(cnts_np[p_i, s])
                        if cnt > 0:
                            raw_h_parts.append(h_np_all[p_i, s, :cnt, :nh, :])
                            raw_v_parts.append(v_np[p_i, s, :cnt])
                            raw_ci_parts.append(cidx_np[p_i, s, :cnt])
                    if not raw_h_parts:
                        chunk_rows[orig_i] = {
                            "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                            "genscore": None, "vina_affinity": None, "n_modes": 0,
                        }
                        continue

                    raw_h = np.concatenate(raw_h_parts, axis=0)
                    raw_v = np.concatenate(raw_v_parts, axis=0)
                    raw_ci = np.concatenate(raw_ci_parts, axis=0)

                    # Stage 2: Physics-clean pooled PosePool clustering
                    t_sc0 = time.perf_counter()
                    kept, _ = _greedy_cluster_pool(
                        raw_h, raw_v, min_rmsd_by_bucket[bid], num_modes, energy_range, no_clash=True,
                    )
                    h_cl = raw_h[kept]
                    v_cl = raw_v[kept]
                    c_cl = confs_np[raw_ci[kept]]
                    P = len(kept)

                    # Stage 3: Orthogonal GNINA 3-CNN + Blind Factorized GenScore + Vina consensus
                    gn_s, gn_a = _score_gnina_exact_all(cnn, bid, cells, packed, p_i, h_cl, max_a)
                    pi, sig, mu = gs.compute_ligand_mdn(pdbqt_path=c_paths[orig_i])
                    gs_s = gs.score_poses(torch.from_numpy(h_cl), pi, sig, mu).cpu().numpy()

                    ens = _zscore_np(gn_s) + _zscore_np(gs_s) + 0.5 * _zscore_np(-v_cl)
                    best_i = int(np.argmax(ens))
                    win_conf = c_cl[best_i].copy()
                    win_gn_s, win_gn_a = float(gn_s[best_i]), float(gn_a[best_i])
                    win_gs = float(gs_s[best_i])
                    win_vina = float(v_cl[best_i])
                    tot_score_s += time.perf_counter() - t_sc0

                    # Stage 4: GPU differentiable torsion-tree Top-1 polish with smooth PB steric wall
                    if refine_top1:
                        t_r0 = time.perf_counter()
                        tree = extract_ligand_tree(packed, p_i)
                        lig_rad_i = lig_hrad_g[p_i, :nh].contiguous()
                        init_c_g = torch.from_numpy(win_conf[None, :]).cuda()
                        ref_c_g, ref_h_g, ref_v_g = refine_poses_torsion_tree(
                            init_c_g, tree, g32, (ix, iy, iz), float(spacing),
                            ext_energy_fn=lambda hxyz: genscore_smooth_energy_batch(
                                hxyz, pi, sig, mu, pocket_cache["pos_clean"],
                            ),
                            lambda_vina=refine_lambda_vina, n_steps=refine_steps, lr=0.06,
                            rec_xyz=rec_xyz_g, rec_rad=rec_rad_g, lig_rad=lig_rad_i,
                            clash_ratio=0.80, clash_weight=50.0,
                        )
                        ref_h_np = ref_h_g.cpu().numpy()
                        r_gn_s, r_gn_a = _score_gnina_exact_all(cnn, bid, cells, packed, p_i, ref_h_np, max_a)
                        r_gs = float(gs.score_poses(ref_h_g, pi, sig, mu).item())
                        win_conf = ref_c_g[0].cpu().numpy()
                        win_gn_s, win_gn_a = float(r_gn_s[0]), float(r_gn_a[0])
                        win_gs = r_gs
                        win_vina = float(ref_v_g[0].item())
                        tot_ref_s += time.perf_counter() - t_r0

                    chunk_rows[orig_i] = {
                        "cnn_vs": win_gn_s * win_gn_a,
                        "cnn_score": win_gn_s,
                        "cnn_affinity": win_gn_a,
                        "genscore": win_gs,
                        "vina_affinity": win_vina,
                        "max_cnn_vs": float(np.max(gn_s * gn_a)),
                        "n_modes": P,
                    }
                    chunk_best_confs[orig_i] = win_conf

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
