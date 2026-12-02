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
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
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
    return lib


def _zscore_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)


def _score_gnina_3models(
    cnn: HyperCNNScorer,
    bid: int,
    cells: dict,
    packed: dict,
    heavy_xyz_g: torch.Tensor,
    centers_g: torch.Tensor,
    slots_g: torch.Tensor,
    ligs_g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score poses with exact 3-model GNINA v1.3.3 ensemble.
    Uses unpadded exact Pool24 eager pass when N <= 80 (avoids 3x-256x padding waste on 1-lig & Stage-4),
    and full compiled HyperCNNScorer (TC-Crop S=16 + CUDA graphs) for larger batches."""
    n = int(slots_g.shape[0])
    if n == 0:
        z = torch.zeros(0, dtype=torch.float32, device="cuda")
        return z, z
    if n <= 80 and cnn._rec_static is None:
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
    chunk_size: int = 256,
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
    pol_start: int = 0,
    fast_exp: int = 0,
    mid_frac1: float = 0.0,
    prune_margin1: float = 0.0,
    mid_frac2: float = 0.0,
    prune_margin2: float = 0.0,
    genscore_n_models: int = 3,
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
                base_d, dpr = depth_by_bucket[bid]

                # ------------------------------------------------------------
                # STAGE 1 + 2: AccurateVinaCUDA MC + GPU Pooled Clustering
                # ------------------------------------------------------------
                t_mc0 = time.perf_counter()
                cand_e = torch.empty((n_lig, chains_tot), dtype=torch.float32, device="cuda")
                cand_c = torch.empty((n_lig, chains_tot, 7 + max_t), dtype=torch.float32, device="cuda")
                lig_next_chain = torch.empty(n_lig, dtype=torch.int32, device="cuda")
                lig_best_ord = torch.empty(n_lig * 9, dtype=torch.int32, device="cuda")
                a_lib.launch_accurate_vina_mc(
                    bid, g32.data_ptr(), ni, nj, nk, ix, iy, iz, float(spacing), 1e6,
                    packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(), packed["xs_g"].data_ptr(),
                    packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                    packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["pairs_g"].data_ptr(),
                    n_lig, chains_tot, base_d, dpr, 0, 0, 10, 10.0, 25.0,
                    1, 1.2, 1.2,
                    int(pol_start), int(fast_exp),
                    float(mid_frac1), float(prune_margin1), float(mid_frac2), float(prune_margin2),
                    lig_next_chain.data_ptr(), lig_best_ord.data_ptr(),
                    0, int(seed),
                    cx, cy, cz, float(size[0]), float(size[1]), float(size[2]),
                    cand_e.data_ptr(), cand_c.data_ptr(),
                )

                # GPU pooled cross-seed clustering (n_seed_groups=1, cands_per_group=chains_tot, no_clash=1!)
                grp_cnt = torch.zeros(n_lig, dtype=torch.int32, device="cuda")
                out_v = torch.empty(n_lig * num_modes, dtype=torch.float32, device="cuda")
                out_ctr = torch.empty((n_lig * num_modes, 3), dtype=torch.float32, device="cuda")
                out_h = torch.empty((n_lig * num_modes, max_a, 3), dtype=torch.float32, device="cuda")
                out_cidx = torch.empty(n_lig * num_modes, dtype=torch.int32, device="cuda")
                a_lib.launch_cluster_and_expand_accurate(
                    bid, packed["descs_g"].data_ptr(), packed["lxyz_g"].data_ptr(),
                    packed["par_g"].data_ptr(), packed["ab_g"].data_ptr(), packed["ae_g"].data_ptr(),
                    packed["ro_g"].data_ptr(), packed["ra_g"].data_ptr(), packed["hidx_g"].data_ptr(),
                    cand_e.data_ptr(), cand_c.data_ptr(),
                    n_lig, 1, chains_tot, num_modes, float(min_rmsd_by_bucket[bid]), float(energy_range), 1,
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
                        base_s = p_i * num_modes
                        slots_list.append(np.arange(base_s, base_s + cnt, dtype=np.int32))
                        ligs_list.append(np.full(cnt, p_i, dtype=np.int32))
                    pose_offs.append(pose_offs[-1] + cnt)
                slots_g = torch.from_numpy(np.concatenate(slots_list)).cuda()
                ligs_g = torch.from_numpy(np.concatenate(ligs_list)).cuda()

                # Batched exact 3-model GNINA CNN scoring across ALL ligands in chunk!
                gn_s_t, gn_a_t = _score_gnina_3models(cnn, bid, cells, packed, out_h, out_ctr, slots_g, ligs_g)
                gn_s_all = gn_s_t.cpu().numpy()
                gn_a_all = gn_a_t.cpu().numpy()
                v_all_np = out_v[slots_g.long()].cpu().numpy()
                cidx_all_np = out_cidx[slots_g.long()].cpu().numpy()

                # Parallel CPU ligand graph build + single batched GPU GenScore MDN!
                b_paths = [c_paths[orig_i] for orig_i in packed["orig_idx"]]
                all_pi, all_sig, all_mu, nl_counts = gs.compute_ligands_mdn_batch(b_paths, n_threads=n_threads)
                n_gauss = int(all_pi.shape[-1])
                lig_nh_np = packed["lig_nh_g"].cpu().numpy()

                # Score each ligand's clustered modes on GPU with precomputed MDN slices
                gs_s_all = np.empty(total_modes, dtype=np.float32)
                atom_off = 0
                mdn_atom_offs = []
                for p_i in range(n_lig):
                    nl = nl_counts[p_i]
                    mdn_atom_offs.append(atom_off)
                    p0, p1 = pose_offs[p_i], pose_offs[p_i + 1]
                    if p1 > p0:
                        nh = int(lig_nh_np[p_i])
                        # Slice poses [cnt, nh, 3] directly on GPU!
                        base_s = p_i * num_modes
                        poses_p = out_h[base_s : base_s + (p1 - p0), :nh, :]
                        pi_i = all_pi[atom_off : atom_off + nl]
                        sig_i = all_sig[atom_off : atom_off + nl]
                        mu_i = all_mu[atom_off : atom_off + nl]
                        gs_s_all[p0:p1] = gs.score_poses(poses_p, pi_i, sig_i, mu_i).cpu().numpy()
                    atom_off += nl

                # Select winning Top-1 pose per ligand via parameter-free consensus
                win_p_idxs = []
                win_cidxs = []
                win_mdn_offs = []
                win_meta = {}
                for p_i, orig_i in enumerate(packed["orig_idx"]):
                    p0, p1 = pose_offs[p_i], pose_offs[p_i + 1]
                    if p1 == p0:
                        chunk_rows[orig_i] = {
                            "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                            "genscore": None, "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                        }
                        continue
                    gn_s = gn_s_all[p0:p1]
                    gn_a = gn_a_all[p0:p1]
                    gs_s = gs_s_all[p0:p1]
                    v_cl = v_all_np[p0:p1]
                    ens = _zscore_np(gn_s) + _zscore_np(gs_s) + 0.5 * _zscore_np(-v_cl)
                    best_k = int(np.argmax(ens))
                    win_p_idxs.append(p_i)
                    win_cidxs.append(int(cidx_all_np[p0 + best_k]))
                    win_mdn_offs.append(mdn_atom_offs[p_i] * n_res_p * n_gauss)
                    win_meta[p_i] = (
                        orig_i,
                        float(gn_s[best_k]), float(gn_a[best_k]),
                        float(gs_s[best_k]), float(v_cl[best_k]),
                        float(np.max(gn_s * gn_a)), int(p1 - p0),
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
                    ref_ctrs_g = torch.empty((n_win, 3), dtype=torch.float32, device="cuda")
                    for wi, p_i in enumerate(win_p_idxs):
                        nh = int(lig_nh_np[p_i])
                        ref_ctrs_g[wi] = ref_h_g[wi, :nh, :].mean(dim=0)
                    r_slots_g = torch.arange(n_win, dtype=torch.int32, device="cuda")
                    r_gn_s_t, r_gn_a_t = _score_gnina_3models(cnn, bid, cells, packed, ref_h_g, ref_ctrs_g, r_slots_g, plig_g)
                    r_gn_s_np = r_gn_s_t.cpu().numpy()
                    r_gn_a_np = r_gn_a_t.cpu().numpy()
                    r_v_np = ref_v_g.cpu().numpy()
                    ref_confs_np = ref_confs_g.cpu().numpy()

                    for wi, p_i in enumerate(win_p_idxs):
                        orig_i, _, _, _, _, max_vs, n_m = win_meta[p_i]
                        nh = int(lig_nh_np[p_i])
                        ao = mdn_atom_offs[p_i]
                        nl = nl_counts[p_i]
                        r_gs = float(
                            gs.score_poses(
                                ref_h_g[wi : wi + 1, :nh, :],
                                all_pi[ao : ao + nl], all_sig[ao : ao + nl], all_mu[ao : ao + nl],
                            ).item()
                        )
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
