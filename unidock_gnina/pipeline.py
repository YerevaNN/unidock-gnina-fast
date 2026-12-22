"""Chunked Uni-Dock GPU docking + FastGninaCNNScorer pipeline (1x, 2x, and fast modes)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from typing import Sequence

import numpy as np
import torch

from .cnn_scorer import FastGninaCNNScorer
from .accurate_engine import dock_and_score_accurate
from .fast_vina_engine import dock_and_score_fastvina
from .models import DEFAULT_MODELS, get_cache_dir
from .pdbqt_io import (
    build_pdbqt_templates,
    extract_pdbqt_model,
    parse_pdbqt_batch_fast,
    parse_receptor_pdbqt,
)

MODE_PRESETS: dict[str, dict] = {
    # Recommended flagship (v0.3.2): HyperVinaCUDA (uniform init + smart immediate exact polish + 8-octant spatial pruning on Bucket 0,
    # exact FastVinaCUDA on Bucket 1/2) + radius-aware Static-Receptor TC-Crop S=16 + Bit-Exact Dense13 (matches/beats turbo on redocking & VS)
    # High-accuracy v0.4 mode: AccurateVinaCUDA (LBFGS_M=8, DOF-adaptive 48+4*nt depth, flexible MC moves,
    # 512/768/1024 chains/seed) + physics-clean PosePool + GNINA 3-CNN + blind factorized GenScore GT_ft_0.5
    # + GPU differentiable torsion-tree Top-1 polish with smooth PB-valid steric-clash wall
    "accurate": {
        "backend": "accurate_cuda",
        "n_seeds": 2,
        "chains_by_bucket": (512, 768, 1024),
        "depth_by_bucket": ((48, 4), (48, 4), (48, 4)),
        "num_modes": 80,
        "min_rmsd_by_bucket": (1.25, 1.50, 1.75),
        "energy_range": 6.0,
        "box_pad": 2.0,
        "refine_top1": True,
        "refine_lambda_vina": 2.0,
        "refine_steps": 50,
        "genscore_n_models": 3,
        "n_confs": "auto",
    },
    "hyper": {
        "backend": "fastvina_cuda",
        "use_hyper": True,
        "n_seeds": 2,
        "chains_per_seed": 384,
        "search_depth": 40,
        "num_modes": 40,
        "min_rmsd": 1.5,
        "energy_range": 100.0,
        "cascade_k1": 8,
        "cascade_k2": 2,
        "mid_step": 12,
        "prune_margin": -3.5,
        "mid_step2": 8,
        "prune_margin2": 0.0,
        "score_agg": "top1",
    },
    # Ultra-fast single-seed virtual screening (matches turbo-1x accuracy at ~2x speed)
    "hyper-1x": {
        "backend": "fastvina_cuda",
        "use_hyper": True,
        "n_seeds": 1,
        "chains_per_seed": 384,
        "search_depth": 40,
        "num_modes": 40,
        "min_rmsd": 1.5,
        "energy_range": 100.0,
        "cascade_k1": 6,
        "cascade_k2": 2,
        "mid_step": 12,
        "prune_margin": -3.5,
        "mid_step2": 8,
        "prune_margin2": 0.0,
        "score_agg": "mean2",
    },
    # v0.2.0 native FastVinaCUDA + compiled 24^3 CL3D GNINA CNN (~149 mol/s on H100, 1.87h / 1M)
    "turbo": {
        "backend": "fastvina_cuda",
        "n_seeds": 2,
        "chains_per_seed": 384,
        "search_depth": 40,
        "num_modes": 40,
        "min_rmsd": 1.5,
        "energy_range": 100.0,
        "cascade_k1": 8,
        "cascade_k2": 2,
    },
    # Single-seed native FastVinaCUDA (~290 mol/s on H100, ~1h / 1M dockings)
    "turbo-1x": {
        "backend": "fastvina_cuda",
        "n_seeds": 1,
        "chains_per_seed": 384,
        "search_depth": 40,
        "num_modes": 40,
        "min_rmsd": 1.5,
        "energy_range": 100.0,
        "cascade_k1": 8,
        "cascade_k2": 2,
    },
    # Legacy Uni-Dock 2x: matches official GNINA v1.3.3 seed-variance accuracy (~10.3 mol/s on H100)
    "2x": {
        "backend": "unidock",
        "search_mode": "balance",
        "n_seeds": 2,
        "seed_agg": "mean",
        "num_modes": 50,
        "min_rmsd": 1.5,
        "energy_range": 100.0,
        "cascade_topk": 8,
        "precision": "fp16",
        "channels_last": False,
        "batch_size": 128,
    },
    # Legacy Uni-Dock 1x: 1-seed (~20.5-22.1 mol/s on H100, ~12.6-13.6 h / 1M dockings)
    "1x": {
        "backend": "unidock",
        "search_mode": "balance",
        "n_seeds": 1,
        "seed_agg": "mean",
        "num_modes": 50,
        "min_rmsd": 1.5,
        "energy_range": 100.0,
        "cascade_topk": 8,
        "precision": "fp16",
        "channels_last": False,
        "batch_size": 128,
    },
    # Legacy Uni-Dock coarse Stage-1 screening (~42.5 mol/s on H100, ~6.5 h / 1M dockings)
    "fast": {
        "backend": "unidock",
        "search_mode": "fast",
        "n_seeds": 1,
        "seed_agg": "mean",
        "num_modes": 50,
        "min_rmsd": 1.5,
        "energy_range": 100.0,
        "cascade_topk": 8,
        "precision": "fp16",
        "channels_last": False,
        "batch_size": 128,
    },
}


def find_unidock_bin(explicit_bin: str | None = None) -> str:
    """Locate the `unidock` binary."""
    cand = explicit_bin or os.environ.get("UNIDOCK_BIN") or shutil.which("unidock")
    if not cand or not os.path.isfile(cand):
        raise FileNotFoundError(
            "Uni-Dock binary not found. Install Uni-Dock (e.g. `conda install -c conda-forge unidock`) "
            "or pass `--unidock-bin /path/to/unidock` (or set UNIDOCK_BIN)."
        )
    return cand


def _map_cache_key(
    receptor_path: str,
    center: Sequence[float],
    size: Sequence[float],
    scoring: str,
    spacing: float,
) -> str:
    st = os.stat(receptor_path)
    payload = (
        f"{os.path.abspath(receptor_path)}|{st.st_size}|{int(st.st_mtime)}|"
        f"{center[0]:.4f},{center[1]:.4f},{center[2]:.4f}|"
        f"{size[0]:.4f},{size[1]:.4f},{size[2]:.4f}|{scoring}|{spacing:.4f}"
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def ensure_unidock_maps(
    unidock_bin: str,
    receptor_path: str,
    sample_ligand_path: str,
    center: Sequence[float],
    size: Sequence[float],
    scoring: str = "vina",
    spacing: float = 0.375,
    maps_cache_dir: str | None = None,
) -> str:
    """Precompute and cache Uni-Dock receptor affinity maps once per `(receptor, box)`."""
    base_dir = maps_cache_dir or os.path.join(get_cache_dir(), "unidock_maps", scoring)
    os.makedirs(base_dir, exist_ok=True)
    key = _map_cache_key(receptor_path, center, size, scoring, spacing)
    prefix = os.path.join(base_dir, f"rec_{key}")
    marker = prefix + ".all_ready"
    if os.path.isfile(marker):
        return prefix

    tmp_d = tempfile.mkdtemp(
        prefix="ud_mapwarm_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None
    )
    try:
        idx_file = os.path.join(tmp_d, "probe.txt")
        with open(idx_file, "w") as f:
            f.write(os.path.abspath(sample_ligand_path) + "\n")
        cmd = [
            unidock_bin,
            "--receptor", os.path.abspath(receptor_path),
            "--ligand_index", idx_file,
            "--dir", tmp_d,
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", str(size[0]),
            "--size_y", str(size[1]),
            "--size_z", str(size[2]),
            "--scoring", scoring,
            "--spacing", str(spacing),
            "--cpu", "8",
            "--exhaustiveness", "1",
            "--max_step", "1",
            "--refine_step", "1",
            "--num_modes", "1",
            "--force_even_voxels",
            "--write_maps", prefix,
            "--verbosity", "0",
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0 or not (
            os.path.isfile(prefix + ".C_H.map") or os.path.isfile(prefix + ".C.map")
        ):
            raise RuntimeError(
                f"Uni-Dock --write_maps failed (rc={p.returncode}):\n{p.stdout[-800:]}"
            )
        with open(marker, "w") as mf:
            mf.write("ok\n")
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)
    return prefix


def dock_and_score(
    receptor_path: str,
    ligand_paths: Sequence[str] | None = None,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    size: Sequence[float] = (20.0, 20.0, 20.0),
    mode: str = "hyper",
    out_path: str | None = None,
    save_poses_dir: str | None = None,
    unidock_bin: str | None = None,
    models_dir: str | None = None,
    genscore_models_dir: str | None = None,
    refine_top1: bool | None = None,
    use_maps: bool = True,
    maps_cache_dir: str | None = None,
    chunk_size: int = 2000,
    seed: int = 42,
    unidock_cpu: int = 8,
    parse_threads: int = 0,
    device: str = "cuda",
    # Optional overrides over preset defaults
    n_seeds: int | None = None,
    seed_agg: str | None = None,
    search_mode: str | None = None,
    num_modes: int | None = None,
    min_rmsd: float | None = None,
    energy_range: float | None = None,
    cascade_topk: int | None = None,
    precision: str | None = None,
    batch_size: int | None = None,
    scoring: str = "vina",
    spacing: float = 0.375,
    smiles: Sequence[str] | None = None,
    ligand_ids: Sequence[str] | None = None,
    protonate_ph74: bool | None = None,
    n_confs: int | str | None = None,
    quiet: bool = False,
) -> dict:
    """Run GPU molecular docking + exact batched GNINA v1.3.3 3D-CNN rescoring.

    - `mode="turbo"` / `"turbo-1x"`: Zero-I/O native CUDA AutoDock Vina MC + fused 24^3 CL3D
      GNINA CNN (~149 mol/s on 1x H100, ~1.87 hours per 1M dockings).
    - `mode="2x"` / `"1x"` / `"fast"`: Legacy Uni-Dock binary backend + Triton GPU voxelizer.
    """
    if mode not in MODE_PRESETS:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(MODE_PRESETS.keys())}.")
    cfg = dict(MODE_PRESETS[mode])
    if smiles is not None:
        from .ligand_prep import _normalize_n_confs, prepare_smiles_batch
        use_ph74 = (mode == "accurate") if protonate_ph74 is None else bool(protonate_ph74)
        eff_n_confs = _normalize_n_confs(cfg.get("n_confs", 1) if n_confs is None else n_confs)
        tmp_prep = tempfile.mkdtemp(prefix="udg_smiles_prep_")
        tmp_poses = tempfile.mkdtemp(prefix="udg_multiconf_poses_") if (eff_n_confs != 1 and save_poses_dir) else None
        try:
            all_ids = list(ligand_ids) if ligand_ids is not None else [f"lig_{i:06d}" for i in range(len(smiles))]
            prep_paths, kept_parent_ids = prepare_smiles_batch(
                smiles, tmp_prep, ligand_ids=all_ids,
                protonate_ph74=use_ph74, n_threads=parse_threads, seed=seed,
                n_confs=eff_n_confs,
            )
            kept_set = set(kept_parent_ids)
            failed_ids = [lid for lid in all_ids if lid not in kept_set]
            if failed_ids and not quiet:
                print(
                    f"[unidock-gnina] WARNING: {len(failed_ids)}/{len(smiles)} SMILES failed 3D/PDBQT "
                    f"preparation and were skipped (first few: {failed_ids[:5]})",
                    flush=True,
                )
            if not prep_paths:
                raise ValueError("Failed to prepare any valid 3D ligand PDBQT from provided SMILES.")

            is_multiconf = (eff_n_confs != 1) and (len(prep_paths) != len(kept_set) or any("__conf" in os.path.basename(p) for p in prep_paths))
            res = dock_and_score(
                receptor_path=receptor_path, ligand_paths=prep_paths,
                center=center, size=size, mode=mode,
                out_path=(None if is_multiconf else out_path),
                save_poses_dir=(tmp_poses if is_multiconf else save_poses_dir),
                unidock_bin=unidock_bin,
                models_dir=models_dir, genscore_models_dir=genscore_models_dir,
                refine_top1=refine_top1, use_maps=use_maps, maps_cache_dir=maps_cache_dir,
                chunk_size=chunk_size, seed=seed, unidock_cpu=unidock_cpu,
                parse_threads=parse_threads, device=device, n_seeds=n_seeds,
                seed_agg=seed_agg, search_mode=search_mode, num_modes=num_modes,
                min_rmsd=min_rmsd, energy_range=energy_range, cascade_topk=cascade_topk,
                precision=precision, batch_size=batch_size, scoring=scoring,
                spacing=spacing, smiles=None, ligand_ids=None, protonate_ph74=None,
                n_confs=1, quiet=quiet,
            )

            if is_multiconf and isinstance(res, dict) and "results" in res:
                raw_results = res["results"]
                by_parent: dict[str, list[tuple[str, dict]]] = defaultdict(list)
                for cp, parent_id in zip(prep_paths, kept_parent_ids):
                    stem = os.path.splitext(os.path.basename(cp))[0]
                    if stem in raw_results:
                        by_parent[parent_id].append((stem, raw_results[stem]))

                def _conf_rank_key(row: dict) -> float:
                    cs = row.get("cnn_score")
                    gs = row.get("genscore")
                    va = row.get("vina_affinity")
                    if cs is not None and gs is not None:
                        return float(cs) + 0.02 * float(gs) - (0.02 * float(va) if va is not None else 0.0)
                    for k in ("max_cnn_vs", "cnn_vs", "cnn_score"):
                        if row.get(k) is not None:
                            return float(row[k])
                    return -float(va) if va is not None else -1e9

                agg_results: dict[str, dict] = {}
                if save_poses_dir:
                    os.makedirs(save_poses_dir, exist_ok=True)
                for parent_id in all_ids:
                    cands = by_parent.get(parent_id)
                    if not cands:
                        continue
                    best_stem, best_row = max(cands, key=lambda x: _conf_rank_key(x[1]))
                    merged = dict(best_row)
                    valid_max_vs = [r.get("max_cnn_vs") for _, r in cands if r.get("max_cnn_vs") is not None]
                    if valid_max_vs:
                        merged["max_cnn_vs"] = max(valid_max_vs)
                    merged["n_confs_docked"] = len(cands)
                    agg_results[parent_id] = merged
                    if save_poses_dir and tmp_poses:
                        src_pose = os.path.join(tmp_poses, f"{best_stem}_top1.pdbqt")
                        if os.path.isfile(src_pose):
                            safe_parent = best_stem.split("__conf")[0]
                            shutil.copyfile(src_pose, os.path.join(save_poses_dir, f"{safe_parent}_top1.pdbqt"))

                res["results"] = agg_results
                res["n_confs_total"] = len(prep_paths)
                res["n_ligands"] = len(agg_results)
                if "n_total" in res:
                    res["n_total"] = len(agg_results)
                if "n_scored" in res:
                    res["n_scored"] = sum(1 for r in agg_results.values() if r.get("cnn_vs") is not None)
                if "n_docked" in res:
                    res["n_docked"] = sum(1 for r in agg_results.values() if r.get("cnn_vs") is not None)

                if out_path:
                    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                    if out_path.lower().endswith(".json"):
                        with open(out_path, "w") as f:
                            json.dump(res, f, indent=2)
                    else:
                        has_gs = any("genscore" in r for r in agg_results.values())
                        with open(out_path, "w", newline="") as f:
                            w = csv.writer(f)
                            if has_gs:
                                w.writerow(["ligand_id", "cnn_vs", "cnn_score", "cnn_affinity", "genscore", "vina_affinity", "n_modes"])
                                for lid, row in agg_results.items():
                                    w.writerow([
                                        lid,
                                        "" if row.get("cnn_vs") is None else f"{row['cnn_vs']:.6f}",
                                        "" if row.get("cnn_score") is None else f"{row['cnn_score']:.6f}",
                                        "" if row.get("cnn_affinity") is None else f"{row['cnn_affinity']:.6f}",
                                        "" if row.get("genscore") is None else f"{row['genscore']:.6f}",
                                        "" if row.get("vina_affinity") is None else f"{row['vina_affinity']:.6f}",
                                        row.get("n_modes", 0),
                                    ])
                            else:
                                w.writerow(["ligand_id", "cnn_vs", "cnn_score", "cnn_affinity", "vina_affinity", "max_cnn_vs", "n_modes"])
                                for lid, row in agg_results.items():
                                    _write_csv_row(w, lid, row)

            if isinstance(res, dict):
                res["n_input_smiles"] = len(smiles)
                res["n_confs_mode"] = eff_n_confs
                res["failed_ligand_ids"] = failed_ids
            return res
        finally:
            shutil.rmtree(tmp_prep, ignore_errors=True)
            if tmp_poses:
                shutil.rmtree(tmp_poses, ignore_errors=True)
    if not ligand_paths:
        raise ValueError("No ligand PDBQT files or SMILES provided.")
    if cfg.get("backend") == "accurate_cuda":
        if scoring != "vina":
            raise ValueError(
                f"AccurateVinaCUDA (`--mode {mode}`) implements exact AutoDock Vina physics; "
                f"use `--mode 2x` or `--mode 1x` for `--scoring {scoring}`."
            )
        return dock_and_score_accurate(
            receptor_path=receptor_path,
            ligand_paths=ligand_paths,
            center=center,
            size=size,
            out_path=out_path,
            save_poses_dir=save_poses_dir,
            models_dir=models_dir,
            genscore_models_dir=genscore_models_dir,
            chunk_size=min(chunk_size, 1024),
            seed=seed,
            parse_threads=parse_threads,
            n_seeds=n_seeds if n_seeds is not None else cfg["n_seeds"],
            chains_by_bucket=cfg["chains_by_bucket"],
            depth_by_bucket=cfg["depth_by_bucket"],
            num_modes=num_modes if num_modes is not None else cfg["num_modes"],
            min_rmsd_by_bucket=(
                (min_rmsd, min_rmsd, min_rmsd) if min_rmsd is not None else cfg["min_rmsd_by_bucket"]
            ),
            energy_range=energy_range if energy_range is not None else cfg["energy_range"],
            spacing=spacing,
            box_pad=float(cfg.get("box_pad", 2.0)),
            refine_top1=cfg["refine_top1"] if refine_top1 is None else refine_top1,
            refine_lambda_vina=float(cfg.get("refine_lambda_vina", 2.0)),
            refine_steps=int(cfg.get("refine_steps", 50)),
            genscore_n_models=int(cfg.get("genscore_n_models", 3)),
            quiet=quiet,
        )
    if cfg.get("backend") == "fastvina_cuda":
        if scoring != "vina":
            raise ValueError(
                f"FastVinaCUDA (`--mode {mode}`) implements exact AutoDock Vina scoring; "
                f"use `--mode 2x` or `--mode 1x` for `--scoring {scoring}`."
            )
        return dock_and_score_fastvina(
            receptor_path=receptor_path,
            ligand_paths=ligand_paths,
            center=center,
            size=size,
            mode=mode,
            out_path=out_path,
            save_poses_dir=save_poses_dir,
            models_dir=models_dir,
            chunk_size=chunk_size,
            seed=seed,
            parse_threads=parse_threads,
            n_seeds=n_seeds if n_seeds is not None else cfg["n_seeds"],
            chains_per_seed=cfg["chains_per_seed"],
            search_depth=cfg["search_depth"],
            num_modes=num_modes if num_modes is not None else cfg["num_modes"],
            min_rmsd=min_rmsd if min_rmsd is not None else cfg["min_rmsd"],
            energy_range=energy_range if energy_range is not None else cfg["energy_range"],
            cascade_k1=cascade_topk if cascade_topk is not None else cfg["cascade_k1"],
            cascade_k2=cfg["cascade_k2"],
            spacing=spacing,
            use_hyper=bool(cfg.get("use_hyper", False)),
            mid_step=int(cfg.get("mid_step", 12)),
            prune_margin=float(cfg.get("prune_margin", 3.5)),
            mid_step2=int(cfg.get("mid_step2", 0)),
            prune_margin2=float(cfg.get("prune_margin2", 0.0)),
            score_agg=str(cfg.get("score_agg", "top1")),
            quiet=quiet,
        )

    if parse_threads <= 0:
        parse_threads = 16
    if n_seeds is not None:
        cfg["n_seeds"] = n_seeds
    if seed_agg is not None:
        cfg["seed_agg"] = seed_agg
    if search_mode is not None:
        cfg["search_mode"] = search_mode
    if num_modes is not None:
        cfg["num_modes"] = num_modes
    if min_rmsd is not None:
        cfg["min_rmsd"] = min_rmsd
    if energy_range is not None:
        cfg["energy_range"] = energy_range
    if cascade_topk is not None:
        cfg["cascade_topk"] = cascade_topk
    if precision is not None:
        cfg["precision"] = precision
    if batch_size is not None:
        cfg["batch_size"] = batch_size

    ud_bin = find_unidock_bin(unidock_bin)
    rec_abs = os.path.abspath(receptor_path)
    lig_abs = [os.path.abspath(p) for p in ligand_paths]

    # Assign unique ligand IDs (preserving clean filename stems whenever unique).
    raw_stems = [os.path.splitext(os.path.basename(p))[0] for p in lig_abs]
    has_dup_stems = len(set(raw_stems)) != len(raw_stems)
    lig_ids = (
        [f"{i:07d}_{st}" for i, st in enumerate(raw_stems)] if has_dup_stems else raw_stems
    )

    if save_poses_dir:
        os.makedirs(save_poses_dir, exist_ok=True)

    # 1. Initialize GNINA CNN scorer & warm up Triton/cuDNN once.
    t_init0 = time.perf_counter()
    rec_c, rec_t, rec_r = parse_receptor_pdbqt(rec_abs, pocket_center=center)
    scorer = FastGninaCNNScorer(
        device=device,
        precision=cfg["precision"],
        model_names=DEFAULT_MODELS,
        models_dir=models_dir,
        batch_size=cfg["batch_size"],
        channels_last=cfg["channels_last"],
    )
    scorer.warmup(rec_c, rec_t, rec_r, center)
    init_s = time.perf_counter() - t_init0

    # 2. Precompute Uni-Dock affinity maps once (amortized across all chunks).
    map_prefix = None
    t_map0 = time.perf_counter()
    if use_maps:
        map_prefix = ensure_unidock_maps(
            ud_bin, rec_abs, lig_abs[0], center, size,
            scoring=scoring, spacing=spacing, maps_cache_dir=maps_cache_dir,
        )
    map_s = time.perf_counter() - t_map0

    if not quiet:
        print(
            f"[unidock-gnina] Ready (mode={mode}, n_seeds={cfg['n_seeds']}, "
            f"ligands={len(lig_ids)}, chunk={chunk_size}, init={init_s:.2f}s, maps={map_s:.2f}s)",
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
    tot_dock_s = 0.0
    tot_parse_s = 0.0
    tot_cnn_s = 0.0
    tot_poses = 0
    t_run0 = time.perf_counter()

    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") else None
    n_chunks = (len(lig_ids) + chunk_size - 1) // chunk_size

    try:
        for ch_idx in range(n_chunks):
            c0 = ch_idx * chunk_size
            c1 = min(len(lig_ids), c0 + chunk_size)
            c_ids = lig_ids[c0:c1]
            c_paths = lig_abs[c0:c1]

            work_dir = tempfile.mkdtemp(prefix=f"udg_c{ch_idx}_", dir=shm_root)
            try:
                # Build exact Smina AD4 templates for this chunk.
                t_p0 = time.perf_counter()
                templates = build_pdbqt_templates(list(zip(c_ids, c_paths)))
                tpl_s = time.perf_counter() - t_p0

                # Prepare Uni-Dock ligand_index (create symlinks only if filename stems collided).
                idx_file = os.path.join(work_dir, "lig_index.txt")
                if has_dup_stems:
                    sym_dir = os.path.join(work_dir, "in_ligs")
                    os.makedirs(sym_dir, exist_ok=True)
                    with open(idx_file, "w") as f:
                        for lid, lp in zip(c_ids, c_paths):
                            sp = os.path.join(sym_dir, f"{lid}.pdbqt")
                            os.symlink(lp, sp)
                            f.write(sp + "\n")
                else:
                    with open(idx_file, "w") as f:
                        for lp in c_paths:
                            f.write(lp + "\n")

                # Stage 1: Uni-Dock GPU docking (1 or n_seeds independent runs).
                t_d0 = time.perf_counter()
                seed_dirs = []
                for s_idx in range(cfg["n_seeds"]):
                    s_out = os.path.join(work_dir, f"seed_{s_idx}")
                    os.makedirs(s_out, exist_ok=True)
                    seed_dirs.append(s_out)
                    cmd = [
                        ud_bin,
                        "--ligand_index", idx_file,
                        "--dir", s_out,
                        "--scoring", scoring,
                        "--search_mode", cfg["search_mode"],
                        "--num_modes", str(cfg["num_modes"]),
                        "--min_rmsd", str(cfg["min_rmsd"]),
                        "--energy_range", str(cfg["energy_range"]),
                        "--spacing", str(spacing),
                        "--cpu", str(unidock_cpu),
                        "--seed", str(seed + s_idx * 1000),
                        "--verbosity", "0",
                    ]
                    if map_prefix is not None:
                        cmd.extend(["--maps", map_prefix])
                    else:
                        cmd.extend([
                            "--receptor", rec_abs,
                            "--center_x", str(center[0]),
                            "--center_y", str(center[1]),
                            "--center_z", str(center[2]),
                            "--size_x", str(size[0]),
                            "--size_y", str(size[1]),
                            "--size_z", str(size[2]),
                        ])
                    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    if p.returncode != 0:
                        raise RuntimeError(
                            f"Uni-Dock failed on chunk {ch_idx} seed {s_idx}:\n{p.stdout[-1000:]}"
                        )
                dt_dock = time.perf_counter() - t_d0

                # Stage 2a: C++ OpenMP multi-file PDBQT parsing.
                t_p1 = time.perf_counter()
                parse_jobs = []
                job_seed_idx = []
                for s_idx, sd in enumerate(seed_dirs):
                    for lid in c_ids:
                        parse_jobs.append((os.path.join(sd, f"{lid}_out.pdbqt"), lid))
                        job_seed_idx.append(s_idx)
                flat_poses, pose_meta = parse_pdbqt_batch_fast(
                    parse_jobs,
                    templates,
                    max_modes=cfg["num_modes"],
                    n_threads=parse_threads,
                )
                dt_parse = tpl_s + (time.perf_counter() - t_p1)
                tot_poses += len(flat_poses)

                # Stage 2b: Batched GNINA v1.3.3 3D-CNN scoring (Triton GPU voxelizer + cascade).
                t_c0 = time.perf_counter()
                per_seed_mode = (cfg["n_seeds"] > 1) and (cfg["seed_agg"] in ("mean", "median"))
                if per_seed_mode:
                    cascade_keys = [
                        f"s{job_seed_idx[fi]}__{lid}" for fi, lid, _, _ in pose_meta
                    ]
                else:
                    cascade_keys = [lid for _, lid, _, _ in pose_meta]

                if cfg["cascade_topk"] > 0:
                    sc, af, vs = scorer.score_poses_cascade(
                        rec_c, rec_t, rec_r, flat_poses, cascade_keys, topk=cfg["cascade_topk"]
                    )
                else:
                    sc, af, vs = scorer.score_poses(rec_c, rec_t, rec_r, flat_poses)
                if scorer.device.type == "cuda":
                    torch.cuda.synchronize()
                dt_cnn = time.perf_counter() - t_c0

                tot_dock_s += dt_dock
                tot_parse_s += dt_parse
                tot_cnn_s += dt_cnn

                # Stage 3: Aggregate per-ligand (and per-seed for 2x) + optional pose export.
                if per_seed_mode:
                    by_seed_lig: dict[tuple[str, int], list[dict]] = defaultdict(list)
                    for idx, (fi, lid, vscore, m_idx) in enumerate(pose_meta):
                        by_seed_lig[(lid, job_seed_idx[fi])].append({
                            "cnn_score": float(sc[idx]),
                            "cnn_aff": float(af[idx]),
                            "cnn_vs": float(vs[idx]),
                            "vina": vscore,
                            "file_path": parse_jobs[fi][0],
                            "mode_idx": m_idx,
                        })
                    for lid in c_ids:
                        s_vs, s_mvs, s_sc, s_af, s_vn = [], [], [], [], []
                        best_overall = None
                        n_m = 0
                        for s_idx in range(cfg["n_seeds"]):
                            plist = by_seed_lig.get((lid, s_idx), [])
                            if not plist:
                                continue
                            plist.sort(key=lambda x: x["cnn_score"], reverse=True)
                            p0 = plist[0]
                            s_vs.append(p0["cnn_vs"])
                            s_mvs.append(max(p["cnn_vs"] for p in plist))
                            s_sc.append(p0["cnn_score"])
                            s_af.append(p0["cnn_aff"])
                            s_vn.append(p0["vina"])
                            n_m += len(plist)
                            if best_overall is None or p0["cnn_score"] > best_overall["cnn_score"]:
                                best_overall = p0
                        if not s_vs:
                            rec_row = {
                                "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                                "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                            }
                        else:
                            agg_fn = np.mean if cfg["seed_agg"] == "mean" else np.median
                            rec_row = {
                                "cnn_vs": float(agg_fn(s_vs)),
                                "cnn_score": float(agg_fn(s_sc)),
                                "cnn_affinity": float(agg_fn(s_af)),
                                "vina_affinity": float(agg_fn(s_vn)),
                                "max_cnn_vs": float(agg_fn(s_mvs)),
                                "n_modes": n_m,
                            }
                            if save_poses_dir and best_overall is not None:
                                _write_top_pose(save_poses_dir, lid, best_overall, rec_row)
                        all_results[lid] = rec_row
                        if csv_writer is not None:
                            _write_csv_row(csv_writer, lid, rec_row)
                else:
                    by_lig: dict[str, list[dict]] = defaultdict(list)
                    for idx, (fi, lid, vscore, m_idx) in enumerate(pose_meta):
                        by_lig[lid].append({
                            "cnn_score": float(sc[idx]),
                            "cnn_aff": float(af[idx]),
                            "cnn_vs": float(vs[idx]),
                            "vina": vscore,
                            "file_path": parse_jobs[fi][0],
                            "mode_idx": m_idx,
                        })
                    for lid in c_ids:
                        plist = by_lig.get(lid, [])
                        if not plist:
                            rec_row = {
                                "cnn_vs": None, "cnn_score": None, "cnn_affinity": None,
                                "vina_affinity": None, "max_cnn_vs": None, "n_modes": 0,
                            }
                        else:
                            plist.sort(key=lambda x: x["cnn_score"], reverse=True)
                            p0 = plist[0]
                            rec_row = {
                                "cnn_vs": p0["cnn_vs"],
                                "cnn_score": p0["cnn_score"],
                                "cnn_affinity": p0["cnn_aff"],
                                "vina_affinity": p0["vina"],
                                "max_cnn_vs": max(p["cnn_vs"] for p in plist),
                                "n_modes": len(plist),
                            }
                            if save_poses_dir:
                                _write_top_pose(save_poses_dir, lid, p0, rec_row)
                        all_results[lid] = rec_row
                        if csv_writer is not None:
                            _write_csv_row(csv_writer, lid, rec_row)

                if csv_file is not None:
                    csv_file.flush()

                dt_ch = dt_dock + dt_parse + dt_cnn
                if not quiet:
                    print(
                        f"[unidock-gnina] Chunk {ch_idx + 1}/{n_chunks}: "
                        f"ligands={len(c_ids)} poses={len(flat_poses)} "
                        f"wall={dt_ch:.2f}s (dock={dt_dock:.2f}s parse={dt_parse:.2f}s cnn={dt_cnn:.2f}s) "
                        f"rate={len(c_ids) / max(dt_ch, 1e-6):.2f} mol/s",
                        flush=True,
                    )
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
    finally:
        if csv_file is not None:
            csv_file.close()

    total_wall = time.perf_counter() - t_run0
    n_docked = sum(1 for v in all_results.values() if v["cnn_vs"] is not None)
    summary = {
        "mode": mode,
        "config": cfg,
        "receptor": rec_abs,
        "center": list(center),
        "size": list(size),
        "n_ligands": len(lig_ids),
        "n_docked": n_docked,
        "n_poses_scored": tot_poses,
        "init_s": init_s,
        "map_s": map_s,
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


def _write_csv_row(writer, lid: str, row: dict):
    def _fmt(v):
        return "" if v is None else f"{v:.6f}"

    writer.writerow([
        lid,
        _fmt(row["cnn_vs"]),
        _fmt(row["cnn_score"]),
        _fmt(row["cnn_affinity"]),
        _fmt(row["vina_affinity"]),
        _fmt(row["max_cnn_vs"]),
        row["n_modes"],
    ])


def _write_top_pose(save_dir: str, lid: str, pose_rec: dict, agg_row: dict):
    block = extract_pdbqt_model(pose_rec["file_path"], pose_rec["mode_idx"])
    if not block:
        return
    header = (
        f"REMARK UNIDOCK_GNINA_FAST CNN_VS: {agg_row['cnn_vs']:.6f}  "
        f"CNNscore: {agg_row['cnn_score']:.6f}  "
        f"CNNaffinity: {agg_row['cnn_affinity']:.6f}  "
        f"VINA: {agg_row['vina_affinity']:.4f}\n"
    )
    out_p = os.path.join(save_dir, f"{lid}_top1.pdbqt")
    with open(out_p, "w") as f:
        f.write(header)
        f.write(block)
