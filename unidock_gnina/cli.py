"""Command-line interface for `unidock-gnina-fast`."""
from __future__ import annotations

import argparse
import glob
import os
import sys

from .pdbqt_io import compute_autobox
from .pipeline import MODE_PRESETS, dock_and_score


def _collect_ligands(args) -> list[str]:
    paths: list[str] = []
    if args.ligand_index:
        with open(args.ligand_index, "r") as f:
            for line in f:
                p = line.strip()
                if p and not p.startswith("#"):
                    paths.append(p)
    if args.ligand_dir:
        paths.extend(sorted(glob.glob(os.path.join(args.ligand_dir, "*.pdbqt"))))
    if args.ligands:
        paths.extend(args.ligands)
    if not paths:
        raise SystemExit(
            "Error: provide ligands via --ligand-dir, --ligand-index, or --ligands."
        )
    return paths


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        prog="unidock-gnina",
        description=(
            "Ultra-high-throughput GPU molecular docking (FastVinaCUDA / Uni-Dock) + exact batched "
            "GNINA v1.3.3 3D-CNN rescoring (~350 mol/s in hyper mode on 1x H100, ~0.80 hours per 1M dockings)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Recommended flagship hyper mode (~350 mol/s on H100, ~0.80h / 1M dockings):
  unidock-gnina --receptor target.pdbqt --ligand-dir ligands_pdbqt/ \\
      --autobox-ligand ref_lig.sdf --mode hyper --out scores_hyper.csv

  # Ultra-fast 1-seed screening (~665 mol/s on H100, ~0.42h / 1M dockings):
  unidock-gnina --receptor target.pdbqt --ligand-dir ligands_pdbqt/ \\
      --autobox-ligand ref_lig.sdf --mode hyper-1x --out scores_hyper1x.csv

  # Legacy Uni-Dock 2x mode (if nvcc is unavailable or using --scoring vinardo/ad4, ~10.3 mol/s on H100):
  unidock-gnina --receptor target.pdbqt --ligand-dir ligands_pdbqt/ \\
      --autobox-ligand ref_lig.sdf --mode 2x --out scores_2x.csv
""",
    )
    ap.add_argument("--receptor", required=True, help="Receptor PDBQT file.")
    ap.add_argument("--ligand-dir", help="Directory containing input ligand *.pdbqt files.")
    ap.add_argument("--ligand-index", help="Text file with one ligand PDBQT path per line.")
    ap.add_argument("--ligands", nargs="+", help="One or more ligand PDBQT file paths.")
    ap.add_argument("--smiles-file", help="SMILES file (.smi/.txt/.tsv/.csv) to auto-prepare into 3D PDBQT (with pH 7.4 protonation in --mode accurate).")
    ap.add_argument("--smiles", nargs="+", help="One or more inline SMILES strings to auto-prepare and dock.")
    ap.add_argument("--protonate-ph74", action="store_true", help="Force physiological pH 7.4 protonation for SMILES inputs (default ON in --mode accurate).")
    ap.add_argument("--no-protonate", action="store_true", help="Disable pH 7.4 protonation for SMILES inputs.")
    ap.add_argument("--n-confs", default=None, help="Starting 3D conformers per SMILES: integer >=1 or 'auto' (ring-aware 1/2/4; default 'auto' in --mode accurate, 1 in other modes).")

    box = ap.add_argument_group("Binding pocket box (specify --center + --size OR --autobox-ligand)")
    box.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
    box.add_argument("--size", nargs=3, type=float, metavar=("SX", "SY", "SZ"))
    box.add_argument("--autobox-ligand", help="Reference ligand (.pdb, .pdbqt, or .sdf) for autobox.")
    box.add_argument("--autobox-add", type=float, default=4.0, help="Padding in Angstroms (default: 4.0).")

    ap.add_argument(
        "--mode",
        default="hyper",
        choices=list(MODE_PRESETS.keys()),
        help=(
            "Speed/accuracy preset: "
            "'accurate' (high-accuracy v0.4 search + GNINA + blind GenScore GT_ft_0.5 consensus + PB-safe torsion-tree Top-1 polish), "
            "'hyper' (recommended v0.3.0 flagship, HyperVinaCUDA + Static-Receptor TC-Crop S=16 + Bit-Exact TransposedDense13, 2-seed mean, ~350 mol/s on H100), "
            "'hyper-1x' (ultra-fast 1-seed HyperVinaCUDA screening, ~665 mol/s on H100), "
            "'turbo' (v0.2.0 native zero-I/O FastVinaCUDA + compiled 24^3 CL3D GNINA CNN, 2-seed mean, ~149 mol/s on H100), "
            "'turbo-1x' (1-seed FastVinaCUDA, ~290 mol/s on H100), "
            "'2x' (Uni-Dock 2-seed mean, ~10.3 mol/s on H100), "
            "'1x' (Uni-Dock 1-seed balance, ~21-22 mol/s on H100), "
            "'fast' (Uni-Dock coarse Stage-1 screen, ~42.5 mol/s on H100)."
        ),
    )
    ap.add_argument("--out", required=True, help="Output file path (.csv or .json).")
    ap.add_argument("--save-poses-dir", help="Optional directory to save top-1 CNN-ranked pose PDBQTs.")
    ap.add_argument("--chunk-size", type=int, default=2000, help="Ligands per GPU batch chunk (default: 2000).")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42).")
    ap.add_argument("--unidock-bin", help="Path to `unidock` binary (for 2x/1x/fast modes, or set UNIDOCK_BIN).")
    ap.add_argument("--models-dir", help="Directory with GNINA v1.3.3 .pt models (auto-downloads if omitted).")
    ap.add_argument("--genscore-models-dir", help="Directory with GenScore GT_ft_0.5 .pth models for --mode accurate (auto-downloads if omitted).")
    ap.add_argument("--no-refine", action="store_true", help="Disable Stage-4 torsion-tree Top-1 polish in --mode accurate.")
    ap.add_argument("--maps-cache-dir", help="Directory to cache precomputed Uni-Dock affinity maps (2x/1x/fast).")
    ap.add_argument("--no-maps", action="store_true", help="Disable precomputed Uni-Dock affinity map caching.")
    ap.add_argument("--unidock-cpu", type=int, default=8, help="CPU threads for Uni-Dock grid/prep (default: 8).")
    ap.add_argument("--parse-threads", type=int, default=0, help="OpenMP threads for PDBQT parser (0=auto all CPUs).")
    ap.add_argument("--device", default="cuda", help="Torch device: cuda (default) or cpu.")

    adv = ap.add_argument_group("Advanced overrides (optional)")
    adv.add_argument("--n-seeds", type=int, default=None)
    adv.add_argument("--seed-agg", choices=["mean", "median", "pool"], default=None)
    adv.add_argument("--search-mode", choices=["fast", "balance", "detail"], default=None)
    adv.add_argument("--num-modes", type=int, default=None)
    adv.add_argument("--min-rmsd", type=float, default=None)
    adv.add_argument("--energy-range", type=float, default=None)
    adv.add_argument("--cascade-topk", type=int, default=None, help="0 disables cascade (Uni-Dock modes).")
    adv.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default=None)
    adv.add_argument("--batch-size", type=int, default=None)
    adv.add_argument("--scoring", choices=["vina", "vinardo", "ad4"], default="vina")
    adv.add_argument("--spacing", type=float, default=0.375)
    adv.add_argument("--quiet", action="store_true")

    args = ap.parse_args(argv)
    if args.autobox_ligand:
        center, size = compute_autobox(args.autobox_ligand, add=args.autobox_add)
    elif args.center and args.size:
        center, size = tuple(args.center), tuple(args.size)
    else:
        ap.error("Specify either --center X Y Z --size SX SY SZ or --autobox-ligand FILE.")

    smiles_list, smi_ids = None, None
    if args.smiles_file:
        from .ligand_prep import load_smiles_file
        smiles_list, smi_ids = load_smiles_file(args.smiles_file)
    elif args.smiles:
        smiles_list = list(args.smiles)
        smi_ids = [f"lig_{i:06d}" for i in range(len(smiles_list))]
    ligands = None if smiles_list is not None else _collect_ligands(args)
    ph74_opt = False if args.no_protonate else (True if args.protonate_ph74 else None)
    dock_and_score(
        receptor_path=args.receptor,
        ligand_paths=ligands,
        smiles=smiles_list,
        ligand_ids=smi_ids,
        protonate_ph74=ph74_opt,
        n_confs=args.n_confs,
        center=center,
        size=size,
        mode=args.mode,
        out_path=args.out,
        save_poses_dir=args.save_poses_dir,
        unidock_bin=args.unidock_bin,
        models_dir=args.models_dir,
        genscore_models_dir=args.genscore_models_dir,
        refine_top1=(False if args.no_refine else None),
        use_maps=not args.no_maps,
        maps_cache_dir=args.maps_cache_dir,
        chunk_size=args.chunk_size,
        seed=args.seed,
        unidock_cpu=args.unidock_cpu,
        parse_threads=args.parse_threads,
        device=args.device,
        n_seeds=args.n_seeds,
        seed_agg=args.seed_agg,
        search_mode=args.search_mode,
        num_modes=args.num_modes,
        min_rmsd=args.min_rmsd,
        energy_range=args.energy_range,
        cascade_topk=args.cascade_topk,
        precision=args.precision,
        batch_size=args.batch_size,
        scoring=args.scoring,
        spacing=args.spacing,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
