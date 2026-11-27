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
            "High-throughput GPU molecular docking (Uni-Dock) + exact batched GNINA v1.3.3 "
            "3D-CNN rescoring (Triton GPU voxelizer + C++ OpenMP PDBQT parser)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Recommended 2x mode (matches official GNINA seed-variance accuracy, ~10.3 mol/s on H100):
  unidock-gnina --receptor target.pdbqt --ligand-dir ligands_pdbqt/ \\
      --autobox-ligand ref_lig.sdf --mode 2x --out scores_2x.csv

  # Peak-throughput 1x mode (~21-22 mol/s on H100, ~13h per 1M dockings):
  unidock-gnina --receptor target.pdbqt --ligand-index zinc_1m.txt \\
      --center 26.413 11.282 27.238 --size 22 22 22 --mode 1x --out scores_1x.csv
""",
    )
    ap.add_argument("--receptor", required=True, help="Receptor PDBQT file.")
    ap.add_argument("--ligand-dir", help="Directory containing input ligand *.pdbqt files.")
    ap.add_argument("--ligand-index", help="Text file with one ligand PDBQT path per line.")
    ap.add_argument("--ligands", nargs="+", help="One or more ligand PDBQT file paths.")

    box = ap.add_argument_group("Binding pocket box (specify --center + --size OR --autobox-ligand)")
    box.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
    box.add_argument("--size", nargs=3, type=float, metavar=("SX", "SY", "SZ"))
    box.add_argument("--autobox-ligand", help="Reference ligand (.pdb, .pdbqt, or .sdf) for autobox.")
    box.add_argument("--autobox-add", type=float, default=4.0, help="Padding in Angstroms (default: 4.0).")

    ap.add_argument(
        "--mode",
        default="2x",
        choices=list(MODE_PRESETS.keys()),
        help=(
            "Speed/accuracy preset: "
            "'2x' (recommended, 2-seed mean, GNINA seed-noise-equivalent, ~10.3 mol/s on H100), "
            "'1x' (1-seed balance, ~21-22 mol/s on H100), "
            "'fast' (coarse Stage-1 screen, ~42.5 mol/s on H100)."
        ),
    )
    ap.add_argument("--out", required=True, help="Output file path (.csv or .json).")
    ap.add_argument("--save-poses-dir", help="Optional directory to save top-1 CNN-ranked pose PDBQTs.")
    ap.add_argument("--chunk-size", type=int, default=2000, help="Ligands per GPU batch chunk (default: 2000).")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42).")
    ap.add_argument("--unidock-bin", help="Path to `unidock` binary (or set UNIDOCK_BIN).")
    ap.add_argument("--models-dir", help="Directory with GNINA v1.3.3 .pt models (auto-downloads if omitted).")
    ap.add_argument("--maps-cache-dir", help="Directory to cache precomputed Uni-Dock affinity maps.")
    ap.add_argument("--no-maps", action="store_true", help="Disable precomputed Uni-Dock affinity map caching.")
    ap.add_argument("--unidock-cpu", type=int, default=8, help="CPU threads for Uni-Dock grid/prep (default: 8).")
    ap.add_argument("--parse-threads", type=int, default=16, help="OpenMP threads for PDBQT parser (default: 16).")
    ap.add_argument("--device", default="cuda", help="Torch device: cuda (default) or cpu.")

    adv = ap.add_argument_group("Advanced overrides (optional)")
    adv.add_argument("--n-seeds", type=int, default=None)
    adv.add_argument("--seed-agg", choices=["mean", "median", "pool"], default=None)
    adv.add_argument("--search-mode", choices=["fast", "balance", "detail"], default=None)
    adv.add_argument("--num-modes", type=int, default=None)
    adv.add_argument("--min-rmsd", type=float, default=None)
    adv.add_argument("--energy-range", type=float, default=None)
    adv.add_argument("--cascade-topk", type=int, default=None, help="0 disables cascade (evaluates all 3 models on all poses).")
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

    ligands = _collect_ligands(args)
    dock_and_score(
        receptor_path=args.receptor,
        ligand_paths=ligands,
        center=center,
        size=size,
        mode=args.mode,
        out_path=args.out,
        save_poses_dir=args.save_poses_dir,
        unidock_bin=args.unidock_bin,
        models_dir=args.models_dir,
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
