# unidock-gnina-fast

High-throughput GPU molecular docking (**Uni-Dock**) paired with a fast, exact, batched **GNINA v1.3.3** 3D-CNN rescoring runtime (**Triton GPU voxelizer + C++ OpenMP PDBQT parser + 2-stage exact-ensemble cascade**).

Designed for million-molecule virtual screening campaigns targeting GNINA's default `CNN_VS` (`CNNscore * CNNaffinity`) score on NVIDIA GPUs (H100 / A100 / RTX).

> **Upstream Credit & Transparency:**
> This repository does **not** train any neural network or modify any docking force field. It combines:
> 1. **[Uni-Dock](https://github.com/dptech-corp/Uni-Dock)** (DP Technology) for GPU-accelerated Vina pose search (Stage 1).
> 2. **[GNINA v1.3.3](https://github.com/gnina/gnina)** (David Koes Lab, University of Pittsburgh) — using GNINA's **official, unmodified pretrained TorchScript 3D-CNN weights** (`dense_1.3.pt`, `dense_1.3_PT_KD_3.pt`, `crossdock_default2018_KD_4.pt`) and exact Smina/libmolgrid atom-typing & voxelization formulas (Stage 2).

---

## Benchmarks (1× NVIDIA H100 + 48 CPU Cores)

Measured on PMO-Dock receptors with 100 fixed ZINC250K molecules (3D conformers pre-generated once):
- **Dev (3 targets, 300 dockings):** `parp1`, `fa7`, `5ht1b`
- **Strictly Held-Out Test (2 targets, 200 dockings — never tuned on):** `braf`, `jak2`
- **Accuracy metric:** Per-target mean Spearman correlation ($\rho$) on `CNN_VS` against a high-exhaustiveness official GNINA v1.3.3 gold standard (`--exhaustiveness 32`).

| Pipeline Stage (1× H100 + 48 CPUs) | Throughput | Time for 1M Dockings | Speedup vs Tuned Base | Accuracy vs Gold (`exh=32`) | Key Change / Bottleneck |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Regular GNINA (out-of-the-box, `--cpu 48`)** | 0.38 mol/s | **30.1 days** (723 h) | 0.31× | Dev 0.790 / Test 0.858 | Single GNINA process underutilizes both CPU & GPU |
| **Regular GNINA (tuned: 12 workers × 4 CPUs)** | 1.26 mol/s | **9.2 days** (221 h) | **1.00×** | Dev 0.790 / Test 0.858 *(seed noise: 0.766 / 0.844)* | **95.6% CPU Vina MC**, 4.4% GPU CNN |
| *Step 1:* Decoupled GNINA-Vina + `FastGninaCNNScorer` (FP16) | 1.10 mol/s | **10.6 days** (253 h) | 0.87× | Lossless ($\rho_{s42}=0.994$) | Speeding up GPU CNN alone cannot beat 1× while MC stays on CPU |
| *Step 2:* Naive Uni-Dock (`balance`, 9 modes, OpenBabel I/O) + GPU CNN | 10.25 mol/s | **27.1 hours** (1.1 d) | 8.2× | Poor ($\rho_{s42}=0.614$, MAE 0.95) | OpenBabel atom-typing errors + 9-mode cutoff dropped CNN winners |
| *Step 3:* + Exact AD4 parser + 50 modes + `--min_rmsd 1.5` + cached maps | 7.38 mol/s | **37.6 hours** (1.6 d) | 5.9× | Fixed ($\rho_{s42}=0.672$, MAE 0.65) | Accuracy fixed, but Python I/O & voxelizer/cuDNN stalls took >50% of time |
| *Step 4:* + Triton GPU voxelizer + C++ OpenMP parser + `/dev/shm` *(100 lig/target)* | 11.50 mol/s | **24.2 hours** (1.0 d) | 9.2× | Dev 0.753 / Test 0.768 | Cut CNN+I/O from ~15 s to 0.7 s per 5,000 poses |
| **`--mode 1x` (1-seed, steady-state 1,000+ lig/target)** | **20.5–22.1 mol/s** | **12.6–13.6 hours** | **16–18×** *(53–58× vs 1-cmd)* | Dev 0.68–0.75 / Test 0.763 | Peak balanced throughput |
| **`--mode 2x` (2-seed mean, steady-state 1,000+ lig/target)** | **10.2–10.3 mol/s** | **26.9–27.2 hours** | **8.1–8.2×** *(27× vs 1-cmd)* | Dev **0.761** / Test **0.825–0.838** | **Recommended:** matches official GNINA's own seed-noise accuracy on Dev & Test |

On identical poses, `FastGninaCNNScorer` reproduces official GNINA v1.3.3 to **$\rho = 0.9965$** (`CNNscore` MAE `0.0052`, `CNNaffinity` MAE `0.0174`).

---

## Why Naive `Uni-Dock + GNINA` Fails — And What This Package Fixes

1. **Exact Smina/AD4 PDBQT parsing (zero OpenBabel):** OpenBabel's `PerceiveBondOrders` corrupts atom typing on docked PDBQT files (`-0.15` Spearman $\rho$) and is slow. Our custom C++ OpenMP parser (`unidock_gnina/pdbqt_io.py`) reads AD4 column `77:79` directly with Smina's exact `1.1 * (r_cov1 + r_cov2)` covalent bonding rule at **~126,000 poses/s** (50,000 poses in `0.37 s`).
2. **Diverse candidate pose generation:** Default `num_modes=9` misses CNN top-ranked poses that Vina ranks #15–#40, and `min_rmsd=1.0` lets false-positive Vina basins monopolize output slots. Using `--num_modes 50 --min_rmsd 1.5 --energy_range 100` fixes both.
3. **2-seed mean aggregation (`--mode 2x`):** Pooling poses across seeds introduces extreme-value selection bias; running 2 independent GPU seeds and taking the mean of per-seed top-1 `CNN_VS` cuts Monte Carlo variance down to official GNINA's own single-seed noise band.
4. **Atom-Centric Triton GPU voxelizer + batched 3-model cascade:** Eliminates GNINA's `batch_size=1`, 3× redundant voxelization, global mutex, and cuDNN tail-batch re-autotuning stalls. Voxelizes at **>30,000 poses/s** (`max_diff = 5e-7` vs C++ reference) and scores 5,000 poses in **0.41 s** on an H100.
5. **1M-ligand streaming ready:** Precomputes & caches Uni-Dock receptor affinity maps once per `(receptor, box)` and processes ligands in RAM-disk (`/dev/shm`) chunks (`--chunk-size 2000`), keeping `/dev/shm` usage under ~300 MB while streaming scores to CSV.

---

## Installation

### Prerequisites
- Linux with NVIDIA GPU + CUDA
- **[Uni-Dock](https://github.com/dptech-corp/Uni-Dock)** (`unidock` binary on `PATH`, or pass `--unidock-bin`)
- Python 3.10+, PyTorch (CUDA), Triton, NumPy
- `g++` with OpenMP (optional but strongly recommended; auto-compiles the C++ OpenMP PDBQT parser on first run, falls back to pure Python if unavailable)

```bash
# 1. Install Uni-Dock (example via conda/mamba)
conda install -c conda-forge unidock

# 2. Install unidock-gnina-fast
pip install git+https://github.com/YerevaNN/unidock-gnina-fast.git
# (or editable install from a local clone)
git clone https://github.com/YerevaNN/unidock-gnina-fast.git
cd unidock-gnina-fast
pip install -e .
```

On first run, the 3 official GNINA v1.3.3 pretrained TorchScript models (7.2 MB total) are automatically downloaded from [`gnina/gnina@v1.3.3`](https://github.com/gnina/gnina/tree/v1.3.3/gninasrc/lib/models) and verified by SHA-256 into `~/.cache/unidock_gnina_fast/models/`.

For **offline HPC nodes**, pre-download those 3 `.pt` files (`dense_1.3.pt`, `dense_1.3_PT_KD_3.pt`, `crossdock_default2018_KD_4.pt`) and pass `--models-dir /path/to/models` (or set `GNINA_MODELS_DIR`).

---

## Quickstart

### Recommended (`2x` mode — GNINA seed-noise-equivalent accuracy, ~10.3 mol/s on H100)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-dir ligands_pdbqt/ \
  --autobox-ligand ref_ligand.sdf \
  --mode 2x \
  --out scores_2x.csv
```

### Peak Balanced Throughput (`1x` mode — ~21–22 mol/s on H100, ~13 h per 1M dockings)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-index zinc_1m_pdbqt_paths.txt \
  --center 26.413 11.282 27.238 \
  --size 22 22 22 \
  --mode 1x \
  --chunk-size 2000 \
  --out scores_1x.csv
```

### Saving Top-Ranked Docked Poses
Add `--save-poses-dir top_poses/` to export the top-1 `CNNscore`-ranked pose PDBQT per ligand with `REMARK UNIDOCK_GNINA_FAST CNN_VS ...` headers.

### Python API
```python
from unidock_gnina import dock_and_score

summary = dock_and_score(
    receptor_path="receptor.pdbqt",
    ligand_paths=["lig_000.pdbqt", "lig_001.pdbqt"],
    center=(26.413, 11.282, 27.238),
    size=(22.0, 22.0, 22.0),
    mode="2x",  # or "1x" / "fast"
    out_path="scores.csv",
)
print(f"Throughput: {summary['mol_per_s']:.2f} mol/s")
```

---

## Credits & Citations

If you use `unidock-gnina-fast` in your research, **please cite GNINA, Uni-Dock, and AutoDock Vina / Smina** — they provide the pretrained 3D-CNN models, scoring functions, and GPU docking engine that make this pipeline possible:

- **GNINA:** McNutt, A. T., Francoeur, P., Aggarwal, R., Masuda, T., Meli, R., Ragoza, M., Sunseri, J., & Koes, D. R. (2021). *GNINA 1.0: molecular docking with deep learning.* Journal of Cheminformatics, 13(1), 43. https://github.com/gnina/gnina
- **Uni-Dock:** Yu, Y., Cai, C., Wang, J., Bo, Z., Zhu, Z., & Zheng, H. (2023). *Uni-Dock: GPU-Accelerated Docking Enables Ultralarge Virtual Screening.* Journal of Chemical Theory and Computation, 19(11), 3336–3345. https://github.com/dptech-corp/Uni-Dock
- **Smina:** Koes, D. R., Baumgartner, M. P., & Camacho, C. J. (2013). *Lessons learned in empirical scoring with smina from the CSAR 2011 benchmarking exercise.* Journal of Chemical Information and Modeling, 53(8), 1893–1904.
- **AutoDock Vina:** Trott, O., & Olson, A. J. (2010). *AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading.* Journal of Computational Chemistry, 31(2), 455–461.

## License

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
