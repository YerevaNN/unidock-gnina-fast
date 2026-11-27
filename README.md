# unidock-gnina-fast

Ultra-high-throughput GPU molecular docking paired with an exact, batched **GNINA v1.3.3** 3D-CNN rescoring runtime — reaching **~149 mol/s on 1× NVIDIA H100 + 48 CPUs (`1.87 hours` per 1,000,000 dockings, `118×` faster than tuned regular GNINA)** with **zero model retraining, zero distillation, and zero active learning**.

Designed for million-molecule virtual screening campaigns targeting GNINA's default `CNN_VS` (`CNNscore * CNNaffinity`) score on NVIDIA GPUs (H100 / A100 / RTX).

> **Upstream Credit & Transparency:**
> This repository does **not** train any neural network or modify any docking force field. It builds on:
> 1. **[GNINA v1.3.3](https://github.com/gnina/gnina)** (David Koes Lab, University of Pittsburgh) — using GNINA's **official, unmodified pretrained TorchScript 3D-CNN weights** (`dense_1.3.pt`, `dense_1.3_PT_KD_3.pt`, `crossdock_default2018_KD_4.pt`) and exact Smina/libmolgrid atom-typing & voxelization formulas.
> 2. **[AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina)** (Scripps) & **[Smina](https://sourceforge.net/projects/smina/)** — exact AutoDock Vina scoring potentials, trilinear affinity grids, and covalent atom typing.
> 3. **[Uni-Dock](https://github.com/dptech-corp/Uni-Dock)** (DP Technology) — GPU-accelerated docking architecture and optional backend for `--mode 2x` / `--mode 1x` / `--mode fast` (and `vinardo`/`ad4` scoring).

---

## Benchmarks (1× NVIDIA H100 + 48 CPU Cores)

Measured on PMO-Dock receptors with fixed ZINC250K molecules (3D conformers pre-generated once):
- **Dev (3 targets):** `parp1`, `fa7`, `5ht1b` (steady-state `3,000` dockings: 1,000 ligands/target)
- **Strictly Held-Out Test (2 targets — never tuned on):** `braf`, `jak2` (steady-state `2,000` dockings: 1,000 ligands/target)
- **Accuracy metric:** Per-target mean Spearman correlation ($\rho$) on `CNN_VS` against a high-exhaustiveness official GNINA v1.3.3 gold standard (`--exhaustiveness 32`).

| Pipeline Stage (1× H100 + 48 CPUs) | Throughput | Time for 1M Dockings | Speedup vs Tuned Base | Accuracy vs Gold (`exh=32`) | Key Change / Bottleneck |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Regular GNINA (out-of-the-box, `--cpu 48`)** | 0.38 mol/s | **30.1 days** (723 h) | 0.31× | Dev 0.790 / Test 0.858 | Single GNINA process underutilizes both CPU & GPU |
| **Regular GNINA (tuned: 12 workers × 4 CPUs)** | 1.26 mol/s | **9.2 days** (221 h) | **1.00×** | Dev 0.790 / Test 0.858 *(seed noise: 0.766 / 0.844)* | **95.6% CPU Vina MC**, 4.4% GPU CNN |
| *Step 1:* Decoupled GNINA-Vina + `FastGninaCNNScorer` (FP16) | 1.10 mol/s | **10.6 days** (253 h) | 0.87× | Lossless ($\rho_{s42}=0.994$) | Speeding up GPU CNN alone cannot beat 1× while MC stays on CPU |
| *Step 2:* Naive Uni-Dock (`balance`, 9 modes, OpenBabel I/O) + GPU CNN | 10.25 mol/s | **27.1 hours** (1.1 d) | 8.2× | Poor ($\rho_{s42}=0.614$, MAE 0.95) | OpenBabel atom-typing errors + 9-mode cutoff dropped CNN winners |
| *Step 3:* + Exact AD4 parser + 50 modes + `--min_rmsd 1.5` + cached maps | 7.38 mol/s | **37.6 hours** (1.6 d) | 5.9× | Fixed ($\rho_{s42}=0.672$, MAE 0.65) | Accuracy fixed, but Python I/O & voxelizer/cuDNN stalls took >50% of time |
| *Step 4:* + Triton GPU voxelizer + C++ OpenMP parser + `/dev/shm` *(100 lig/target)* | 11.50 mol/s | **24.2 hours** (1.0 d) | 9.2× | Dev 0.753 / Test 0.768 | Cut CNN+I/O from ~15 s to 0.7 s per 5,000 poses |
| **`--mode 2x` (Uni-Dock 2-seed mean, steady-state 1,000+ lig/target)** | 10.2–10.3 mol/s | **26.9–27.2 hours** | 8.1–8.2× | Dev **0.761** / Test **0.825–0.838** | Uni-Dock GPU MC + batched GNINA CNN |
| **`--mode 1x` (Uni-Dock 1-seed, steady-state 1,000+ lig/target)** | 20.5–22.1 mol/s | **12.6–13.6 hours** | 16.3–17.5× | Dev 0.68–0.75 / Test 0.763 | Single-seed Uni-Dock + batched GNINA CNN |
| **`--mode turbo` (Native `FastVinaCUDA` + Compiled `24³` CL3D CNN, 2-seed mean)** | **148.4–149.6 mol/s** | **1.86–1.87 hours** | **117.8–118.7×** | Dev **0.715 ± 0.016** / Test **0.823 ± 0.014** | **Recommended (`14.5×` faster than `2x`!):** Zero-I/O GPU MC + fused `24³` pool-voxelizer + `torch.compile` exact GNINA weights |

> **Single A100 Reference (`1× A100-SXM4-40GB`):** `--mode turbo` reaches **`83.8 mol/s`** (`3.3 hours / 1M dockings`, **`11.7×`** faster than `--mode 2x` on A100 at `7.14 mol/s`) with identical Held-Out Test accuracy ($\rho_{e32} = 0.823 \pm 0.014$, Top-10 overlap `0.65`).
>
> **Exactness Parity:** On identical poses, the fused `24³` CL3D voxelizer + `CompiledPool24CNNScorer` matches official GNINA v1.3.3 to **`CNNscore` MAE = `0.00006–0.00010` ($\rho = 0.999999$)** across all 3 official unmodified models.

---

## How `--mode turbo` Achieves 118× Over Tuned GNINA (and 14.5× Over `--mode 2x`)

1. **Zero-I/O GPU-to-GPU Architecture (`FastVinaCUDA`):** Eliminates external process launches and `/dev/shm` PDBQT serialization completely — docked coordinates stay in GPU HBM from Monte Carlo search straight through RMSD clustering and 3D-CNN scoring.
2. **High-Throughput CUDA Vina MC + L-BFGS(`m=3`):** Flat state-machine kernel with persistent per-block work-stealing, shared-memory Gauss1/Gauss2 LUT (zero `__expf` in inner pair loop), sorted-`(rigid_a, rigid_b)` register-blocked force/torque accumulation, LPT complexity-sorted multi-block scheduling (`bpl=2`, `243 mol/s` MC-only on H100), and automatic multi-bucket dispatch (Buckets S `≤40A/8T`, M `≤72A/18T`, L `≤128A/32T`).
3. **Zero-Stack Fused `24³` Pool-During-Voxelization CL3D Kernel (`91,500+ poses/s` on A100):** Fuses `crossdock_default2018_KD_4`'s initial `AvgPool3d(2,2)` and `dense_1.3`'s initial `MaxPool3d(2,2)` directly into the CUDA voxelization kernel via warp shuffles with an active-channel bitmask and 64-bit coalesced stores — writing `[B, 24, 24, 24, 28]` directly in `channels_last_3d` FP16 (**8× less HBM bandwidth** than `48³`).
4. **Compiled Unmodified Official GNINA v1.3.3 Models + 3-Stage Exact-Ensemble Cascade:** Unwraps GNINA's TorchScript `.pt` checkpoints into plain `nn.Module`s holding the **exact unmodified `state_dict` weights**, unlocking `channels_last_3d` + `torch.compile(mode="reduce-overhead")` (**`61,500+ poses/s`** for `crossdock`, **`10,300+ poses/s`** for `dense_1.3` on A100; faster on H100), paired with a lossless 3-stage cascade (`crossdock m40 → k8` → `dense_1.3 k8 → k2` → `dense_1.3_PT_KD_3 k2 → 1`) and `0.5 Å` cross-seed RMSD deduplication.
5. **C++17 OpenMP Torsion-Tree PDBQT Parser:** Parses, Smina-types, builds torsion trees + exact 1-4 excluded intra-pairs, LPT-sorts, and packs **1,000 PDBQT ligands in `13.7 ms`** (`>72,000 lig/s`), eliminating CPU bottlenecks completely (`0.05–0.08 s` per 3,000 dockings on H100 + 48 CPUs).

---

## Installation

### Prerequisites
- Linux with NVIDIA GPU + CUDA Toolkit (`nvcc` on `PATH` or in `/usr/local/cuda*/bin/nvcc`, or set `NVCC`)
- `g++` with OpenMP (for the C++17 OpenMP PDBQT torsion-tree parser)
- Python 3.10+, PyTorch 2.1+ (CUDA), NumPy
- *(Optional, only for legacy `--mode 2x`/`1x`/`fast` or `vinardo`/`ad4` scoring)*: **[Uni-Dock](https://github.com/dptech-corp/Uni-Dock)** (`conda install -c conda-forge unidock`) and Triton (`pip install triton`)

```bash
pip install git+https://github.com/YerevaNN/unidock-gnina-fast.git
# Or editable install from a local clone:
git clone https://github.com/YerevaNN/unidock-gnina-fast.git
cd unidock-gnina-fast
pip install -e .
```

On first run:
- The 3 official GNINA v1.3.3 pretrained TorchScript models (7.2 MB total) are automatically downloaded from [`gnina/gnina@v1.3.3`](https://github.com/gnina/gnina/tree/v1.3.3/gninasrc/lib/models) and verified by SHA-256 into `~/.cache/unidock_gnina_fast/models/`.
- `fast_vina_cuda.cu` and `fast_pdbqt_tree_omp.cpp` are compiled automatically for your GPU architecture (`sm_80`/`sm_86`/`sm_89`/`sm_90`) and cached in `~/.cache/unidock_gnina_fast/build/`.

For **offline HPC nodes**, pre-download the 3 `.pt` files and pass `--models-dir /path/to/models` (or set `GNINA_MODELS_DIR`).

---

## Quickstart

### Recommended (`turbo` mode — ~149 mol/s on H100, ~1.87 h / 1M dockings, Held-Out Test $\rho = 0.823$)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-dir ligands_pdbqt/ \
  --autobox-ligand ref_ligand.sdf \
  --mode turbo \
  --out scores_turbo.csv
```

### Million-Molecule Streaming Screen
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-index zinc_1m_pdbqt_paths.txt \
  --center 26.413 11.282 27.238 \
  --size 22 22 22 \
  --mode turbo \
  --chunk-size 2000 \
  --out scores_1m.csv
```

### Legacy Uni-Dock Backend (`2x` / `1x` / `fast` modes)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-dir ligands_pdbqt/ \
  --autobox-ligand ref_ligand.sdf \
  --mode 2x \
  --out scores_2x.csv
```

### Saving Top-Ranked Docked Poses
Add `--save-poses-dir top_poses/` to export the top-1 `CNNscore`-ranked pose PDBQT per ligand with `REMARK UNIDOCK_GNINA_FAST CNN_VS ...` headers (supported in both `turbo` and Uni-Dock modes).

### Python API
```python
from unidock_gnina import dock_and_score

summary = dock_and_score(
    receptor_path="receptor.pdbqt",
    ligand_paths=["lig_000.pdbqt", "lig_001.pdbqt"],
    center=(26.413, 11.282, 27.238),
    size=(22.0, 22.0, 22.0),
    mode="turbo",  # or "turbo-1x", "2x", "1x", "fast"
    out_path="scores.csv",
)
print(f"Throughput: {summary['mol_per_s']:.2f} mol/s")
```

---

## Credits & Citations

If you use `unidock-gnina-fast` in your research, **please cite GNINA, AutoDock Vina, Smina, and Uni-Dock** — they provide the pretrained 3D-CNN models, scoring functions, and GPU docking foundations that make this pipeline possible:

- **GNINA:** McNutt, A. T., Francoeur, P., Aggarwal, R., Masuda, T., Meli, R., Ragoza, M., Sunseri, J., & Koes, D. R. (2021). *GNINA 1.0: molecular docking with deep learning.* Journal of Cheminformatics, 13(1), 43. https://github.com/gnina/gnina
- **Uni-Dock:** Yu, Y., Cai, C., Wang, J., Bo, Z., Zhu, Z., & Zheng, H. (2023). *Uni-Dock: GPU-Accelerated Docking Enables Ultralarge Virtual Screening.* Journal of Chemical Theory and Computation, 19(11), 3336–3345. https://github.com/dptech-corp/Uni-Dock
- **Smina:** Koes, D. R., Baumgartner, M. P., & Camacho, C. J. (2013). *Lessons learned in empirical scoring with smina from the CSAR 2011 benchmarking exercise.* Journal of Chemical Information and Modeling, 53(8), 1893–1904.
- **AutoDock Vina:** Trott, O., & Olson, A. J. (2010). *AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading.* Journal of Computational Chemistry, 31(2), 455–461.

## License

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
