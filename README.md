# unidock-gnina-fast

Ultra-high-throughput GPU molecular docking paired with an exact, batched **GNINA v1.3.3** 3D-CNN rescoring runtime — reaching **344–361 mol/s (`--mode hyper`) / 650–665 mol/s (`--mode hyper-1x`) on 1× NVIDIA H100 + 48 CPUs**, and **418–465 mol/s (`--mode hyper`, `0.60–0.66 h / 1M`, `332–369×` vs tuned regular GNINA) / 800–812 mol/s (`--mode hyper-1x`, `~20 minutes / 1M`, `635–645×` vs tuned regular GNINA) on 1× NVIDIA B200 + 48 CPUs**, with **zero model retraining, zero distillation, and zero active learning**.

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
- **Accuracy metric:** Per-target mean Spearman correlation ($\rho$, 10 seeds for native GPU modes) on `CNN_VS` against a high-exhaustiveness official GNINA v1.3.3 gold standard (`--exhaustiveness 32`).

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
| **`--mode turbo` (`FastVinaCUDA` + Compiled `24³` CL3D CNN, 2-seed mean)** | 148.4–149.6 mol/s | **1.86–1.87 hours** | **117.8–118.7×** | Dev **0.715 ± 0.016** / Test **0.823 ± 0.014** | Zero-I/O unpruned GPU MC + exact full-box `24³` GNINA CNN (Top-10: `0.65`) |
| **`--mode hyper` (`HyperVinaCUDA` + Static-Receptor `TC-Crop` + Zero-Cat `Dense13`, 2-seed)** | **343.9–360.5 mol/s** | **0.77–0.81 hours** | **272.9–286.1×** | Dev **0.722 ± 0.017** / Test **0.801 ± 0.014** | **Recommended (v0.3.0):** Float-SMEM MC + pocket init + mid-chain polish pruning + 5.1× Stage-1 CNN + bit-exact zero-cat Stage-2 (Top-10: `0.64`) |
| **`--mode hyper-1x` (`HyperVinaCUDA` 1-seed screening)** | **650.5–665.1 mol/s** | **0.42–0.43 hours** | **516.2–527.9×** | Dev **0.666 ± 0.020** / Test **0.773 ± 0.012** | **Ultra-fast 1st-pass screen (~25 min / 1M):** 1-seed `HyperVinaCUDA` + top-2 score averaging (Top-10: `0.57`) |

### Multi-GPU Architecture Scaling (Single GPU + 48 CPUs)

Measured end-to-end with the same unified `unidock-gnina-fast` codebase (Dev 3,000 dockings / Held-Out Test 2,000 dockings; speedup column strictly vs tuned regular GNINA base `1.26 mol/s`):

| GPU (1× GPU) | `--mode turbo` | `--mode hyper` (2-seed) | `--mode hyper-1x` (1-seed) | Hyper Time / 1M | Hyper-1x Time / 1M |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1× NVIDIA A100-SXM4-40GB** (`sm_80`) | `83.8 mol/s` (`66.5×`) | **`168.2–172.4 mol/s`** (`133–137×`) | **`317.0 mol/s`** (`252×`) | `1.61–1.65 h` | `0.88 h` |
| **1× NVIDIA H100 80GB HBM3** (`sm_90`) | `148.4–149.6 mol/s` (`118–119×`) | **`343.9–360.5 mol/s`** (`273–286×`) | **`650.5–665.1 mol/s`** (`516–528×`) | `0.77–0.81 h` | `0.42–0.43 h` |
| **1× NVIDIA B200 180GB HBM3e** (`sm_100`) | `193.8 mol/s` (`154×`) | **`418.5–465.4 mol/s`** (`332–369×`) | **`800.1–812.3 mol/s`** (`635–645×`) | **`0.60–0.66 h`** | **`0.34–0.35 h`** (~20 min) |

*Streaming multi-chunk B200 (`12,000` dockings, `chunk_size=1000` with double-buffered async CPU parsing):* **`452.3 mol/s`** local (`439.6 mol/s` even on network NFS) in `--mode hyper`, and **`806.6 mol/s`** in `--mode hyper-1x`. Accuracy parity on B200 (`hyper`: Dev $\rho_{20} = 0.713 \pm 0.019$, Held-Out Test $\rho_{10} = 0.788 \pm 0.010$, Top-10 `0.65`; `hyper-1x`: Held-Out Test Top-10 `0.58`).
>
> **Exactness Parity:** Stage-2 `AddmmTransposedDense13` is **bit-exact** (`MAE = 0.000000`) to GNINA v1.3.3's `dense_1.3.pt` / `dense_1.3_PT_KD_3.pt` (exact spatial bias preserves `Conv3d(padding=1)` borders after folding `BatchNorm3d`). Stage-1 static-receptor `TC-Crop S=16` achieves $\rho = 0.994\text{--}0.997$ against full `24³` `crossdock_default2018_KD_4.pt` while running **5.1× faster** (`>325,000 poses/s` on H100). Use `--mode turbo` when maximum unpruned multi-subpocket exploration (`Test ρ = 0.823`) is preferred over sub-hour speed.

---

## How `v0.3.0` (`--mode hyper` / `--mode hyper-1x`) Works

1. **`HyperVinaCUDA` (`unidock_gnina/csrc/hyper_vina_cuda.cu`):**
   - **Zero-Bank-Conflict Multi-Warp Float-SMEM MC (`XXS/XS/S`):** Specializes Bucket 0 into 3 concurrent streams (`XXS ≤28a blk=128`, `XS ≤32a blk=64`, `S ≤40a blk=64`, exact 256 concurrent threads/ligand), sharing static ligand tables (`s_pairs`, `s_local_xyz`) across 2–4 warps to reach up to **16 warps/SM on B200/H100** and **12 warps/SM on A100** (zero register spills).
   - **Scale-Invariant Deep-Pocket Boltzmann Initialization:** Samples initial ligand translations from a Boltzmann distribution ($b = 0.05$) over attractive interior Vina `C_H` grid voxels (`g32[0] < 0`, excluding 3-voxel boundaries), focusing chains directly in the binding groove rather than bulk solvent (automatically falling back to uniform box sampling if no attractive cavity exists).
   - **Deferred Exact Polish & Safe Mid-Chain Pruning:** Runs fast `5.5 Å` soft-wall exploration (`v_grid = 1.5`), performs **100% exact AutoDock Vina `8.0 Å` `L-BFGS(m=3)` polish** (`ls_max=10`, `df_tol=2e-3`) at checkpoint step 12, dynamically prunes hopeless chains (`> lig_best + 3.5 kcal/mol`), and completes surviving chains through step 40 + final exact polish — cutting H100 MC wall time **`2.5×`** (`13.0 s -> 5.2 s` per 3,000 dockings).
   - Multi-bucket (`S/M/L`) kernels cover arbitrary ligands up to 128 atoms / 32 torsions / 4096 intra-pairs.
2. **Static-Receptor `TC-Crop S=16` Stage-1 CNN (`HyperCNNScorer`, 5.1× faster on H100):**
   - Precomputes the static receptor's 8-phase `0.5 Å` `conv1` volume (`rec_c1_8`) and 64-phase `2.0 Å` `pool1` exterior table (`rec_pool1_64`) **once per receptor (~0.4 s)**.
   - Per batch (`B=1024` on H100 / `B=512` on A100), voxelizes **only the ligand** into a Tensor-Core-aligned `16³ × 16 ch` crop (`±8 Å`), runs cuDNN `c1_lig`, fuses `uint4` static-receptor addition + ReLU, projects `c2` via cuBLAS `F.linear`, fuses interior `AvgPool3d(2,2)` with 1-load exterior `rec_pool1_64` into `12³ × 32 ch`, and executes `torch.compile(CrossdockTail12)` — reaching **`>325,000 poses/s` on H100** (with automatic exact `Pool24` fallback for oversized Bucket M/L ligands).
3. **Hardware-Adaptive Bit-Exact Stage-2 CNN (`AddmmTransposedDense13` / Blackwell 2-Stream `FastDense13`):**
   - Automatically selects bit-exact zero-cat `AddmmTransposedDense13` on Ampere/Hopper (`sm_80`/`sm_90`) and 2-stream overlapped (`vox_pool24 || Dense13`) `max-autotune` `FastDense13` (`BS1=2048, BS2=1024`) on Blackwell (`sm_100+`, 8 TB/s HBM3e + cuDNN 9.15).
   - Algebraically folds all 12 `BatchNorm3d` layers into `Conv3d(padding=1)` with **zero border error** using a precomputed exact 3D spatial bias tensor (2 MB, L2-resident), then transposes each DenseBlock by source tensor (`cv_x0: in→64`, `cv_y0: 16→48`, `cv_y1: 16→32`, `cv_y2: 16→16`) with in-place cuBLAS `torch.addmm` bottlenecks — eliminating all 12 `BatchNorm3d` and all 12 `torch.cat` passes while widening Tensor Core output tiles.
4. **Double-Buffered Async C++17 OpenMP Torsion-Tree PDBQT Parser:** Overlaps Chunk `k+1` file I/O & parsing on a background thread with GPU execution of Chunk `k`, hiding disk/NFS latency completely on multi-chunk virtual screens.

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
- `hyper_vina_cuda.cu`, `fast_vina_cuda.cu`, and `fast_pdbqt_tree_omp.cpp` are compiled automatically for your GPU architecture (`sm_80`/`sm_86`/`sm_89`/`sm_90`) and cached in `~/.cache/unidock_gnina_fast/build/`.

For **offline HPC nodes**, pre-download the 3 `.pt` files and pass `--models-dir /path/to/models` (or set `GNINA_MODELS_DIR`).

---

## Quickstart

### Recommended (`hyper` mode — 344–361 mol/s on H100, ~0.8 h / 1M dockings)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-dir ligands_pdbqt/ \
  --autobox-ligand ref_ligand.sdf \
  --mode hyper \
  --out scores_hyper.csv
```

### Ultra-Fast Million-Molecule Screen (`hyper-1x` — 650–665 mol/s on H100, ~25 min / 1M dockings)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-index zinc_1m_pdbqt_paths.txt \
  --center 26.413 11.282 27.238 \
  --size 22 22 22 \
  --mode hyper-1x \
  --chunk-size 2000 \
  --out scores_1m.csv
```

### Highest Unpruned Fidelity (`turbo` mode — 148–150 mol/s on H100, Held-Out Test $\rho = 0.823$)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-dir ligands_pdbqt/ \
  --autobox-ligand ref_ligand.sdf \
  --mode turbo \
  --out scores_turbo.csv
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
Add `--save-poses-dir top_poses/` to export the top-1 `CNNscore`-ranked pose PDBQT per ligand with `REMARK UNIDOCK_GNINA_FAST CNN_VS ...` headers (supported in `hyper`, `hyper-1x`, `turbo`, `turbo-1x`, and Uni-Dock modes).

### Python API
```python
from unidock_gnina import dock_and_score

summary = dock_and_score(
    receptor_path="receptor.pdbqt",
    ligand_paths=["lig_000.pdbqt", "lig_001.pdbqt"],
    center=(26.413, 11.282, 27.238),
    size=(22.0, 22.0, 22.0),
    mode="hyper",  # or "hyper-1x", "turbo", "turbo-1x", "2x", "1x", "fast"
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
