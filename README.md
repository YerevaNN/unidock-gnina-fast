# unidock-gnina-fast

High-throughput GPU molecular docking paired with exact **GNINA v1.3.3** 3D-CNN and **GenScore** scoring — with **zero model retraining, zero distillation, and zero active learning**.

Choose between **two primary modes** depending on your workload:
- **`--mode hyper`** *(default)* — Ultra-fast million-molecule virtual screening (**134.7 mol/s on 1× A100**, **285.7 mol/s on 1× H100**, `< 1 h / 1M` dockings) with exact GNINA v1.3.3 3D-CNN scoring.
- **`--mode accurate`** *(v0.5)* — High-accuracy pose prediction & redocking (**+10–12 pp** on PoseBusters-428, **98.8% PB-valid**, **100% `8/8` `< 2 Å` / `0.79 Å` median** on blind human GPCRs) with built-in **pH 7.4 ligand protonation**, 8-octant spatial CUDA pruning, and Stage-3 two-tier GNINA cascade (**88.6 mol/s on 1× B200**, **25.7+ mol/s on 1× A100**).

> **Upstream Credit & Transparency:**
> This repository does **not** train any neural network or modify any docking force field. It builds on:
> 1. **[GNINA v1.3.3](https://github.com/gnina/gnina)** (David Koes Lab, University of Pittsburgh) — official, unmodified pretrained TorchScript 3D-CNN weights (`dense_1.3.pt`, `dense_1.3_PT_KD_3.pt`, `crossdock_default2018_KD_4.pt`) and exact Smina/libmolgrid atom-typing & voxelization formulas.
> 2. **[GenScore](https://github.com/sc8668/GenScore)** (Shen et al., *Chem. Sci.* 2023) — official, unmodified `GT_ft_0.5` GraphTransformer + MDN checkpoints (`GT_ft_0.5_{1,2,3}.pth`), re-implemented in zero-dependency pure PyTorch/RDKit for `--mode accurate`.
> 3. **[AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina)** (Scripps) & **[Smina](https://sourceforge.net/projects/smina/)** — exact AutoDock Vina scoring potentials, trilinear affinity grids, and covalent atom typing.
> 4. **[Uni-Dock](https://github.com/dptech-corp/Uni-Dock)** (DP Technology) — GPU docking architecture and optional backend for legacy `--mode 2x`/`1x`/`fast` (and `vinardo`/`ad4`).

---

## `--mode hyper` vs. `--mode accurate`

All accuracy metrics are evaluated on **PoseBusters v2** (`n = 428`, including a strictly held-out `n = 300` test split) and **PMO-Dock 5-target virtual screening** (Spearman $\rho$ against official GNINA v1.3.3 `--exhaustiveness 32` gold standard on Dev: `parp1`, `fa7`, `5ht1b` and Held-Out Test: `braf`, `jak2`). Batch speed is steady-state throughput on a single GPU.

| Mode | PoseBusters-428 (`< 2 Å`) | Held-Out Test-300 (`< 2 Å`) | Median RMSD / `PB-valid` | PMO-Dock VS ($\rho$, Dev / Test) | Batch Speed (1× A100-40GB) | Time / 1M (1× A100) | Single-Ligand Latency (warm) | Best Use Case |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :--- |
| *Regular GNINA (tuned, 48 CPUs)* | *—* | *—* | *—* | *0.790 / 0.858* | *1.26 mol/s* (`1.0×`) | *9.2 days* | *—* | CPU reference baseline |
| **`--mode hyper`** *(default)* | **67.1%** (`287/428`) | **66.0%** (`198/300`) | `1.11 Å` / — | **0.696 / 0.817** | **134.7 mol/s** (`107×`)* | **2.06 h*** | **`0.82 s`** *(H100)* | Million-molecule virtual screening |
| **`--mode accurate`** | **76.9%** (`329/428`)† | **77.0%** (`231/300`) | **`0.86 Å`** / **`98.8%`** | **0.768 / 0.811** | **25.7 mol/s** (`20.4×`) | **10.8 h** | **`~1.0 s`** compute (`1.5–1.9 s` total) | Pose prediction, redocking, hit-to-lead |

*\*On **1× NVIDIA H100 80GB**, `--mode hyper` runs at **`285.7 mol/s`** (`0.97 h / 1M`, `227×` vs tuned GNINA), and single-seed `--mode hyper-1x` reaches **`525.9 mol/s`** (`0.53 h / 1M`, `417×`).*
*†`--mode accurate` improves PoseBusters-428 by **`+10–12 pp`** over `--mode hyper` (McNemar `p = 5.0e-9`), cuts far misses (`≥ 5 Å`) by ~61%, and achieves **76.6%** `< 2 Å & PB-valid` (**77.0%** on Held-Out Test-300; 4-seed mean **77.6%**, best seed **79.7%**). Batch throughput on `parp1` steady-state: `22.7 mol/s` (100 ligs) / `25.7 mol/s` (500 ligs).*

---

## How the Two Modes Work

### `--mode hyper` (Ultra-Fast Screening)
- **`HyperVinaCUDA` (`unidock_gnina/csrc/hyper_vina_cuda.cu`):** Concurrent multi-warp float-SMEM Monte Carlo (`XXS/XS/S` streams), unbiased uniform box init (`384` chains × 2 seeds), smart immediate polish, and 8-octant spatial pruning.
- **Static-Receptor `TC-Crop S=16` + Bit-Exact `AddmmTransposedDense13`:** Precomputes the receptor `init_conv` once per pocket, eliminates all `BatchNorm3d` and `torch.cat` passes in `Dense13` (exact `MAE = 0.000000` to GNINA v1.3.3), and runs double-buffered C++17 OpenMP PDBQT parsing.

### `--mode accurate` (High-Accuracy Docking & Pose Prediction, v0.5)
- **Stage 0 — Physiological pH 7.4 Ligand Protonation (`unidock_gnina/ligand_prep.py`):** First-class `--smiles-file` / `--smiles` CLI & Python API (`dock_and_score(..., smiles=...)`) with automatic pH 7.4 protonation (`dimorphite_dl` when installed, with a fast zero-dependency RDKit SMARTS pKa fallback). Critical for aminergic GPCRs and charged binding pockets (e.g., `3RZE` HRH1+doxepin improves from `4.09 Å` neutral → `0.55 Å` at pH 7.4; **8/8 = 100% `< 2.0 Å`, `0.79 Å` median RMSD** across 8 independent GPCR crystal complexes).
- **Stage 1 — `AccurateVinaCUDA` (`unidock_gnina/csrc/accurate_vina_cuda.cu`):** `LBFGS_M = 8`, DOF-adaptive search depth (`48 + 4·n_rot`), concerted multi-torsion crankshaft moves, and `512 / 768 / 1024` chains × 2 seeds. Uses 2-stream `XXS ‖ S` high-occupancy `fastbatch` kernels (`bs=512`, direct `exp2f`, 0 register spills, **8-octant spatial mid-run pruning** + smart `pol_start=6`) for batches and 32-thread warp-cooperative MC for single ligands.
- **Stage 2 — GPU-Native Pooled Clustering:** 64-thread GPU RMSD deduplication with exact heavy-atom centroids and `Vina ≤ 0` clash filtering.
- **Stage 3 — Orthogonal Consensus Scoring + Triton 3.1 Mega-Kernels (`unidock_gnina/triton_accurate_mega.py`, `unidock_gnina/genscore_scorer.py`):** Parameter-free within-ligand ranking `z(GNINA 3-CNN) + z(GenScore GT_ft_0.5) + 0.5·z(-Vina)` using strictly blind box-based pocket graphs, accelerated by three Triton 3.1 SRAM mega-kernels (fused `Dense13` bottleneck+ReLU+MaxPool3d, fused GenScore MDN head `24.1×`, fused AABB pose scorer `30.7×`) async CPU graph construction overlapped behind GPU MC, and a **two-tier exact GNINA 3-CNN cascade** (`s1` + GenScore + Vina on all modes → `TritonDualDense13` `s2a+s2b` on Top-24, `2.86×` faster Stage-3 scoring → **88.6 mol/s** on 1× B200, `+50%` over v0.4).
- **Stage 4 — GPU Differentiable Torsion-Tree Polish (`unidock_gnina/torsion_refiner.py`):** 50-step fused CUDA cosine-Adam polish in Lie-algebra torsion-tree space minimizing `-E_GenScore_smooth + 2.0·E_Vina + PB_steric_wall(0.80)`, preserving covalent geometry (`98.8%` PoseBusters-valid).

---

## Installation

### Prerequisites
- Linux with NVIDIA GPU + CUDA Toolkit (`nvcc` on `PATH` or in `/usr/local/cuda*/bin/nvcc`, or set `NVCC`)
- `g++` with OpenMP (for the C++17 OpenMP PDBQT torsion-tree parser)
- Python 3.10+, PyTorch 2.1+ (CUDA), NumPy
- For `--mode accurate`: **RDKit** (`pip install rdkit` or conda) and **Triton** (`pip install triton`, recommended for full speed)
- *(Optional, only for legacy `--mode 2x`/`1x`/`fast` or `vinardo`/`ad4` scoring)*: **[Uni-Dock](https://github.com/dptech-corp/Uni-Dock)** (`conda install -c conda-forge unidock`)

```bash
pip install git+https://github.com/YerevaNN/unidock-gnina-fast.git
# Or editable install from a local clone:
git clone https://github.com/YerevaNN/unidock-gnina-fast.git
cd unidock-gnina-fast
pip install -e .
```

On first run, official GNINA v1.3.3 models (and GenScore `GT_ft_0.5` checkpoints when using `--mode accurate`) are downloaded automatically into `~/.cache/unidock_gnina_fast/models/`, and CUDA/C++ kernels are compiled once for your GPU architecture (`sm_80`/`sm_86`/`sm_89`/`sm_90`). For offline HPC nodes, pass `--models-dir` / `--genscore-models-dir` (or set `GNINA_MODELS_DIR`).

---

## Quickstart

### Fast Virtual Screening (`--mode hyper`)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-dir ligands_pdbqt/ \
  --autobox-ligand ref_ligand.sdf \
  --mode hyper \
  --out scores_hyper.csv
```

### High-Accuracy Docking & Pose Prediction (`--mode accurate`)
```bash
unidock-gnina \
  --receptor receptor.pdbqt \
  --ligand-dir ligands_pdbqt/ \
  --autobox-ligand ref_ligand.sdf \
  --mode accurate \
  --save-poses-dir top_poses/ \
  --out scores_accurate.csv
```

> Add `--save-poses-dir top_poses/` in either mode to export the top-1 ranked pose PDBQT per ligand. Additional optional presets remain available: `--mode hyper-1x` (1-seed ultra-fast screen), `--mode turbo` (unpruned `24³` CNN), and legacy Uni-Dock `--mode 2x`/`1x`/`fast`.

### Python API
```python
from unidock_gnina import dock_and_score

summary = dock_and_score(
    receptor_path="receptor.pdbqt",
    ligand_paths=["lig_000.pdbqt", "lig_001.pdbqt"],
    center=(26.413, 11.282, 27.238),
    size=(22.0, 22.0, 22.0),
    mode="accurate",  # or "hyper"
    out_path="scores.csv",
)
print(f"Throughput: {summary['mol_per_s']:.2f} mol/s")
```

---

## Credits & Citations

If you use `unidock-gnina-fast` in your research, **please cite GNINA, GenScore, AutoDock Vina, Smina, and Uni-Dock**:

- **GNINA:** McNutt, A. T., Francoeur, P., Aggarwal, R., Masuda, T., Meli, R., Ragoza, M., Sunseri, J., & Koes, D. R. (2021). *GNINA 1.0: molecular docking with deep learning.* Journal of Cheminformatics, 13(1), 43. https://github.com/gnina/gnina
- **GenScore:** Shen, C., Zhang, X., Hsieh, C.-Y., Deng, Y., Wang, D., Xu, L., Wu, J., Li, D., Kang, Y., Hou, T., & Pan, P. (2023). *A generalized protein–ligand scoring framework with balanced scoring, docking, ranking and screening powers.* Chemical Science, 14, 8129–8146. https://github.com/sc8668/GenScore
- **Uni-Dock:** Yu, Y., Cai, C., Wang, J., Bo, Z., Zhu, Z., & Zheng, H. (2023). *Uni-Dock: GPU-Accelerated Docking Enables Ultralarge Virtual Screening.* Journal of Chemical Theory and Computation, 19(11), 3336–3345. https://github.com/dptech-corp/Uni-Dock
- **Smina:** Koes, D. R., Baumgartner, M. P., & Camacho, C. J. (2013). *Lessons learned in empirical scoring with smina from the CSAR 2011 benchmarking exercise.* Journal of Chemical Information and Modeling, 53(8), 1893–1904.
- **AutoDock Vina:** Trott, O., & Olson, A. J. (2010). *AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading.* Journal of Computational Chemistry, 31(2), 455–461.

## License

Licensed under the **PolyForm Noncommercial License 1.0.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)) — free for academic, personal, and non-profit research use; commercial use requires a paid commercial license from YerevaNN (https://yerevann.com). *(Releases prior to this license change remain available under their original Apache License 2.0 terms.)*
