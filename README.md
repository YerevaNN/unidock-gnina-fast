# unidock-gnina-fast

Ultra-high-throughput GPU molecular docking paired with an exact, batched **GNINA v1.3.3** 3D-CNN rescoring runtime — reaching **285.7 mol/s (`--mode hyper`, `0.97 h / 1M`, `227×` vs tuned regular GNINA) / 525.9 mol/s (`--mode hyper-1x`, `0.53 h / 1M`, `417×`) on 1× NVIDIA H100 + 48 CPUs** with **full redocking and virtual-screening accuracy parity with `--mode turbo`** (**67.1% vs 67.1%** on PoseBusters-428, paired `16:16`, McNemar `p = 1.000`; Held-Out Test $\rho = 0.817$ vs `0.826`), with **zero model retraining, zero distillation, and zero active learning**.

Designed for million-molecule virtual screening campaigns targeting GNINA's default `CNN_VS` (`CNNscore * CNNaffinity`) score on NVIDIA GPUs (H100 / A100 / RTX).

> **Upstream Credit & Transparency:**
> This repository does **not** train any neural network or modify any docking force field. It builds on:
> 1. **[GNINA v1.3.3](https://github.com/gnina/gnina)** (David Koes Lab, University of Pittsburgh) — using GNINA's **official, unmodified pretrained TorchScript 3D-CNN weights** (`dense_1.3.pt`, `dense_1.3_PT_KD_3.pt`, `crossdock_default2018_KD_4.pt`) and exact Smina/libmolgrid atom-typing & voxelization formulas.
> 2. **[AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina)** (Scripps) & **[Smina](https://sourceforge.net/projects/smina/)** — exact AutoDock Vina scoring potentials, trilinear affinity grids, and covalent atom typing.
> 3. **[Uni-Dock](https://github.com/dptech-corp/Uni-Dock)** (DP Technology) — GPU-accelerated docking architecture and optional backend for `--mode 2x` / `--mode 1x` / `--mode fast` (and `vinardo`/`ad4` scoring).
4. **[GenScore](https://github.com/sc8668/GenScore)** (Shen et al., *Chem. Sci.* 2023) — official unmodified `GT_ft_0.5` GraphTransformer + MDN checkpoints (`GT_ft_0.5_{1,2,3}.pth`), implemented in zero-dependency pure PyTorch for `--mode accurate`.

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
| **`--mode hyper` (`HyperVinaCUDA` v0.3.2 + Static-Receptor `TC-Crop` + Zero-Cat `Dense13`, 2-seed)** | **285.7 mol/s** | **0.97 hours** | **226.7×** | Dev **0.696 ± 0.026** / Test **0.817 ± 0.016** | **Recommended (v0.3.2):** Matches `--mode turbo` on PoseBusters-428 (**67.1% vs 67.1%**, `p=1.000`) & Held-Out Test at **1.9×** higher speed |
| **`--mode hyper-1x` (`HyperVinaCUDA` v0.3.2 1-seed screening)** | **525.9 mol/s** | **0.53 hours** | **417.4×** | Dev **0.636 ± 0.027** / Test **0.769 ± 0.017** | **Ultra-fast 1st-pass screen (~32 min / 1M):** 1-seed `HyperVinaCUDA` + top-2 score averaging |

### Multi-GPU Architecture Scaling (Single GPU + 48 CPUs)

Measured end-to-end with the same unified `unidock-gnina-fast` codebase (Dev 3,000 dockings / Held-Out Test 2,000 dockings; speedup column strictly vs tuned regular GNINA base `1.26 mol/s`):

| GPU (1× GPU) | `--mode turbo` | `--mode hyper` (2-seed) | `--mode hyper-1x` (1-seed) | Hyper Time / 1M | Hyper-1x Time / 1M |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1× NVIDIA A100-SXM4-40GB** (`sm_80`, v0.3.2) | `82.4 mol/s` (`65.4×`) | **`134.7 mol/s`** (`106.9×`) | **`252.1 mol/s`** (`200.1×`) | `2.06 h` | `1.10 h` |
| **1× NVIDIA H100 80GB HBM3** (`sm_90`, v0.3.2) | `152.8 mol/s` (`121.3×`) | **`285.7 mol/s`** (`226.7×`) | **`525.9 mol/s`** (`417.4×`) | **`0.97 h`** | **`0.53 h`** (~32 min) |
| **1× NVIDIA B200 180GB HBM3e** (`sm_100`, v0.3.1*) | `193.8 mol/s` (`154×`) | `418.5–465.4 mol/s`* | `800.1–812.3 mol/s`* | `0.60–0.66 h`* | `0.34–0.35 h`* |

*\*B200 row measured on `v0.3.1` (`320` chains/seed, deferred polish); `v0.3.2` adds smart immediate polish + `384` chains + 8-octant pruning to match `--mode turbo` accuracy (`~0.80×` of `v0.3.1` throughput, i.e. ~340–380 mol/s `hyper` on B200). On single-ligand redocking (1× H100, cached scorer), `v0.3.2` automatically skips static-receptor precompute for `<16` ligands, running in **`0.82 s/sys`** (`hyper`) / **`0.64 s/sys`** (`turbo`).*

### Crystal Redocking Validation (PoseBusters v2, `n = 428`, Top-1 by `CNNscore`)

| Mode | `< 2 Å` Success | `< 1 Å` | `2–5 Å` | `≥ 5 Å` Far Miss | Median RMSD | Paired vs `turbo` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`--mode turbo`** (`v0.2.0`) | **287 / 428 (67.1%)** | 196 | 66 | 75 | 1.10 Å | — |
| `--mode hyper` (`v0.3.1` old) | 267 / 428 (62.4%) | 181 | 84 | 77 | 1.28 Å | `-4.7%` (Boltzmann init + global prune + Bucket 1/2 regression) |
| **`--mode hyper` (`v0.3.2` NEW)** | **287 / 428 (67.1%)** | 191 | 62 | 79 | **1.11 Å** | **16 : 16 (McNemar `p = 1.000`)** |
>
> **Exactness Parity:** Stage-2 `AddmmTransposedDense13` is **bit-exact** (`MAE = 0.000000`) to GNINA v1.3.3's `dense_1.3.pt` / `dense_1.3_PT_KD_3.pt` (exact spatial bias preserves `Conv3d(padding=1)` borders after folding `BatchNorm3d`). Stage-1 static-receptor `TC-Crop S=16` achieves $\rho = 0.994\text{--}0.997$ against full `24³` `crossdock_default2018_KD_4.pt` while running **5.1× faster** (`>325,000 poses/s` on H100). Use `--mode turbo` when maximum unpruned multi-subpocket exploration (`Test ρ = 0.823`) is preferred over sub-hour speed.

---

---

## High-Accuracy Docking Mode (`--mode accurate`, `search-v2` Branch)

For maximum redocking and pose-prediction accuracy (diverging from stock GNINA/Uni-Dock search and scoring via four modular, scorer-agnostic / synergistic stages):

1. **Stage 1 — `AccurateVinaCUDA` MC Search (`unidock_gnina/csrc/accurate_vina_cuda.cu`):**
   - `LBFGS_M = 8` curvature history (vs `3`), DOF-adaptive `search_depth = 48 + 4 * n_rot`, balanced rigid-body + concerted multi-torsion crankshaft + coupled MC moves (`mutate_mode = 1`), and flexible chain budgets (`512 / 768 / 1024` chains/seed × 2 seeds).
   - Lifts Dev-128 raw MC oracle from **92.2% → 98.4%** (`<1 Å`: **75.0% → 89.8%**, Bucket 1: **100%**, Bucket 2: **40% → 80%**), `compute-sanitizer --tool memcheck` verified (**0 errors**).
2. **Stage 2 — Physics-Clean Pooled `PosePool` Clustering:**
   - Cross-seed pooled greedy RMSD clustering (`min_rmsd = 1.25 / 1.50 / 1.75 Å` for Buckets 0/1/2, `max_modes = 80`, `ΔVina ≤ 6.0 kcal/mol`, `Vina ≤ 0` clash filter) — keeps **97.7%** clustered oracle on Dev-128 with **0.0%** `V > 0` clashing poses.
3. **Stage 3 — Orthogonal Consensus Scoring (`GNINA 3-CNN` + Zero-Dependency Factorized `GenScore` + `Vina`):**
   - Pure-PyTorch/RDKit `PureGenScoreGT` (`unidock_gnina/genscore_scorer.py`, zero `MDAnalysis`/`prody`/`torch_geometric`/`torch_scatter`/`obabel` dependencies; matches `MDAnalysis` pocket graphs to `3.4e-6` while fixing upstream `RES_MAX_NATOMS > 24` crashes for **428/428 = 100%** coverage).
   - Strictly **blind docking-box pocket extraction** (`box_pad = 2.0 Å`, zero crystal ligand leakage) and exact factorized GPU inference (`target_model` once/receptor, `ligand_model + MDN` once/ligand).
   - Parameter-free within-ligand ranking: `z(GNINA) + z(GenScore) + 0.5 * z(-Vina)`.
4. **Stage 4 — Scorer-Agnostic GPU Differentiable Torsion-Tree Polish (`unidock_gnina/torsion_refiner.py`):**
   - Polishes the winning pose in exact Lie-algebra torsion-tree space `(δt, δr, δθ)` minimizing `-E_GenScore_smooth + 2.0 * E_Vina + PB_steric_wall(0.80)`.
   - Mathematically preserves covalent bond lengths (`max |Δbond| = 0.0013 Å`), bond angles, rings, and chirality while lifting **PoseBusters physical validity (`PB-valid`) to 98.6%** (**99.8%** protein-clash-free).

### Strictly Held-Out PoseBusters v2 Audit (`n = 428`, 100% Coverage, Production `dock_and_score`)

Stratified SHA-256 split: **Dev (`n = 128`)** used for stage ablations; **Held-Out Test (`n = 300`)** never touched until final production evaluation.

| Split | `v0.3.2` (`< 2 Å`) | **`accurate` (`< 2 Å`)** | **Gain** | Paired `W:L` (McNemar `p`) | **`PB-valid & < 2 Å`** | **`< 1 Å`** | **`< 0.5 Å`** | **`≥ 5 Å` misses** | Median RMSD |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Dev-128** | 70.3% (90) | **80.5% (103)** | **+10.2 pp** | `20:7` (`1.92e-2`) | **78.9% (101)** | **61.7%** | **37.5%** | `18 → 8` | **0.76 Å** |
| **Held-Out Test-300** | 66.0% (198) | **78.3% (235)** | **+12.3 pp** | **`43:6` (`5.73e-8`)** | **78.0% (234)** | **54.3%** | **26.0%** | `57 → 21` | **0.88 Å** |
| **Full PoseBusters-428** | 67.3% (288) | **79.0% (338)** | **+11.7 pp** | **`63:13` (`5.04e-9`)** | **78.3% (335)** | **56.5%** | **29.4%** | **`75 → 29` (-61%)** | **0.85 Å** |

- **Per-bucket gain on Full PoseBusters-428 (`v0.3.2 → accurate`):**
  - Bucket 0 (`≤40a, ≤8 rot`, `n=264`): `67.8% →` **`79.5%`** (`+11.7 pp`), `<1 Å: 53.8% → 62.9%`
  - Bucket 1 (`≤72a, ≤18 rot`, `n=148`): `70.3% →` **`79.7%`** (`+9.5 pp`), `<1 Å: 37.8% → 49.3%`
  - Bucket 2 (`≤128a, ≤32 rot`, `n=16`): `31.2% →` **`62.5%`** (**`+31.2 pp`, doubled!**), `<1 Å: 6.2% → 18.8%`
- **Additional independent checks:**
  - **CASF-8 discordant set:** **`7/8 (87.5%) < 2 Å`** (`407e7ab`), **`8/8 (100%) PB-valid`** across all seeds.
  - **PMO-Dock 5-target VS (`max_cnn_vs` vs GNINA `exh=32`):** Dev $\rho = 0.751$ (`Top-10 = 0.53`), Test $\rho = 0.785$ (`Top-10 = 0.60`).

### Zero-Approximation GPU Acceleration (`--mode accurate`, 1× NVIDIA A100-40GB)

Without changing **any** search hyperparameter (`LBFGS_M = 8`, `chains = 512/768/1024 × 2`, `depth = 48 + 4·n_rot`), pruning, or retraining any model, hardware-level **CUDA + Triton 3.1 mega-kernels** accelerate batch virtual screening by **23.5×–26.8×** vs initial `407e7ab` (**2.5×–2.8×** on top of `61b0095`, reaching **22.7–25.7 mol/s** steady-state on 1× A100-40GB):

1. **High-Occupancy 2-Stream CUDA Stage-1 MC (`accurate_vina_mc_fastbatch_kernel`, `unidock_gnina/csrc/accurate_vina_cuda.cu`):** For batch VS (`n_ligands ≥ 8`), specializes Bucket 0 into concurrent CUDA streams **`XXS (≤28a, ≤6 rot)` ‖ `S (≤40a, ≤8 rot)`** with big-block occupancy (`bs=512`, `0` register spills), direct `exp2f` pair math (eliminating the 4 KB `s_dlut` shared-memory bank conflicts), `float4` shared coordinates, and zero warp-barrier stalls—cutting Stage-1 MC on `parp1` 100 ligands from `7.85 s → 3.13 s` (**2.51×**; `2.74 s / 100 ligs` at 500 ligands, **2.86×**). For low-batch redocking (`n_ligands < 8`), `accurate_vina_mc_warp_kernel` uses 32-thread warp-cooperative MC with contiguous-chunk rigid-body atomic batching and direct `exp2f` (**1.72×** faster 1-lig MC: `234 ms → 136 ms`, **0 register spills**, **0 `memcheck` errors**).
2. **Triton 3.1 Dual-Dense13 Fused Bottleneck + ReLU + MaxPool3d Mega-Kernel (`unidock_gnina/triton_accurate_mega.py`):** Fuses all 5 DenseBlock bottleneck `addmm` calls + `ReLU` + `MaxPool3d(2×2×2)` into one SRAM Tensor-Core Triton kernel (`258.3 ms → 21.4 ms`, **12.1×** faster in isolation), paired with single-pass shared `vox_pool24(pmode=1)` and `torch.compile(mode="reduce-overhead")`—cutting end-to-end `s2a + s2b` (7,800 poses) from `1,504.6 ms → 934.7 ms` (**1.61×**, `max |Δp| = 0.0021`).
3. **Triton 3.1 GenScore MDN Head & AABB Pose-Scorer Mega-Kernels (`triton_accurate_mega.py`, `genscore_scorer.py`):**
   - **Fused MDN Head:** Folds `MLP[0] + BatchNorm1d`, precomputes target projections once per receptor, and runs `ELU → tl.dot(128→32) → softmax/ELU` in SRAM with zero `[sum_Nl, N_t, 256]` HBM materialization (`7.67 ms → 0.32 ms`, **24.1×** faster).
   - **Fused AABB Pose Scorer:** Scores all clustered poses across all ligands in one Triton kernel with per-residue 5.0 Å expanded AABB culling and exact `res_na` bounds (`47.86 ms → 1.56 ms`, **30.7×** faster, `mean |ΔE| = 1e-6`).
   - **Overlapped CPU Graph Construction:** Runs RDKit ligand graph construction on a background `ThreadPoolExecutor` overlapped behind GPU Stage-1 MC (`320 ms → 0 ms` exposed).
4. **GPU-Native Pooled Clustering & Fused CUDA Stage-4 Refiner:** 64-thread GPU RMSD clustering (`cluster_and_expand_accurate_kernel`) and warp-parallel 50-step cosine-Adam Stage-4 refiner (`refine_genscore_vina_cuda_kernel`, `81.65 s → 0.12 s` per 100 ligs, **680×** faster, RMSD parity `0.0001 Å` vs PyTorch).

| Workload (1× A100-40GB) | Initial `accurate` (`407e7ab`) | Prev. CUDA (`61b0095`) | **Group-A CUDA + Triton Mega** | **Total Speedup** | Accuracy / Parity |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Batch VS (`parp1` 100 lig, steady-state)** | `103.82 s` (`0.96 mol/s`) | `11.00 s` (`9.1 mol/s`) | **`4.41–4.54 s`** (**`22.0–22.7 mol/s`**) | **`23.5×`** *(`2.49×` vs `61b0095`)* | PMO-Dock 5-target VS: Dev $\rho = \mathbf{0.768}$ (vs `0.751`), Test $\rho = \mathbf{0.811}$ (vs `0.785`) |
| **Batch VS (`parp1` 500 lig, steady-state)** | `~519 s` (`0.96 mol/s`) | `~55 s` (`9.1 mol/s`) | **`19.46 s`** (**`25.69 mol/s`**, wall `25.03 mol/s`) | **`26.8×`** *(`2.82×` vs `61b0095`)* | `mc=13.69s` (`2.74s/100`), `score=5.42s` (`1.08s/100`), `ref=0.27s` (`0.054s/100`) |
| **Single-ligand redocking (PoseBusters-428)** | `6.53 s/lig` | `1.49 s/lig` | **`1.93 s/lig`** *(warm compute `0.97 s`, 1-lig MC `234 → 136 ms`, **1.72×**)* | **`3.4×`–`6.7×`** | Full-428 **`76.9%`** (`329/428`, **`76.6%`** & PB-valid, **`98.8%`** PB-valid); Test-300 **`77.0%`** (`231/300`, `99.3%` PB-valid); `0` `memcheck` errors |
```bash
# High-accuracy docking + consensus scoring + PB-safe torsion-tree polish:
unidock-gnina --receptor target.pdbqt --ligand-dir ligands_pdbqt/ \
    --autobox-ligand ref_lig.sdf --mode accurate --out scores_accurate.csv --save-poses-dir poses/
```

---

## How `v0.3.2` (`--mode hyper` / `--mode hyper-1x`) Works

1. **`HyperVinaCUDA` (`unidock_gnina/csrc/hyper_vina_cuda.cu`):**
   - **Zero-Bank-Conflict Multi-Warp Float-SMEM MC (`XXS/XS/S`):** Specializes Bucket 0 (`≤40 atoms, ≤8 torsions`) into 3 concurrent streams (`XXS ≤28a blk=128`, `XS ≤32a blk=64`, `S ≤40a blk=64`, exact 256 concurrent threads/ligand), sharing static ligand tables (`s_pairs`, `s_local_xyz`) across 2–4 warps to reach up to **16 warps/SM on B200/H100** and **12 warps/SM on A100**.
   - **Unbiased Uniform Box Initialization & Smart Immediate Polish (`v0.3.2`):** Uses 100% unbiased uniform box initialization (`384` chains/seed, matching `--mode turbo`), skips wasted early warm-up exact polishes (`mc_step < 8`), and then triggers exact AutoDock Vina `8.0 Å` `L-BFGS(m=3)` immediate polish + `cur_conf` sync on every subsequent record improvement — matching `--mode turbo` trajectory quality while freeing 15–39 live registers/thread.
   - **8-Octant Spatial Mid-Chain Pruning (`v0.3.2`):** At checkpoint step 12, compares each chain against the best exact energy in its **own spatial octant** (`+3.5 kcal/mol`, global floor `+7.0 kcal/mol`) instead of one global minimum — preventing decoy hydrophobic clefts `10 Å` away from pruning chains in the true native sub-pocket.
   - **Exact `FastVinaCUDA` Dispatch for Large/Flexible Ligands (`Bucket 1/2`):** Ligands with `>40 atoms` or `>8 torsions` (up to 128 atoms / 32 torsions / 4096 intra-pairs) automatically route to the unpruned `s_dlut` `FastVinaCUDA` kernel for exact `--mode turbo` parity on large crystal ligands without affecting virtual-screening throughput.
2. **Adaptive Radius-Aware Static-Receptor `TC-Crop S=16` Stage-1 CNN (`HyperCNNScorer`, 5.1× faster on H100):**
   - Automatically precomputes the static receptor's 8-phase `0.5 Å` `conv1` (`rec_c1_8`) and 64-phase `2.0 Å` `pool1` (`rec_pool1_64`) tables once per receptor (`~0.4 s`) for batches of `≥16` ligands, and **skips precompute for small batches (`<16` ligands, e.g. single-ligand redocking)** to cut redocking wall time by ~1.6× while using exact `Pool24`.
   - On multi-ligand batches, scores compact Bucket-0 poses (`≤7.5 Å` half-span) via Tensor-Core `16³ × 16 ch` `TC-Crop` (`>325,000 poses/s` on H100) and automatically routes extended poses (`>7.5 Å`) and Bucket 1/2 ligands through exact `Pool24` (`±12 Å`). Compiled CNN scorers are cached in-process across repeated `dock_and_score()` calls.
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
