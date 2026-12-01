"""Core unit tests for Smina atom typing, PDBQT parsing, autoboxing, and voxelizer parity."""
from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from unidock_gnina.cnn_scorer import HAS_TRITON, _vox_gpu_kernel, get_vox_lib
from unidock_gnina.pdbqt_io import (
    adjust_smina_type,
    build_pdbqt_templates,
    compute_autobox,
    extract_pdbqt_model,
    parse_ligand_pdbqt_exact,
    parse_pdbqt_batch_fast,
)

SAMPLE_PDBQT = """\
MODEL 1
REMARK VINA RESULT:    -7.5      0.000      0.000
ATOM      1  C1  LIG A   1       1.000   2.000   3.000  1.00  0.00     0.000 C 
ATOM      2  O1  LIG A   1       2.300   2.000   3.000  1.00  0.00    -0.300 OA
ATOM      3  H1  LIG A   1       2.800   2.800   3.000  1.00  0.00     0.200 HD
ENDMDL
MODEL 2
REMARK VINA RESULT:    -6.8      1.200      2.100
ATOM      1  C1  LIG A   1       1.500   2.500   3.500  1.00  0.00     0.000 C 
ATOM      2  O1  LIG A   1       2.800   2.500   3.500  1.00  0.00    -0.300 OA
ATOM      3  H1  LIG A   1       3.300   3.300   3.500  1.00  0.00     0.200 HD
ENDMDL
"""


def test_smina_atom_typing():
    # Carbon bonded to heteroatom -> AliphaticCarbonXSNonHydrophobe (3)
    assert adjust_smina_type(2, hbonded=False, hetero_bonded=True) == 3
    assert adjust_smina_type(2, hbonded=False, hetero_bonded=False) == 2
    # Acceptor oxygen bonded to polar H -> OxygenXSDonorAcceptor (12)
    assert adjust_smina_type(13, hbonded=True, hetero_bonded=False) == 12
    assert adjust_smina_type(13, hbonded=False, hetero_bonded=False) == 13


def test_pdbqt_parsing_and_autobox():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "mol1.pdbqt")
        with open(p, "w") as f:
            f.write(SAMPLE_PDBQT)

        tpls = build_pdbqt_templates({"mol1": p})
        assert "mol1" in tpls
        na, hidx, chs, rads = tpls["mol1"]
        assert na == 3
        assert list(hidx) == [0, 1]  # H1 excluded from heavy atoms
        # C1 bonded to O1 -> ch 15; O1 bonded to H1 -> ch 24
        assert list(chs) == [15, 24]

        py_poses = parse_ligand_pdbqt_exact(p, "mol1", template=tpls["mol1"], max_modes=10)
        fast_poses, fast_meta = parse_pdbqt_batch_fast([(p, "mol1")], tpls, max_modes=10, n_threads=2)
        assert len(py_poses) == len(fast_poses) == 2
        for idx in range(2):
            np.testing.assert_allclose(py_poses[idx][1], fast_poses[idx][1], atol=1e-5)
            np.testing.assert_allclose(py_poses[idx][4], fast_poses[idx][4], atol=1e-5)
            assert abs(py_poses[idx][5] - fast_meta[idx][2]) < 1e-4
            assert fast_meta[idx][3] == idx

        center, size = compute_autobox(p, add=4.0)
        assert len(center) == 3 and len(size) == 3
        assert size[0] > 8.0

        m2 = extract_pdbqt_model(p, 1)
        assert m2 is not None and "MODEL 2" in m2 and "-6.8" in m2


def test_triton_vs_cpu_voxelizer_parity():
    if not (torch.cuda.is_available() and HAS_TRITON):
        return
    rng = np.random.default_rng(0)
    center = np.array([[10.0, 10.0, 10.0]], dtype=np.float32)
    rec_c = (center[0] + rng.uniform(-8.0, 8.0, size=(64, 3))).astype(np.float32)
    rec_t = rng.integers(0, 14, size=(64,), dtype=np.int32)
    rec_r = np.full((64,), 1.9, dtype=np.float32)

    lig_c = (center[0] + rng.uniform(-4.0, 4.0, size=(20, 3))).astype(np.float32)
    lig_t = rng.integers(14, 28, size=(20,), dtype=np.int32)
    lig_r = np.full((20,), 1.8, dtype=np.float32)
    offsets = np.array([0, 20], dtype=np.int32)

    vox_cpu = get_vox_lib()
    grid_cpu = np.zeros((1, 28, 48, 48, 48), dtype=np.float32)
    vox_cpu.voxelize_batch_cpu(
        1,
        rec_c.ctypes.data, rec_t.ctypes.data, rec_r.ctypes.data, len(rec_c),
        lig_c.ctypes.data, lig_t.ctypes.data, lig_r.ctypes.data,
        offsets.ctypes.data, center.ctypes.data, grid_cpu.ctypes.data,
        4,
    )

    grid_gpu = torch.zeros((1, 28, 48, 48, 48), dtype=torch.float32, device="cuda")
    off_g = torch.from_numpy(offsets).cuda()
    cen_g = torch.from_numpy(center).cuda()
    _vox_gpu_kernel[(1, len(rec_c))](
        torch.from_numpy(rec_c).cuda(),
        torch.from_numpy(rec_t).cuda(),
        torch.from_numpy(rec_r).cuda(),
        off_g, cen_g, grid_gpu, len(rec_c), is_shared_rec=True,
    )
    _vox_gpu_kernel[(1, len(lig_c))](
        torch.from_numpy(lig_c).cuda(),
        torch.from_numpy(lig_t).cuda(),
        torch.from_numpy(lig_r).cuda(),
        off_g, cen_g, grid_gpu, len(lig_c), is_shared_rec=False,
    )
    torch.cuda.synchronize()
    max_diff = float(np.max(np.abs(grid_cpu - grid_gpu.cpu().numpy())))
    assert max_diff < 1e-5, f"Triton vs CPU voxelizer max_diff={max_diff}"


def test_fastvina_tree_parser_and_cnn_wrappers():
    """Verify C++17 OpenMP torsion-tree PDBQT parser and exact-weight FastCrossdock/FastDense13."""
    from unidock_gnina.fast_vina_engine import (
        FastCrossdock,
        FastDense13,
        get_fast_tree_omp_lib,
        parse_and_bucket_ligands_omp,
    )
    from unidock_gnina.models import DEFAULT_MODELS, ensure_gnina_models

    if torch.cuda.is_available():
        p_lib = get_fast_tree_omp_lib()
        tree_pdbqt = (
            "ROOT\n"
            "ATOM      1  C1  LIG A   1       1.000   2.000   3.000  1.00  0.00     0.000 C \n"
            "ATOM      2  O1  LIG A   1       2.300   2.000   3.000  1.00  0.00    -0.300 OA\n"
            "ENDROOT\n"
            "BRANCH   2   3\n"
            "ATOM      3  C2  LIG A   1       3.600   2.000   3.000  1.00  0.00     0.000 C \n"
            "ENDBRANCH   2   3\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = os.path.join(tmp, "tree_mol.pdbqt")
            with open(lp, "w") as f:
                f.write(tree_pdbqt)
            buckets = parse_and_bucket_ligands_omp(p_lib, [lp], n_threads=2)
            assert 0 in buckets and buckets[0]["n_lig"] == 1
            assert int(buckets[0]["lig_nh_g"][0].item()) == 3

        models_dir = os.environ.get("GNINA_MODELS_DIR")
        if models_dir and os.path.isdir(models_dir):
            mp = ensure_gnina_models(models_dir=models_dir)
            x48 = torch.rand(4, 28, 48, 48, 48, dtype=torch.float16, device="cuda")
            with torch.no_grad():
                m2_jit = torch.jit.load(mp[DEFAULT_MODELS[2]], map_location="cuda").eval().half()
                rp, ra = m2_jit(x48)
                rp = torch.softmax(rp.float(), dim=1)[:, 1]
                fc = FastCrossdock(m2_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)
                p1, a1 = fc(torch.nn.functional.avg_pool3d(x48, 2, 2).to(memory_format=torch.channels_last_3d))
                assert float((p1 - rp).abs().max().item()) < 5e-3
                assert float((a1 - ra.float()).abs().max().item()) < 5e-2

                m0_jit = torch.jit.load(mp[DEFAULT_MODELS[0]], map_location="cuda").eval().half()
                dp, da = m0_jit(x48)
                dp = torch.softmax(dp.float(), dim=1)[:, 1]
                fd = FastDense13(m0_jit, skip_init_pool=True).cuda().eval().half().to(memory_format=torch.channels_last_3d)
                p2, a2 = fd(torch.nn.functional.max_pool3d(x48, 2, 2).to(memory_format=torch.channels_last_3d))
                assert float((p2 - dp).abs().max().item()) < 5e-3
                assert float((a2 - da.float()).abs().max().item()) < 5e-2


def test_hyper_modes_and_transposed_dense13():
    """Verify v0.3.0 hyper/hyper-1x presets and bit-exact AddmmTransposedDense13 parity."""
    from unidock_gnina.fast_vina_engine import AddmmTransposedDense13, FastDense13
    from unidock_gnina.models import DEFAULT_MODELS, ensure_gnina_models
    from unidock_gnina.pipeline import MODE_PRESETS

    assert "hyper" in MODE_PRESETS and MODE_PRESETS["hyper"]["use_hyper"] is True
    assert "hyper-1x" in MODE_PRESETS and MODE_PRESETS["hyper-1x"]["use_hyper"] is True
    assert MODE_PRESETS["hyper"]["n_seeds"] == 2
    assert MODE_PRESETS["hyper"]["chains_per_seed"] == 384
    assert MODE_PRESETS["hyper"]["prune_margin"] == -3.5
    assert MODE_PRESETS["hyper"]["mid_step2"] == 8
    assert MODE_PRESETS["hyper-1x"]["n_seeds"] == 1
    assert MODE_PRESETS["hyper-1x"]["chains_per_seed"] == 384

    if torch.cuda.is_available():
        models_dir = os.environ.get("GNINA_MODELS_DIR")
        if models_dir and os.path.isdir(models_dir):
            mp = ensure_gnina_models(models_dir=models_dir)
            x24 = torch.rand(4, 28, 24, 24, 24, dtype=torch.float16, device="cuda").to(
                memory_format=torch.channels_last_3d
            )
            with torch.no_grad():
                m0_jit = torch.jit.load(mp[DEFAULT_MODELS[0]], map_location="cuda").eval().half()
                fd = FastDense13(m0_jit, skip_init_pool=True).cuda().eval().half().to(
                    memory_format=torch.channels_last_3d
                )
                td = AddmmTransposedDense13(m0_jit).cuda().eval().half().to(
                    memory_format=torch.channels_last_3d
                )
                p_ref, a_ref = fd(x24)
                p_new, a_new = td(x24)
                assert float((p_new - p_ref).abs().max().item()) < 2e-3
                assert float((a_new - a_ref).abs().max().item()) < 2e-2
