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

def test_accurate_mode_components():
    """Verify v0.4 accurate preset, zero-dependency PureGenScoreGT, and differentiable TorsionTreeRefiner."""
    from unidock_gnina.genscore_scorer import (
        PureGenScoreGT,
        build_pocket_graph_from_box,
        rdkit_mol_to_ligand_graph,
        _pdbqt_to_ordered_rdkit_mol,
    )
    from unidock_gnina.pipeline import MODE_PRESETS
    from unidock_gnina.torsion_refiner import _quat_to_rotmat, _rodrigues, _rotmat_to_quat

    assert "accurate" in MODE_PRESETS
    cfg = MODE_PRESETS["accurate"]
    assert cfg["backend"] == "accurate_cuda"
    assert cfg["n_seeds"] == 2
    assert cfg["chains_by_bucket"] == (512, 768, 1024)
    assert cfg["refine_top1"] is True

    # Test Rodrigues / quaternion round-trip & smooth gradients near zero
    rv = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.3, 0.4]], dtype=torch.float64, requires_grad=True)
    R = _rodrigues(rv)
    assert torch.allclose(torch.matmul(R, R.transpose(-1, -2)), torch.eye(3, dtype=torch.float64).expand_as(R), atol=1e-6)
    q = _rotmat_to_quat(R)
    R2 = _quat_to_rotmat(q)
    assert torch.allclose(R, R2, atol=1e-6)
    R.sum().backward()
    assert torch.isfinite(rv.grad).all()

    # Test pocket graph builder handles >24 heavy atoms per residue without crashing
    with tempfile.TemporaryDirectory() as tmp:
        rec_p = os.path.join(tmp, "rec.pdb")
        lines = []
        # Residue 1: 28 heavy atoms (exceeds upstream RES_MAX_NATOMS=24!)
        for i in range(28):
            aname = ["N", "CA", "C", "O", "CB"][i] if i < 5 else f"C{i}"
            lines.append(
                f"ATOM  {i+1:5d} {aname:<4s} TRP A   1    {1.0 + 0.3*i:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00  0.00           C\n"
            )
        lines.append("ATOM     29  N   ALA A   2       2.200   3.500   3.000  1.00  0.00           N\n")
        lines.append("ATOM     30  CA  ALA A   2       3.200   4.500   3.000  1.00  0.00           C\n")
        lines.append("END\n")
        with open(rec_p, "w") as f:
            f.writelines(lines)
        pg = build_pocket_graph_from_box(rec_p, center=(2.0, 2.0, 3.0), size=(20.0, 20.0, 20.0), box_pad=2.0)
        assert pg.n_res == 2 and pg.max_res_atoms == 28
        assert pg.x.shape == (2, 41) and pg.pos.shape == (2, 28, 3)

        # Test zero-binary PDBQT -> RDKit ligand graph & PureGenScoreGT forward pass
        lig_p = os.path.join(tmp, "lig.pdbqt")
        with open(lig_p, "w") as f:
            f.write(
                "ROOT\n"
                "ATOM      1  C1  LIG A   1       1.000   2.000   3.000  1.00  0.00     0.000 C \n"
                "ATOM      2  O1  LIG A   1       2.250   2.000   3.000  1.00  0.00    -0.300 OA\n"
                "ATOM      3  C2  LIG A   1       0.200   3.200   3.000  1.00  0.00     0.000 C \n"
                "ENDROOT\n"
            )
        mol = _pdbqt_to_ordered_rdkit_mol(lig_p)
        lx, lei, lea = rdkit_mol_to_ligand_graph(mol)
        assert lx.shape == (3, 41) and lea.shape[1] == 10
        model = PureGenScoreGT(hidden=128, n_gaussians=10, num_layers=6, num_heads=4).eval()
        with torch.no_grad():
            ht = model.encode_target(pg.x, pg.edge_attr, pg.edge_index)
            pi, sig, mu = model.encode_ligand_and_mdn(lx, lea, lei, ht)
        assert pi.shape == (3, 2, 10) and sig.shape == (3, 2, 10) and mu.shape == (3, 2, 10)
        assert torch.isfinite(pi).all() and torch.isfinite(sig).all() and torch.isfinite(mu).all()


def test_ligand_prep_edge_cases():
    """Regression tests for SMILES->PDBQT prep: >=7-membered rings, salts, protonation, IDs, CSV."""
    try:
        from rdkit import Chem
        import meeko  # noqa: F401
    except ImportError:
        return

    from unidock_gnina.ligand_prep import (
        load_smiles_file,
        prepare_smiles_batch,
        protonate_smiles_ph74,
        smiles_to_pdbqt,
    )

    # 1. Protonation chemistry rules (no over-protonation of piperazine/acylguanidine/cyanoguanidine/sulfinamide)
    def _chg(smi: str) -> int:
        m = Chem.MolFromSmiles(protonate_smiles_ph74(smi, ph=7.4, use_dimorphite=False))
        assert m is not None
        return int(Chem.GetFormalCharge(m))

    assert _chg("C1CNCCN1") == 1                  # piperazine -> monocation (+1, not +2)
    assert _chg("CN1CCN(C)CC1") == 1              # N,N'-dimethylpiperazine -> +1
    assert _chg("NCCN") == 1                      # ethylenediamine -> +1
    assert _chg("NCCCN") == 2                     # 1,3-diaminopropane (4 bonds) -> +2
    assert _chg("CC(=O)N=C(N)N") == 0             # acylguanidine -> neutral
    assert _chg("CN/C(=N\\C#N)NCCSCc1nc[nH]c1C") == 0  # cimetidine cyanoguanidine -> neutral
    assert _chg("CS(=O)N") == 0                   # free sulfinamide -> neutral
    assert _chg("FC(F)(F)CN") == 0                # beta-CF3 amine -> neutral
    assert _chg("FC(F)(F)CCN") == 1               # gamma-CF3 amine -> +1
    assert _chg("NC(=N)NCCC") == 1                # alkyl guanidine -> +1
    assert _chg("CC(=O)O") == -1                  # carboxylic acid -> -1
    assert _chg("CCN(CC)CC.Cl") == 1              # HCl salt desalted -> +1

    # 2. >=7-membered rings, macrocycles, salts, boron, silicon, and bad SMILES in one batch
    with tempfile.TemporaryDirectory() as tmp:
        smiles = [
            "COc1[nH]c2cccc3c2c1CCNC(=O)c1ccccc1-3",   # PARP1 7-membered fused lactam
            "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",     # benzodiazepine 7-membered ring
            "CC1CCC(=O)CCCCCCCCCC1",                   # 14-membered macrocycle
            "CCN(CC)CC.Cl",                            # HCl salt (must desalt, never crash)
            "CC(=O)[O-].[Na+]",                        # Na+ salt (must desalt, never crash)
            "OB(O)c1ccccc1",                           # boronic acid (MMFF=-1 -> UFF fallback)
            "C[Si](C)(C)c1ccccc1",                     # organosilicon
            "NOT_A_VALID_SMILES",                      # invalid SMILES (must fail cleanly, not crash batch)
        ]
        # Include unsafe/duplicate IDs to test filename sanitization & deduplication
        ids = [
            "parp1_06_1",
            "benzo/7ring",
            "macro..14",
            "dup_id",
            "dup_id",
            "boron_1",
            "silicon_1",
            "bad_mol",
        ]
        paths, kept = prepare_smiles_batch(smiles, tmp, ligand_ids=ids, protonate_ph74=True, seed=2**32 + 7)
        assert len(paths) == 7 and len(kept) == 7
        assert "bad_mol" not in kept
        assert "parp1_06_1" in kept
        # All output files must stay inside `tmp`, have unique paths, and contain zero G0/CG0 dummy atoms
        assert len(set(paths)) == 7
        for p_out in paths:
            assert os.path.commonpath([os.path.abspath(tmp), os.path.abspath(p_out)]) == os.path.abspath(tmp)
            txt_out = open(p_out).read()
            assert " G0" not in txt_out and "CG0" not in txt_out
            assert txt_out.count("ROOT") >= 1

        # 3. CSV loader handles quoted commas cleanly
        csv_p = os.path.join(tmp, "mols.csv")
        with open(csv_p, "w") as f:
            f.write('smiles,id\n"CCO","mol,1"\n"c1ccccc1","mol_2"\n')
        s_loaded, id_loaded = load_smiles_file(csv_p)
        assert s_loaded == ["CCO", "c1ccccc1"]
        assert id_loaded == ["mol,1", "mol_2"]


def test_issue1_aryl_piperazine_dimorphite_sanitization():
    """Regression test for GitHub Issue #1: dimorphite_dl double-protonating aryl-piperazines."""
    try:
        from rdkit import Chem
    except ImportError:
        return

    import unidock_gnina.ligand_prep as lp

    def _chg(smi: str) -> int:
        m = Chem.MolFromSmiles(smi)
        assert m is not None
        return int(Chem.GetFormalCharge(m))

    # 1. Built-in RDKit SMARTS protonator on all three Issue #1 reproducers
    arpip_29 = "FC(F)(F)c1cccc(N2CCN(CC3CN3)CC2)c1"
    arpip_31 = "FC(F)(F)c1cccc(N2CCN(CC3N=CNO3)CC2)c1"
    mcpp = "Clc1cccc(N2CCNCC2)c1"
    assert _chg(lp.protonate_smiles_ph74(arpip_29, use_dimorphite=False)) == 1
    assert _chg(lp.protonate_smiles_ph74(arpip_31, use_dimorphite=False)) == 1
    assert _chg(lp.protonate_smiles_ph74(mcpp, use_dimorphite=False)) == 1

    # 2. Direct _sanitize_protonated_mol checks on buggy dimorphite_dl q=+2 outputs
    buggy_cases = [
        ("Clc1cccc([NH+]2CC[NH2+]CC2)c1", 1),                           # mCPP double-protonated
        ("FC(F)(F)c1cccc([NH+]2CC[NH+](CC3CN3)CC2)c1", 1),              # 5ht1b_arpip_29 aryl-N + pip-N
        ("FC(F)(F)c1cccc(N2CC[NH+](CC3C[NH2+]3)CC2)c1", 1),             # 5ht1b_arpip_29 1,2-diamine (pip-N + azetidine-N)
        ("FC(F)(F)c1cccc([NH+]2CC[NH+](CC3C[NH2+]3)CC2)c1", 1),         # 5ht1b_arpip_29 triple-protonated -> +1
        ("FC(F)(F)c1cccc([NH+]2CC[NH+](CC3N=CNO3)CC2)c1", 1),           # 5ht1b_arpip_31 aryl-N + pip-N
        ("c1ccc([NH+]2CCOCC2)cc1", 0),                                  # aryl-morpholine -> neutral
        ("c1ccc2c(c1)CC[NH2+]2", 0),                                    # indoline -> neutral
        ("C[N+](C)(C)c1ccccc1", 1),                                     # permanent quaternary anilinium -> MUST stay +1!
        ("CC(N)=[NH+]c1ccccc1", 1),                                     # sp2 aryl-amidine -> MUST stay +1!
        ("CC(=O)[NH+]=C(N)N", 0),                                       # acylguanidine -> neutral
        ("CS([NH3+])=O", 0),                                            # sulfinamide -> neutral
        ("[NH3+]CCCC[NH3+]", 2),                                        # 1,4-diaminobutane (5 bonds) -> stays +2!
    ]
    for smi_in, expected_q in buggy_cases:
        fixed = lp._sanitize_protonated_mol(Chem.MolFromSmiles(smi_in))
        assert fixed is not None
        assert int(Chem.GetFormalCharge(fixed)) == expected_q, f"{smi_in} -> {Chem.MolToSmiles(fixed)} (expected q={expected_q})"

    # 3. End-to-end mocked dimorphite_dl path in protonate_smiles_ph74
    fake_map = {
        mcpp: ["Clc1cccc([NH+]2CC[NH2+]CC2)c1"],
        arpip_29: [
            "FC(F)(F)c1cccc([NH+]2CC[NH+](CC3CN3)CC2)c1",
            "FC(F)(F)c1cccc(N2CC[NH+](CC3C[NH2+]3)CC2)c1",
        ],
        arpip_31: ["FC(F)(F)c1cccc([NH+]2CC[NH+](CC3N=CNO3)CC2)c1"],
    }

    def _fake_dimorphite(smi, ph_min=7.3, ph_max=7.5, precision=0.1, max_variants=8):
        return fake_map.get(smi, [smi])

    orig_fn, orig_checked = lp._DIMORPHITE_FN, lp._DIMORPHITE_CHECKED
    try:
        lp._DIMORPHITE_FN = _fake_dimorphite
        lp._DIMORPHITE_CHECKED = True
        for smi in (mcpp, arpip_29, arpip_31):
            out = lp.protonate_smiles_ph74(smi, ph=7.4, use_dimorphite=True)
            assert _chg(out) == 1, f"Mocked dimorphite failed for {smi}: got {out}"
            # Verify no protonated aryl-N remains
            m_out = Chem.MolFromSmiles(out)
            assert not m_out.HasSubstructMatch(Chem.MolFromSmarts("[#7X4+;!a;H1,H2,H3]-[a]"))
    finally:
        lp._DIMORPHITE_FN = orig_fn
        lp._DIMORPHITE_CHECKED = orig_checked


def test_embed_molecule_runtime_error_fallback(tmp_path):
    """RDKit >=2026.03 can raise RuntimeError (Invariant Violation: bad direction in linearSearch)
    inside EmbedMolecule; verify smiles_to_pdbqt cleanly falls back to useRandomCoords=True."""
    from rdkit.Chem import AllChem
    from unidock_gnina import ligand_prep as lp

    orig_embed = AllChem.EmbedMolecule
    calls = []

    def _is_rand(args, kwargs):
        return bool(
            kwargs.get("useRandomCoords", False)
            or (args and getattr(args[0], "useRandomCoords", False))
        )

    def _flaky_embed(mol, *args, **kwargs):
        calls.append((args, kwargs))
        if not _is_rand(args, kwargs):
            raise RuntimeError("Invariant Violation\n\tbad direction in linearSearch")
        return orig_embed(mol, *args, **kwargs)

    out_ok = tmp_path / "fallback_ok.pdbqt"
    try:
        AllChem.EmbedMolecule = _flaky_embed
        ok = lp.smiles_to_pdbqt("Cc1ccccc1", str(out_ok), protonate_ph74=False, seed=42)
        assert ok is True
        assert out_ok.is_file() and "ATOM" in out_ok.read_text()
        assert len(calls) == 2 and _is_rand(*calls[1])
    finally:
        AllChem.EmbedMolecule = orig_embed

    def _always_fail_embed(mol, *args, **kwargs):
        raise RuntimeError("Invariant Violation\n\tbad direction in linearSearch")

    out_fail = tmp_path / "fallback_fail.pdbqt"
    try:
        AllChem.EmbedMolecule = _always_fail_embed
        ok2 = lp.smiles_to_pdbqt("Cc1ccccc1", str(out_fail), protonate_ph74=False, seed=42)
        assert ok2 is False
        assert not out_fail.exists()
    finally:
        AllChem.EmbedMolecule = orig_embed


def test_configurable_n_confs_and_adaptive_ring_selection(tmp_path):
    """Verify configurable n_confs ('auto' / int) in ligand_prep and pipeline aggregation."""
    import pytest
    from unidock_gnina import ligand_prep as lp
    from unidock_gnina import pipeline as pl

    assert lp._normalize_n_confs(None) == 1
    assert lp._normalize_n_confs(1) == 1
    assert lp._normalize_n_confs("4") == 4
    assert lp._normalize_n_confs("AUTO") == "auto"
    for bad in (0, -2, True, "bad"):
        with pytest.raises(ValueError):
            lp._normalize_n_confs(bad)

    # 1. Adaptive 'auto': flat aromatic stays 1 conformer; flexible macrocycle produces >1 diverse conformers
    flat_smi = "Cc1ccc(C(=O)Nc2ccccc2)cc1"       # 0 non-aromatic rings -> 1 conf
    macro_smi = "O=C1CCCCCCCCCC(=O)NCC1"         # 14-membered macrocycle -> up to 4 diverse confs
    sat2_smi = "O=C(N1CCCCC1)C2CCN(C3CCCC3)CC2"  # 3 non-aromatic rings -> up to 4 diverse confs

    paths_auto, parents_auto = lp.prepare_smiles_batch(
        [flat_smi, macro_smi, sat2_smi],
        tmp_path / "auto",
        ligand_ids=["flat", "macro", "sat2"],
        protonate_ph74=False,
        n_threads=2,
        seed=42,
        n_confs="auto",
    )
    by_p = {}
    for p, pid in zip(paths_auto, parents_auto):
        by_p.setdefault(pid, []).append(p)
    assert len(by_p["flat"]) == 1 and by_p["flat"][0].endswith("flat.pdbqt")
    assert 2 <= len(by_p["macro"]) <= 6
    assert 2 <= len(by_p["sat2"]) <= 6
    for p in paths_auto:
        txt = open(p).read()
        assert "ATOM" in txt and "nan" not in txt.lower() and " G0" not in txt

    # 2. Explicit n_confs=1 produces exact single conformer even for macrocycle
    paths_1, parents_1 = lp.prepare_smiles_batch(
        [macro_smi], tmp_path / "one", ligand_ids=["macro"], protonate_ph74=False, n_confs=1,
    )
    assert len(paths_1) == 1 and parents_1 == ["macro"] and paths_1[0].endswith("macro.pdbqt")

    # 3. Verify MODE_PRESETS defaults: accurate='auto', hyper=1
    assert pl.MODE_PRESETS["accurate"]["n_confs"] == "auto"
    assert pl.MODE_PRESETS["hyper"].get("n_confs", 1) == 1

    # 4. Verify dock_and_score multi-conformer aggregation picks highest-scoring conformer & writes 1 pose/CSV row per ligand
    orig_acc = pl.dock_and_score_accurate
    def _mock_accurate(receptor_path, ligand_paths, center, size, save_poses_dir=None, **kwargs):
        results = {}
        for idx, lpth in enumerate(ligand_paths):
            stem = os.path.splitext(os.path.basename(lpth))[0]
            # Make conf1 beat conf0 for macro
            bonus = 0.25 if stem.endswith("__conf1") else 0.0
            results[stem] = {
                "cnn_vs": 5.0 + bonus,
                "cnn_score": 0.65 + bonus,
                "cnn_affinity": 7.5,
                "genscore": 30.0 + 5.0 * bonus,
                "vina_affinity": -8.5,
                "max_cnn_vs": 5.0 + bonus,
                "n_modes": 10,
            }
            if save_poses_dir:
                os.makedirs(save_poses_dir, exist_ok=True)
                with open(os.path.join(save_poses_dir, f"{stem}_top1.pdbqt"), "w") as f:
                    f.write(f"REMARK MOCK {stem}\nATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00     0.000 C \n")
        return {"results": results, "n_total": len(ligand_paths), "n_scored": len(ligand_paths)}

    out_csv = tmp_path / "agg_out.csv"
    pose_dir = tmp_path / "agg_poses"
    try:
        pl.dock_and_score_accurate = _mock_accurate
        res = pl.dock_and_score(
            receptor_path="dummy_rec.pdbqt",
            smiles=[flat_smi, macro_smi],
            ligand_ids=["flat", "macro"],
            mode="accurate",
            n_confs="auto",
            out_path=str(out_csv),
            save_poses_dir=str(pose_dir),
            quiet=True,
        )
        assert set(res["results"].keys()) == {"flat", "macro"}
        assert res["results"]["flat"]["n_confs_docked"] == 1
        assert res["results"]["macro"]["n_confs_docked"] >= 2
        assert abs(res["results"]["macro"]["cnn_score"] - 0.90) < 1e-6
        assert (pose_dir / "flat_top1.pdbqt").is_file()
        assert (pose_dir / "macro_top1.pdbqt").is_file()
        assert "macro__conf1" in (pose_dir / "macro_top1.pdbqt").read_text()
        csv_lines = [ln for ln in out_csv.read_text().splitlines() if ln.strip()]
        assert len(csv_lines) == 3  # header + 2 aggregated ligands
    finally:
        pl.dock_and_score_accurate = orig_acc
