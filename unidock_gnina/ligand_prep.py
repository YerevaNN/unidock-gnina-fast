"""Fast physiological pH 7.4 ligand protonation & SMILES-to-PDBQT preparation.

Key component of `--mode accurate` (v0.5): ensures ionizable ligands (especially
basic amines forming conserved salt bridges in aminergic GPCRs and carboxylic /
phosphonic acids in metalloenzymes & proteases) are docked in their dominant
physiological pH 7.4 charge state before Meeko PDBQT preparation.

Uses `dimorphite_dl` when installed, with a zero-dependency RDKit SMARTS pKa rule
fallback (~0.1 ms/mol) so `--mode accurate` works out-of-the-box with only RDKit.
"""
from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

_DIMORPHITE_FN = None
_DIMORPHITE_CHECKED = False


def _get_dimorphite():
    global _DIMORPHITE_FN, _DIMORPHITE_CHECKED
    if not _DIMORPHITE_CHECKED:
        _DIMORPHITE_CHECKED = True
        try:
            from dimorphite_dl import protonate_smiles
            _DIMORPHITE_FN = protonate_smiles
        except Exception:
            _DIMORPHITE_FN = None
    return _DIMORPHITE_FN


# Zero-dependency RDKit SMARTS rules for dominant pH 7.4 microstates.
# Ordered carefully: strong acids deprotonated, strong aliphatic/amidine/guanidine bases protonated.
# Anilines, amides, sulfonamides, ureas, carbamates, and aromatic nitrogens are left neutral.
_PH74_SMARTS_RULES = None


def _get_rdkit_ph74_rules():
    global _PH74_SMARTS_RULES
    if _PH74_SMARTS_RULES is None:
        from rdkit import Chem
        _PH74_SMARTS_RULES = [
            # 1. Carboxylic acids -> carboxylate
            (Chem.MolFromSmarts("[CX3](=O)[OX2H1]"), 2, -1, 0),
            # 2. Sulfonic / sulfinic acids -> sulfonate
            (Chem.MolFromSmarts("[SX4,SX3](=O)[OX2H1]"), 2, -1, 0),
            # 3. Phosphonic / phosphoric acids -> deprotonated OH
            (Chem.MolFromSmarts("[PX4](=O)[OX2H1]"), 2, -1, 0),
            # 4. Tetrazole NH -> tetrazolate
            (Chem.MolFromSmarts("[nH1]1nnnc1"), 0, -1, 0),
            # 5. Acylsulfonamide NH -> deprotonated
            (Chem.MolFromSmarts("[CX3](=O)[NX3H1][SX4](=O)=O"), 2, -1, 0),
            # 6. Guanidine / amidine imine N -> protonated (=NH2+)
            (Chem.MolFromSmarts("[NX2H1]=[CX3]([NX3])[#6,#7]"), 0, +1, 2),
            (Chem.MolFromSmarts("[NX2H0](-[#6])=[CX3]([NX3])[#6,#7]"), 0, +1, 1),
            # 7. Aliphatic primary/secondary/tertiary amines (sp3 N, no EWG/aromatic neighbor, not amide/sulfonamide/enamine/hydrazine)
            (
                Chem.MolFromSmarts(
                    "[NX3;H2,H1,H0;+0;!$(NC=[O,S,N]);!$(NS(=O)=O);!$(NP=O);!$(N[a]);!$(N[N,O,F,Cl,Br,I]);!$(NC=C);!$(N#*);!$(NC#N);!$(N[CX3]=O)]"
                ),
                0,
                +1,
                None,  # increment explicit H count by 1
            ),
        ]
    return _PH74_SMARTS_RULES


def _protonate_rdkit_smarts(smiles: str) -> str:
    """Fast zero-dependency RDKit SMARTS physiological pH 7.4 protonator."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    rw = Chem.RWMol(mol)
    rules = _get_rdkit_ph74_rules()
    changed = False
    for patt, atom_idx, new_charge, new_hs in rules:
        if patt is None:
            continue
        for match in rw.GetSubstructMatches(patt):
            a = rw.GetAtomWithIdx(match[atom_idx])
            if a.GetFormalCharge() != 0:
                continue
            a.SetFormalCharge(new_charge)
            if new_hs is not None:
                a.SetNumExplicitHs(new_hs)
                a.SetNoImplicit(True)
            else:
                a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
                a.SetNoImplicit(True)
            changed = True
    if not changed:
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, isomericSmiles=True, canonical=True)
    except Exception:
        return smiles


def protonate_smiles_ph74(
    smiles: str,
    ph: float = 7.4,
    use_dimorphite: bool = True,
) -> str:
    """Return the dominant physiological pH 7.4 protonation state of a SMILES string.

    Uses `dimorphite_dl` when installed (pH window [ph-0.2, ph+0.2]), falling back
    automatically to a fast zero-dependency RDKit SMARTS pKa rule engine.
    """
    if not smiles or not isinstance(smiles, str):
        return smiles
    if use_dimorphite:
        fn = _get_dimorphite()
        if fn is not None:
            try:
                from rdkit import Chem
                variants = fn(
                    smiles,
                    ph_min=ph - 0.2,
                    ph_max=ph + 0.2,
                    precision=0.5,
                    max_variants=4,
                )
                for v in variants or ():
                    m = Chem.MolFromSmiles(v)
                    if m is not None:
                        return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
            except Exception:
                pass
    return _protonate_rdkit_smarts(smiles)


def smiles_to_pdbqt(
    smiles: str,
    out_path: str | Path,
    protonate_ph74: bool = True,
    ph: float = 7.4,
    seed: int = 42,
    use_dimorphite: bool = True,
) -> bool:
    """Convert a SMILES string to a 3D Meeko PDBQT file (with optional pH 7.4 protonation)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    RDLogger.DisableLog("rdApp.*")
    smi_use = protonate_smiles_ph74(smiles, ph=ph, use_dimorphite=use_dimorphite) if protonate_ph74 else smiles
    mol = Chem.MolFromSmiles(smi_use)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useSmallRingTorsions = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        if AllChem.EmbedMolecule(mol, randomSeed=int(seed), useRandomCoords=True) != 0:
            return False
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        pass

    prep = MoleculePreparation()
    for setup in prep.prepare(mol):
        txt, ok, _ = PDBQTWriterLegacy.write_string(setup)
        # Skip Meeko macrocycle dummy atoms (G0/CG0) that lack standard AutoDock/RDKit elements
        if ok and txt and " G0" not in txt and "CG0" not in txt:
            Path(out_path).write_text(txt)
            return True
    return False


def prepare_smiles_batch(
    smiles_list: Sequence[str],
    out_dir: str | Path,
    ligand_ids: Sequence[str] | None = None,
    protonate_ph74: bool = True,
    ph: float = 7.4,
    n_threads: int = 0,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Prepare a batch of SMILES into PDBQT files in parallel.

    Returns `(pdbqt_paths, kept_ids)` for all successfully prepared ligands.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ids = list(ligand_ids) if ligand_ids is not None else [f"lig_{i:06d}" for i in range(len(smiles_list))]
    n_workers = n_threads if n_threads > 0 else min(16, os.cpu_count() or 4)

    def _one(args):
        idx, lid, smi = args
        p = out_p / f"{lid}.pdbqt"
        ok = smiles_to_pdbqt(smi, p, protonate_ph74=protonate_ph74, ph=ph, seed=seed + idx)
        return (str(p), lid) if ok else None

    tasks = [(i, ids[i], smiles_list[i]) for i in range(len(smiles_list))]
    if n_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            outs = list(ex.map(_one, tasks))
    else:
        outs = [_one(t) for t in tasks]

    paths, kept_ids = [], []
    for item in outs:
        if item is not None:
            paths.append(item[0])
            kept_ids.append(item[1])
    return paths, kept_ids


def load_smiles_file(path: str | Path) -> tuple[list[str], list[str]]:
    """Load SMILES and optional IDs from a .smi, .txt, .tsv, or .csv file."""
    p = Path(path)
    lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return [], []

    smiles_list: list[str] = []
    ids: list[str] = []
    is_csv = p.suffix.lower() == ".csv"
    sep = "," if is_csv else None

    start = 0
    first_parts = lines[0].split(sep) if sep else lines[0].split()
    smi_col, id_col = 0, 1 if len(first_parts) > 1 else -1
    if any(tok.strip().lower() in ("smiles", "smi", "canonical_smiles") for tok in first_parts):
        lower = [tok.strip().lower() for tok in first_parts]
        for cand in ("smiles", "smi", "canonical_smiles"):
            if cand in lower:
                smi_col = lower.index(cand)
                break
        id_col = -1
        for cand in ("id", "ligand_id", "mol_id", "name", "title"):
            if cand in lower:
                id_col = lower.index(cand)
                break
        start = 1

    for idx, ln in enumerate(lines[start:]):
        parts = ln.split(sep) if sep else ln.split()
        if len(parts) <= smi_col:
            continue
        smi = parts[smi_col].strip()
        if not smi:
            continue
        lid = parts[id_col].strip() if (0 <= id_col < len(parts) and parts[id_col].strip()) else f"lig_{idx:06d}"
        smiles_list.append(smi)
        ids.append(lid)
    return smiles_list, ids
