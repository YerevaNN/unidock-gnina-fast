"""Fast physiological pH 7.4 ligand protonation & SMILES-to-PDBQT preparation.

Key component of SMILES input preparation across all modes (with physiological
pH 7.4 protonation enabled by default in `--mode accurate`): ensures ionizable
ligands (especially basic amines forming conserved salt bridges in aminergic
GPCRs and carboxylic / phosphonic acids in metalloenzymes & proteases) are
docked in their dominant physiological pH 7.4 charge state before Meeko PDBQT
preparation.

Uses `dimorphite_dl` when installed, with a zero-dependency RDKit SMARTS pKa rule
fallback (~0.1 ms/mol) so SMILES prep works out-of-the-box with only RDKit + Meeko.
"""
from __future__ import annotations

import csv
import io
import os
import re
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


def _desalt_mol(mol):
    """Return the largest fragment (by heavy-atom count) from a multi-fragment RDKit Mol."""
    from rdkit import Chem

    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return mol

    def _frag_key(m):
        n_heavy = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)
        n_carbon = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6)
        return (n_heavy, n_carbon > 0, m.GetNumAtoms())

    best = max(frags, key=_frag_key)
    try:
        Chem.SanitizeMol(best)
    except Exception:
        pass
    return best


def _desalt_smiles(smiles: str) -> str:
    """Keep only the largest fragment if a SMILES contains counterions/salts ('.')."""
    if "." not in smiles:
        return smiles
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Try keeping longest dot-separated token that parses
        parts = sorted(smiles.split("."), key=len, reverse=True)
        for part in parts:
            m = Chem.MolFromSmiles(part)
            if m is not None:
                return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
        return smiles
    best = _desalt_mol(mol)
    if best is None:
        return smiles
    return Chem.MolToSmiles(best, isomericSmiles=True, canonical=True)


# Zero-dependency RDKit SMARTS rules for dominant pH 7.4 microstates.
# Ordered carefully: strong acids deprotonated, strong aliphatic/amidine/guanidine bases protonated.
# Anilines, amides, sulfonamides, sulfinamides, acyl/cyanoguanidines, ureas, carbamates,
# metal-coordinated amines, beta-CF3 amines, and aromatic nitrogens are left neutral.
_PH74_SMARTS_RULES = None


def _get_rdkit_ph74_rules():
    global _PH74_SMARTS_RULES
    if _PH74_SMARTS_RULES is None:
        from rdkit import Chem
        _PH74_SMARTS_RULES = [
            # 1. Carboxylic acids -> carboxylate
            (Chem.MolFromSmarts("[CX3](=O)[OX2H1]"), 2, -1, 0, False),
            # 2. Sulfonic / sulfinic acids -> sulfonate
            (Chem.MolFromSmarts("[SX4,SX3](=O)[OX2H1]"), 2, -1, 0, False),
            # 3. Phosphonic / phosphoric acids -> deprotonated OH
            (Chem.MolFromSmarts("[PX4](=O)[OX2H1]"), 2, -1, 0, False),
            # 4. Tetrazole NH -> tetrazolate
            (Chem.MolFromSmarts("[nH1]1nnnc1"), 0, -1, 0, False),
            # 5. Acylsulfonamide NH -> deprotonated
            (Chem.MolFromSmarts("[CX3](=O)[NX3H1][SX4](=O)=O"), 2, -1, 0, False),
            # 6. Guanidine / amidine imine N -> protonated (=NH2+ / =NH+), excluding
            #    electron-withdrawing acylguanidines, cyanoguanidines, and sulfonylguanidines
            (Chem.MolFromSmarts("[NX2H1]=[CX3]([NX3])[#6,#7]"), 0, +1, 2, False),
            (
                Chem.MolFromSmarts(
                    "[NX2H0;!$([NX2]C=[O,S,N]);!$([NX2]C#N);!$([NX2]S(=O)=O)](-[#6])=[CX3]([NX3])[#6,#7]"
                ),
                0,
                +1,
                1,
                False,
            ),
            # 7. Aliphatic primary/secondary/tertiary amines (sp3 N, no EWG/aromatic/heteroatom/metal
            #    neighbor, not amide/sulfonamide/sulfinamide/enamine/hydrazine/beta-CF3).
            #    Uses neighbor-charge damping (<=3 bonds) so piperazines & 1,2-diamines stay +1.
            (
                Chem.MolFromSmarts(
                    "[NX3;H2,H1,H0;+0;!$(NC=[O,S,N]);!$(NS(=O)=O);!$(NS=O);!$(NP=O);"
                    "!$(N[a]);!$(N[!#1;!#6]);!$(NC=C);!$(N#*);!$(NC#N);!$(N[CX3]=O);"
                    "!$(N[CX4][CX4](F)(F)F)]"
                ),
                0,
                +1,
                None,  # increment explicit H count by 1
                True,  # damp nearby (+1 within <=3 bonds) to avoid over-protonating piperazines/1,2-diamines
            ),
        ]
    return _PH74_SMARTS_RULES


def _has_nearby_positive_atom(mol, atom_idx: int, max_bonds: int = 3) -> bool:
    """Return True if another positively charged atom exists within `max_bonds` topological bonds."""
    visited = {atom_idx}
    frontier = [atom_idx]
    for _ in range(max_bonds):
        nxt = []
        for u in frontier:
            for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                v = nb.GetIdx()
                if v in visited:
                    continue
                if nb.GetFormalCharge() > 0:
                    return True
                visited.add(v)
                nxt.append(v)
        if not nxt:
            break
        frontier = nxt
    return False


def _protonate_rdkit_smarts(smiles: str) -> str:
    """Fast zero-dependency RDKit SMARTS physiological pH 7.4 protonator."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    rw = Chem.RWMol(mol)
    rules = _get_rdkit_ph74_rules()
    changed = False
    for patt, atom_idx, new_charge, new_hs, damp_nearby in rules:
        if patt is None:
            continue
        for match in rw.GetSubstructMatches(patt):
            idx = match[atom_idx]
            a = rw.GetAtomWithIdx(idx)
            if a.GetFormalCharge() != 0:
                continue
            if damp_nearby and new_charge > 0 and _has_nearby_positive_atom(rw, idx, max_bonds=3):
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
    desalt: bool = True,
) -> str:
    """Return the dominant physiological pH 7.4 protonation state of a SMILES string.

    Uses `dimorphite_dl` when installed (narrow pH window around `ph`), falling back
    automatically to a fast zero-dependency RDKit SMARTS pKa rule engine.
    """
    if not smiles or not isinstance(smiles, str):
        return smiles
    smi_in = _desalt_smiles(smiles) if desalt else smiles
    ref_smi = _protonate_rdkit_smarts(smi_in)

    if use_dimorphite:
        fn = _get_dimorphite()
        if fn is not None:
            try:
                from rdkit import Chem
                variants = None
                try:
                    variants = fn(
                        smi_in,
                        ph_min=ph - 0.1,
                        ph_max=ph + 0.1,
                        precision=0.1,
                        max_variants=8,
                    )
                except TypeError:
                    # dimorphite_dl v1 signature
                    variants = fn(
                        smi_in,
                        min_ph=ph - 0.1,
                        max_ph=ph + 0.1,
                        pka_precision=0.1,
                        max_variants=8,
                    )
                valid_mols = []
                for v in variants or ():
                    m = Chem.MolFromSmiles(v)
                    if m is not None:
                        valid_mols.append(m)
                if valid_mols:
                    ref_m = Chem.MolFromSmiles(ref_smi)
                    ref_chg = Chem.GetFormalCharge(ref_m) if ref_m is not None else 0
                    # Prefer variant whose net formal charge matches the physiological consensus
                    best_m = min(valid_mols, key=lambda m: abs(Chem.GetFormalCharge(m) - ref_chg))
                    return Chem.MolToSmiles(best_m, isomericSmiles=True, canonical=True)
            except Exception:
                pass
    return ref_smi


def smiles_to_pdbqt(
    smiles: str,
    out_path: str | Path,
    protonate_ph74: bool = True,
    ph: float = 7.4,
    seed: int = 42,
    use_dimorphite: bool = True,
    desalt: bool = True,
) -> bool:
    """Convert a SMILES string to a 3D Meeko PDBQT file (with optional pH 7.4 protonation).

    Handles desalting (keeps largest fragment), rigid >=7-membered rings/macrocycles
    (`rigid_macrocycles=True`, avoiding Meeko `G0`/`CG0` glue dummy atoms), MMFF94 with
    automatic UFF fallback, and catches any RDKit/Meeko failure safely so one bad
    molecule never crashes a batch.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    RDLogger.DisableLog("rdApp.*")
    if not smiles or not isinstance(smiles, str):
        return False

    smi_clean = _desalt_smiles(smiles) if desalt else smiles
    smi_use = (
        protonate_smiles_ph74(smi_clean, ph=ph, use_dimorphite=use_dimorphite, desalt=False)
        if protonate_ph74
        else smi_clean
    )
    mol = Chem.MolFromSmiles(smi_use)
    if mol is None:
        mol = Chem.MolFromSmiles(smi_clean)
        if mol is None:
            return False
    mol = _desalt_mol(mol) if desalt else mol
    if mol is None or mol.GetNumAtoms() == 0:
        return False

    mol = Chem.AddHs(mol)
    seed_32 = (int(seed) & 0x7FFFFFFF) or 1
    params = AllChem.ETKDGv3()
    params.randomSeed = seed_32
    params.useSmallRingTorsions = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        if AllChem.EmbedMolecule(mol, randomSeed=seed_32, useRandomCoords=True) != 0:
            return False

    mmff_rc = -1
    try:
        mmff_rc = AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        mmff_rc = -1
    if mmff_rc == -1:
        # Fallback to UFF for elements lacking MMFF94 parameters (e.g. boron, organometallics)
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass

    try:
        # rigid_macrocycles=True keeps >=7-membered rings intact with zero G0/CG0 glue atoms
        prep = MoleculePreparation(rigid_macrocycles=True)
        for setup in prep.prepare(mol):
            txt, ok, _ = PDBQTWriterLegacy.write_string(setup)
            if ok and txt and " G0" not in txt and "CG0" not in txt:
                Path(out_path).write_text(txt)
                return True
    except Exception:
        return False
    return False


_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_ligand_id(raw_id: str, idx: int, used: set[str]) -> str:
    """Turn an arbitrary ligand ID into a safe, unique filename stem (no '/', '..', or collisions)."""
    cleaned = _SAFE_ID_RE.sub("_", str(raw_id).strip()).strip("._")
    if not cleaned:
        cleaned = f"lig_{idx:06d}"
    if len(cleaned) > 120:
        cleaned = cleaned[:120]
    cand = cleaned
    if cand in used:
        cand = f"{cleaned}_{idx:06d}"
        while cand in used:
            cand = f"{cand}_dup"
    used.add(cand)
    return cand


def prepare_smiles_batch(
    smiles_list: Sequence[str],
    out_dir: str | Path,
    ligand_ids: Sequence[str] | None = None,
    protonate_ph74: bool = True,
    ph: float = 7.4,
    n_threads: int = 0,
    seed: int = 42,
    desalt: bool = True,
) -> tuple[list[str], list[str]]:
    """Prepare a batch of SMILES into PDBQT files in parallel.

    Returns `(pdbqt_paths, kept_ids)` for all successfully prepared ligands.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    raw_ids = list(ligand_ids) if ligand_ids is not None else [f"lig_{i:06d}" for i in range(len(smiles_list))]
    used: set[str] = set()
    safe_ids = [_sanitize_ligand_id(raw_ids[i], i, used) for i in range(len(smiles_list))]
    n_workers = n_threads if n_threads > 0 else min(16, os.cpu_count() or 4)

    def _one(args):
        idx, safe_lid, orig_lid, smi = args
        p = out_p / f"{safe_lid}.pdbqt"
        ok = smiles_to_pdbqt(
            smi, p, protonate_ph74=protonate_ph74, ph=ph, seed=seed + idx, desalt=desalt
        )
        return (str(p), orig_lid) if ok else None

    tasks = [(i, safe_ids[i], raw_ids[i], smiles_list[i]) for i in range(len(smiles_list))]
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
    raw_lines = [ln for ln in p.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not raw_lines:
        return [], []

    smiles_list: list[str] = []
    ids: list[str] = []
    is_csv = p.suffix.lower() == ".csv"
    is_tsv = p.suffix.lower() == ".tsv"

    if is_csv:
        rows = [row for row in csv.reader(io.StringIO("\n".join(raw_lines))) if row]
    elif is_tsv:
        rows = [ln.strip().split("\t") for ln in raw_lines]
    else:
        rows = [ln.strip().split() for ln in raw_lines]

    if not rows:
        return [], []

    start = 0
    first_parts = rows[0]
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

    for idx, parts in enumerate(rows[start:]):
        if len(parts) <= smi_col:
            continue
        smi = parts[smi_col].strip()
        if not smi:
            continue
        lid = parts[id_col].strip() if (0 <= id_col < len(parts) and parts[id_col].strip()) else f"lig_{idx:06d}"
        smiles_list.append(smi)
        ids.append(lid)
    return smiles_list, ids
