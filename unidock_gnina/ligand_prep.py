"""Fast physiological pH 7.4 ligand protonation & SMILES-to-PDBQT preparation.

Key component of SMILES input preparation across all modes (with physiological
pH 7.4 protonation enabled by default in `--mode accurate`): ensures ionizable
ligands (especially basic amines forming conserved salt bridges in aminergic
GPCRs and carboxylic / phosphonic acids in metalloenzymes & proteases) are
docked in their dominant physiological pH 7.4 charge state before Meeko PDBQT
preparation.

Uses `dimorphite_dl` when installed (with post-protonation sanitization fixing
`dimorphite_dl`'s over-protonation of aryl-piperazines/anilines and 1,2-diamines),
falling back automatically to a fast zero-dependency RDKit SMARTS pKa rule engine.
"""
from __future__ import annotations

import atexit
import csv
import io
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

_DIMORPHITE_FN = None
_DIMORPHITE_CHECKED = False
_RDKIT_LOG_DISABLED = False
_TLS = threading.local()

# Persistent clean subprocess daemon (Linux, batches >= 64):
# Spawns one single-threaded, zero-CUDA helper subprocess that pre-imports RDKit/Meeko
# and forks workers cleanly (immune to post-CUDA fork deadlocks and __main__ re-execution).
_DAEMON_PROC: subprocess.Popen | None = None
_DAEMON_WORKERS: int = 0
_DAEMON_CALLS: int = 0
_DAEMON_LOCK = threading.Lock()


def _disable_rdkit_log_once():
    global _RDKIT_LOG_DISABLED
    if not _RDKIT_LOG_DISABLED:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        _RDKIT_LOG_DISABLED = True


def _get_meeko_prep():
    """Return a per-thread/per-worker cached `MoleculePreparation(rigid_macrocycles=True)`."""
    prep = getattr(_TLS, "meeko_prep", None)
    if prep is None:
        from meeko import MoleculePreparation
        prep = MoleculePreparation(rigid_macrocycles=True)
        _TLS.meeko_prep = prep
    return prep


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
_SANITIZE_PATTS = None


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


def _get_sanitize_patts():
    """Compiled SMARTS patterns to fix over-protonation from external protonators (e.g. dimorphite_dl)."""
    global _SANITIZE_PATTS
    if _SANITIZE_PATTS is None:
        from rdkit import Chem
        _SANITIZE_PATTS = {
            # Protonated sp3 non-aromatic N bonded directly to an aromatic atom (aniline, aryl-piperazine,
            # aryl-morpholine, indoline, THQ; pKa ~2-5). Requiring H1,H2,H3 preserves permanent quaternary
            # anilinium salts (Ar-N+(Me)3) and X4 excludes sp2 aryl-amidines/guanidines (X3+).
            "aryl_amine": Chem.MolFromSmarts("[#7X4+;!a;H1,H2,H3]-[a]"),
            # Protonated non-basic acyl/cyano/sulfonyl-guanidines & sulfinamides
            "ewg_guanidine": Chem.MolFromSmarts(
                "[#7X3+;!a;H1,H2;$([NX3+]C=[O,S,N]),$([NX3+]C#N),$([NX3+]S(=O)=O)]=[CX3]([NX3])[#6,#7]"
            ),
            "sulfinamide": Chem.MolFromSmarts("[#7X4+;!a;H1,H2,H3]-[SX3](=O)"),
            # Protonated sp3 aliphatic amines (for <=3-bond 1,2-diamine / piperazine damping)
            "prot_aliph_amine": Chem.MolFromSmarts("[#7X4+;!a;H1,H2,H3]"),
        }
    return _SANITIZE_PATTS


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


def _deprotonate_atom(atom) -> bool:
    """Decrement formal charge and H count by 1 on a protonated atom (safe no-op if 0 H)."""
    if atom.GetFormalCharge() <= 0:
        return False
    tot_h = atom.GetTotalNumHs()
    if tot_h <= 0:
        return False
    atom.SetFormalCharge(atom.GetFormalCharge() - 1)
    atom.SetNumExplicitHs(tot_h - 1)
    atom.SetNoImplicit(True)
    return True


def _sanitize_protonated_mol(mol):
    """Fix chemically invalid pH 7.4 over-protonations (e.g. from `dimorphite_dl`).

    1. Deprotonates non-aromatic sp3 nitrogens bonded directly to an aromatic atom
       (`[#7X4+;!a;H1,H2,H3]-[a]`: aryl-piperazines, anilines, aryl-morpholines, indolines;
       pKa ~2-5), while preserving permanent quaternary ammoniums (`H0`) and sp2 aryl-amidines (`X3+`).
    2. Deprotonates falsely protonated acyl/cyano/sulfonyl-guanidines and sulfinamides.
    3. Enforces <=3-bond aliphatic-diamine charge damping so piperazines and 1,2-diamines
       (e.g. piperazine-CH2-azetidine) are not double-protonated to fake q=+2 at pH 7.4.
    """
    from rdkit import Chem

    if mol is None:
        return None
    patts = _get_sanitize_patts()
    # Quick check before copying into RWMol (common case: nothing to fix)
    m_aryl = mol.GetSubstructMatches(patts["aryl_amine"])
    m_ewg = mol.GetSubstructMatches(patts["ewg_guanidine"])
    m_sulf = mol.GetSubstructMatches(patts["sulfinamide"])
    m_aliph = mol.GetSubstructMatches(patts["prot_aliph_amine"])
    if not m_aryl and not m_ewg and not m_sulf and len(m_aliph) <= 1:
        return mol

    work = Chem.RemoveHs(mol)
    rw = Chem.RWMol(work)
    changed = False

    # Step 1: Deprotonate aryl-piperazines/anilines, EWG-guanidines, and sulfinamides
    for key in ("aryl_amine", "ewg_guanidine", "sulfinamide"):
        for match in rw.GetSubstructMatches(patts[key]):
            if _deprotonate_atom(rw.GetAtomWithIdx(match[0])):
                changed = True

    # Step 2: Enforce <=3-bond neighbor-charge damping among remaining protonated sp3 aliphatic amines
    prot_aliph = [m[0] for m in rw.GetSubstructMatches(patts["prot_aliph_amine"])]
    if len(prot_aliph) > 1:
        kept_pos: set[int] = set()
        for idx in prot_aliph:
            a = rw.GetAtomWithIdx(idx)
            if a.GetFormalCharge() <= 0:
                continue
            visited = {idx}
            frontier = [idx]
            too_close = False
            for _ in range(3):
                nxt = []
                for u in frontier:
                    for nb in rw.GetAtomWithIdx(u).GetNeighbors():
                        v = nb.GetIdx()
                        if v in visited:
                            continue
                        if v in kept_pos:
                            too_close = True
                            break
                        visited.add(v)
                        nxt.append(v)
                    if too_close:
                        break
                if too_close or not nxt:
                    break
                frontier = nxt
            if too_close:
                if _deprotonate_atom(a):
                    changed = True
            else:
                kept_pos.add(idx)

    if not changed:
        return mol
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return mol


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

    Uses `dimorphite_dl` when installed (narrow pH window around `ph`, followed by
    `_sanitize_protonated_mol` to fix aryl-piperazine and 1,2-diamine over-protonation),
    falling back automatically to a fast zero-dependency RDKit SMARTS pKa rule engine.
    """
    if not smiles or not isinstance(smiles, str):
        return smiles
    smi_in = _desalt_smiles(smiles) if desalt else smiles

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
                seen_smi: set[str] = set()
                sanitized_pairs: list[tuple[str, int]] = []
                for v in variants or ():
                    m = Chem.MolFromSmiles(v)
                    if m is None:
                        continue
                    m_fix = _sanitize_protonated_mol(m)
                    c_smi = Chem.MolToSmiles(m_fix, isomericSmiles=True, canonical=True)
                    if c_smi not in seen_smi:
                        seen_smi.add(c_smi)
                        sanitized_pairs.append((c_smi, int(Chem.GetFormalCharge(m_fix))))
                if len(sanitized_pairs) == 1:
                    return sanitized_pairs[0][0]
                if len(sanitized_pairs) > 1:
                    ref_smi = _protonate_rdkit_smarts(smi_in)
                    ref_m = Chem.MolFromSmiles(ref_smi)
                    ref_chg = int(Chem.GetFormalCharge(ref_m)) if ref_m is not None else 0
                    # Prefer variant whose net formal charge matches the physiological consensus
                    best_smi, _ = min(sanitized_pairs, key=lambda pair: abs(pair[1] - ref_chg))
                    return best_smi
            except Exception:
                pass
    return _protonate_rdkit_smarts(smi_in)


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
    automatic UFF fallback, per-worker cached `MoleculePreparation`, and catches any
    RDKit/Meeko failure safely so one bad molecule never crashes a batch.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from meeko import PDBQTWriterLegacy

    _disable_rdkit_log_once()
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
    if desalt and "." in smi_use:
        mol = _desalt_mol(mol)
    if mol is None or mol.GetNumAtoms() == 0:
        return False

    mol = Chem.AddHs(mol)
    seed_32 = (int(seed) & 0x7FFFFFFF) or 1
    params = AllChem.ETKDGv3()
    params.randomSeed = seed_32
    params.useSmallRingTorsions = True
    if hasattr(params, "timeout"):
        params.timeout = 5
    try:
        rc = AllChem.EmbedMolecule(mol, params)
    except RuntimeError:
        # RDKit >=2026.03 can raise Invariant Violation (bad direction in linearSearch) on edge-case bridged/macrocyclic ligands
        rc = -1
    if rc != 0:
        try:
            params_fb = AllChem.ETKDGv3()
            params_fb.randomSeed = seed_32
            params_fb.useRandomCoords = True
            if hasattr(params_fb, "timeout"):
                params_fb.timeout = 5
            rc = AllChem.EmbedMolecule(mol, params_fb)
        except RuntimeError:
            return False
        if rc != 0:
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
        # Cached per-thread/worker MoleculePreparation(rigid_macrocycles=True)
        prep = _get_meeko_prep()
        for setup in prep.prepare(mol):
            txt, ok, _ = PDBQTWriterLegacy.write_string(setup)
            if ok and txt and " G0" not in txt and "CG0" not in txt:
                with open(out_path, "w") as f:
                    f.write(txt)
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


def _normalize_n_confs(n_confs: int | str | None) -> int | str:
    """Validate and normalize `n_confs` ('auto' or integer >= 1)."""
    if n_confs is None:
        return 1
    if isinstance(n_confs, str):
        s = n_confs.strip().lower()
        if s == "auto":
            return "auto"
        try:
            n_confs = int(s)
        except ValueError as exc:
            raise ValueError(f"Invalid n_confs={n_confs!r}; expected 'auto' or integer >= 1.") from exc
    if isinstance(n_confs, bool) or not isinstance(n_confs, int) or n_confs < 1:
        raise ValueError(f"Invalid n_confs={n_confs!r}; expected 'auto' or integer >= 1.")
    return int(n_confs)


def _ring_complexity(mol: "Chem.Mol") -> tuple[int, int]:
    """Return (n_non_aromatic_rings, max_non_aromatic_ring_size) for heavy-atom mol."""
    ri = mol.GetRingInfo()
    n_non_arom = 0
    max_sz = 0
    for ring in ri.AtomRings():
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            n_non_arom += 1
            if len(ring) > max_sz:
                max_sz = len(ring)
    return n_non_arom, max_sz


def smiles_to_pdbqt_confs(
    smiles: str,
    out_dir: str | Path,
    safe_lid: str,
    n_confs: int | str = "auto",
    protonate_ph74: bool = True,
    ph: float = 7.4,
    seed: int = 42,
    use_dimorphite: bool = True,
    desalt: bool = True,
    num_threads: int | None = None,
) -> list[str]:
    """Convert SMILES into 1..K ring-RMSD-diverse 3D PDBQT conformers.

    - `n_confs=1`: single ETKDGv3 conformer (`{safe_lid}.pdbqt`), bit-identical to `smiles_to_pdbqt`.
    - `n_confs="auto"`: ring-aware adaptive `srETKDGv3` + MMFF94 conformer pool (1 lowest-energy
      out of 6 for flat/acyclic ligands; up to 3 out of 32 for 1 non-aromatic ring; up to 6 out
      of 64 for >=7-membered macrocycles or >=2 non-aromatic rings).
    - `n_confs=K` (int > 1): up to K diverse `srETKDGv3` conformers pruned by ring/heavy-atom RMSD.
    """
    eff = _normalize_n_confs(n_confs)
    out_p = Path(out_dir)
    if eff == 1:
        p = out_p / f"{safe_lid}.pdbqt"
        ok = smiles_to_pdbqt(
            smiles, p, protonate_ph74=protonate_ph74, ph=ph,
            seed=seed, use_dimorphite=use_dimorphite, desalt=desalt,
        )
        return [str(p)] if ok else []

    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    from meeko import PDBQTWriterLegacy

    _disable_rdkit_log_once()
    if not smiles or not isinstance(smiles, str):
        return []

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
            return []
    if desalt and "." in smi_use:
        mol = _desalt_mol(mol)
    if mol is None or mol.GetNumAtoms() == 0:
        return []

    # Guard organometallic/transition-metal chelates (e.g. Fe-porphyrin) where 24-conf ETKDGv3 can loop in C++
    _non_organic_metal = any(
        a.GetAtomicNum() not in (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53)
        for a in mol.GetAtoms()
    )
    n_non_arom, max_rsz = _ring_complexity(mol)
    if eff == "auto":
        if _non_organic_metal:
            p = out_p / f"{safe_lid}.pdbqt"
            ok = smiles_to_pdbqt(
                smiles, p, protonate_ph74=protonate_ph74, ph=ph,
                seed=seed, use_dimorphite=use_dimorphite, desalt=desalt,
            )
            return [str(p)] if ok else []
        if max_rsz >= 7 or n_non_arom >= 2:
            target_k, n_pool = 6, 64
        elif n_non_arom == 1:
            target_k, n_pool = 3, 32
        else:
            # 0 non-aromatic rings: pick lowest-MMFF-energy conformer out of a 6-conf srETKDGv3 pool
            target_k, n_pool = 1, 6
    else:
        target_k = int(eff)
        n_pool = max(12, target_k * 6)

    mol_h = Chem.AddHs(mol)
    seed_32 = (int(seed) & 0x7FFFFFFF) or 1
    params = AllChem.srETKDGv3() if hasattr(AllChem, "srETKDGv3") else AllChem.ETKDGv3()
    params.randomSeed = seed_32
    params.useSmallRingTorsions = True
    if hasattr(params, "useMacrocycleTorsions"):
        params.useMacrocycleTorsions = True
    if hasattr(params, "useMacrocycle14config"):
        params.useMacrocycle14config = True
    params.pruneRmsThresh = 0.15
    eff_threads = int(num_threads) if num_threads is not None else min(4, os.cpu_count() or 1)
    params.numThreads = max(1, eff_threads)
    if hasattr(params, "timeout"):
        # Hard C++ per-call cap prevents multi-minute stalls on strained spiro/ansa macrocycles (e.g. 2yge, 2x00)
        params.timeout = 4
    try:
        cids = [int(c) for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=n_pool, params=params) if int(c) >= 0]
    except RuntimeError:
        cids = []
    if not cids:
        try:
            params_fb = AllChem.ETKDGv3()
            params_fb.randomSeed = seed_32
            params_fb.useRandomCoords = True
            params_fb.numThreads = max(1, eff_threads)
            if hasattr(params_fb, "timeout"):
                params_fb.timeout = 4
            cids = [
                int(c)
                for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=target_k, params=params_fb)
                if int(c) >= 0
            ]
        except RuntimeError:
            cids = []
    if not cids:
        # Final single-conformer distance-geometry fallback for ultra-strained cages/spiro-macrocycles
        try:
            params_last = AllChem.ETKDGv3()
            params_last.randomSeed = seed_32
            params_last.useRandomCoords = True
            params_last.enforceChirality = False
            if hasattr(params_last, "timeout"):
                params_last.timeout = 4
            rc = AllChem.EmbedMolecule(mol_h, params_last)
            if rc >= 0:
                cids = [int(rc)]
        except RuntimeError:
            cids = []
    if not cids:
        return []

    energies: list[tuple[float, int]] = []
    mmff_props = None
    try:
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h)
    except Exception:
        mmff_props = None
    mmff_threads = int(num_threads) if num_threads is not None else min(8, os.cpu_count() or 1)
    conf_ids = [c.GetId() for c in mol_h.GetConformers()]
    opt_done = False
    if conf_ids and len(conf_ids) == len(cids):
        try:
            if mmff_props is not None:
                res_opt = AllChem.MMFFOptimizeMoleculeConfs(
                    mol_h, numThreads=max(1, mmff_threads), maxIters=200
                )
            else:
                res_opt = AllChem.UFFOptimizeMoleculeConfs(
                    mol_h, numThreads=max(1, mmff_threads), maxIters=200
                )
            if len(res_opt) == len(conf_ids):
                energies = [(float(r[1]), int(cid)) for r, cid in zip(res_opt, conf_ids)]
                opt_done = True
        except Exception:
            opt_done = False
    if not opt_done:
        for cid in cids:
            e = 0.0
            try:
                if mmff_props is not None:
                    ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
                    if ff is not None:
                        ff.Minimize(maxIts=200)
                        e = float(ff.CalcEnergy())
                else:
                    ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
                    if ff is not None:
                        ff.Minimize(maxIts=200)
                        e = float(ff.CalcEnergy())
            except Exception:
                pass
            energies.append((e, cid))
    energies.sort(key=lambda x: x[0])

    ring_atoms = sorted(
        {
            i
            for r in mol.GetRingInfo().AtomRings()
            if not all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in r)
            for i in r
        }
    )
    heavy_atoms = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    use_atoms = ring_atoms if len(ring_atoms) >= 4 else heavy_atoms
    rmsd_thresh = 0.25 if len(ring_atoms) >= 4 else 0.75

    mol_noh = Chem.RemoveHs(mol_h, sanitize=False)
    selected = [energies[0][1]]
    for _, cid in energies[1:]:
        if len(selected) >= target_k:
            break
        diverse = True
        for scid in selected:
            try:
                amap = [(i, i) for i in use_atoms]
                r = rdMolAlign.GetBestRMS(mol_noh, mol_noh, prbId=cid, refId=scid, map=[amap])
            except Exception:
                r = 0.0
            if r < rmsd_thresh:
                diverse = False
                break
        if diverse:
            selected.append(cid)

    prep = _get_meeko_prep()
    written: list[str] = []
    for ci, cid in enumerate(selected):
        m_one = Chem.Mol(mol_h)
        m_one.RemoveAllConformers()
        m_one.AddConformer(mol_h.GetConformer(cid), assignId=True)
        fname = f"{safe_lid}.pdbqt" if len(selected) == 1 else f"{safe_lid}__conf{ci}.pdbqt"
        p_out = out_p / fname
        try:
            for setup in prep.prepare(m_one):
                txt, ok, _ = PDBQTWriterLegacy.write_string(setup)
                if ok and txt and " G0" not in txt and "CG0" not in txt and "nan" not in txt.lower():
                    with open(p_out, "w") as f:
                        f.write(txt)
                    written.append(str(p_out))
                    break
        except Exception:
            continue
    return written


def _mp_prep_chunk(chunk_args):
    """Top-level worker function for clean forked ProcessPoolExecutor inside the prep daemon."""
    out_dir, protonate_ph74, ph, seed, desalt, n_confs, items = chunk_args
    out_p = Path(out_dir)
    kept: list[list[str]] = []
    for idx, safe_lid, orig_lid, smi in items:
        if n_confs == 1:
            p = out_p / f"{safe_lid}.pdbqt"
            ok = smiles_to_pdbqt(
                smi, p, protonate_ph74=protonate_ph74, ph=ph, seed=seed + idx, desalt=desalt
            )
            if ok:
                kept.append([str(p), orig_lid])
        else:
            cpaths = smiles_to_pdbqt_confs(
                smi, out_p, safe_lid, n_confs=n_confs,
                protonate_ph74=protonate_ph74, ph=ph, seed=seed + idx, desalt=desalt,
                num_threads=1,
            )
            for cp in cpaths:
                kept.append([cp, orig_lid])
    return kept


def _shutdown_daemon():
    global _DAEMON_PROC, _DAEMON_WORKERS
    if _DAEMON_PROC is not None:
        try:
            if _DAEMON_PROC.stdin:
                _DAEMON_PROC.stdin.close()
            _DAEMON_PROC.terminate()
            _DAEMON_PROC.wait(timeout=2)
        except Exception:
            pass
        _DAEMON_PROC = None
        _DAEMON_WORKERS = 0


atexit.register(_shutdown_daemon)


def _get_prep_daemon(n_workers: int) -> subprocess.Popen | None:
    """Start (or reuse) a single-threaded, zero-CUDA subprocess daemon for GIL-free batch SMILES prep."""
    global _DAEMON_PROC, _DAEMON_WORKERS
    if sys.platform != "linux":
        return None
    if _DAEMON_PROC is not None and _DAEMON_PROC.poll() is None and _DAEMON_WORKERS >= n_workers:
        return _DAEMON_PROC
    if _DAEMON_PROC is not None:
        _shutdown_daemon()
    try:
        pkg_root = str(Path(__file__).resolve().parent.parent)
        env = dict(os.environ)
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_root}:{prev_pp}" if prev_pp else pkg_root
        # Keep OpenMP / BLAS single-threaded inside forked CPU workers
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "unidock_gnina.ligand_prep", "--daemon", str(n_workers)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )
        ready = proc.stdout.readline() if proc.stdout else ""
        if ready.strip() != "READY":
            proc.terminate()
            return None
        _DAEMON_PROC = proc
        _DAEMON_WORKERS = n_workers
        return _DAEMON_PROC
    except Exception:
        _DAEMON_PROC = None
        _DAEMON_WORKERS = 0
        return None


def _run_prep_daemon(n_workers: int) -> None:
    """Main loop of the clean single-threaded prep daemon (pre-imports RDKit/Meeko, then forks pool)."""
    _disable_rdkit_log_once()
    # Pre-warm RDKit SMARTS, dimorphite_dl, and Meeko once before forking so workers share pages via COW
    _get_rdkit_ph74_rules()
    _get_sanitize_patts()
    _get_dimorphite()
    _get_meeko_prep()

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        sys.stdout.write("READY\n")
        sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                tasks = req["tasks"]
                out_dir = req["out_dir"]
                protonate_ph74 = req["protonate_ph74"]
                ph = req["ph"]
                seed = req["seed"]
                desalt = req["desalt"]
                n_confs = req.get("n_confs", 1)
                n_chunks = min(len(tasks), n_workers * 2)
                chunk_sz = max(1, (len(tasks) + n_chunks - 1) // n_chunks)
                chunks = [
                    (out_dir, protonate_ph74, ph, seed, desalt, n_confs, tasks[i : i + chunk_sz])
                    for i in range(0, len(tasks), chunk_sz)
                ]
                kept: list[list[str]] = []
                for chunk_out in pool.map(_mp_prep_chunk, chunks):
                    kept.extend(chunk_out)
                sys.stdout.write(json.dumps({"ok": True, "kept": kept}) + "\n")
                sys.stdout.flush()
            except Exception as e:
                sys.stdout.write(json.dumps({"ok": False, "error": str(e)}) + "\n")
                sys.stdout.flush()


def prepare_smiles_batch(
    smiles_list: Sequence[str],
    out_dir: str | Path,
    ligand_ids: Sequence[str] | None = None,
    protonate_ph74: bool = True,
    ph: float = 7.4,
    n_threads: int = 0,
    seed: int = 42,
    desalt: bool = True,
    n_confs: int | str = 1,
) -> tuple[list[str], list[str]]:
    """Prepare a batch of SMILES into PDBQT files in parallel.

    Uses a persistent, CUDA-safe clean subprocess worker pool on Linux for batches of
    >=64 ligands (bypassing the Python GIL in Meeko/RDKit for ~500-900 mol/s without
    forking a CUDA/multi-threaded parent or re-executing `__main__`), and low-latency
    cached-Meeko threads for smaller batches.

    When `n_confs=1` (default), writes one PDBQT per ligand (`{safe_id}.pdbqt`).
    When `n_confs="auto"` or `n_confs > 1`, generates up to K ring-diverse conformers
    per ligand (`{safe_id}__conf{i}.pdbqt`); `kept_ids` contains the corresponding parent
    ligand ID for each written PDBQT path (1-to-1 aligned with `pdbqt_paths`).

    Returns `(pdbqt_paths, kept_ids)` for all successfully prepared ligands/conformers.
    """
    eff_n_confs = _normalize_n_confs(n_confs)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    raw_ids = list(ligand_ids) if ligand_ids is not None else [f"lig_{i:06d}" for i in range(len(smiles_list))]
    used: set[str] = set()
    safe_ids = [_sanitize_ligand_id(raw_ids[i], i, used) for i in range(len(smiles_list))]
    tasks = [[i, safe_ids[i], raw_ids[i], smiles_list[i]] for i in range(len(smiles_list))]
    if not tasks:
        return [], []

    n_cpu = os.cpu_count() or 4
    n_workers = n_threads if n_threads > 0 else min(48, n_cpu)

    # On Linux, dispatch large batches (>=256) or repeated medium batches (>=64 on 2nd+ call)
    # to the persistent zero-CUDA forked daemon (GIL-free ~470-600+ mol/s), avoiding cold
    # subprocess startup overhead on one-shot small runs.
    global _DAEMON_CALLS
    use_daemon = False
    if len(tasks) >= 64 and n_workers > 1 and sys.platform == "linux":
        with _DAEMON_LOCK:
            _DAEMON_CALLS += 1
            use_daemon = (len(tasks) >= 256) or (_DAEMON_PROC is not None) or (_DAEMON_CALLS >= 2)
    if use_daemon:
        mp_workers = min(n_workers, len(tasks))
        with _DAEMON_LOCK:
            proc = _get_prep_daemon(mp_workers)
            if proc is not None and proc.stdin and proc.stdout:
                try:
                    req = {
                        "out_dir": str(out_p),
                        "protonate_ph74": bool(protonate_ph74),
                        "ph": float(ph),
                        "seed": int(seed),
                        "desalt": bool(desalt),
                        "n_confs": eff_n_confs,
                        "tasks": tasks,
                    }
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    resp_line = proc.stdout.readline()
                    if resp_line:
                        resp = json.loads(resp_line)
                        if resp.get("ok"):
                            kept = resp["kept"]
                            return [x[0] for x in kept], [x[1] for x in kept]
                except Exception:
                    _shutdown_daemon()

    def _one(args):
        idx, safe_lid, orig_lid, smi = args
        if eff_n_confs == 1:
            p = out_p / f"{safe_lid}.pdbqt"
            ok = smiles_to_pdbqt(
                smi, p, protonate_ph74=protonate_ph74, ph=ph, seed=seed + idx, desalt=desalt
            )
            return [(str(p), orig_lid)] if ok else []
        cpaths = smiles_to_pdbqt_confs(
            smi, out_p, safe_lid, n_confs=eff_n_confs,
            protonate_ph74=protonate_ph74, ph=ph, seed=seed + idx, desalt=desalt,
        )
        return [(cp, orig_lid) for cp in cpaths]

    if n_workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            outs = list(ex.map(_one, tasks))
    else:
        outs = [_one(t) for t in tasks]

    paths, kept_ids = [], []
    for chunk in outs:
        for p_str, orig_lid in chunk:
            paths.append(p_str)
            kept_ids.append(orig_lid)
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


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--daemon":
        _run_prep_daemon(int(sys.argv[2]))
