"""Scorer-agnostic GPU differentiable torsion-tree local refinement engine.

Optimizes batches of P docked poses simultaneously in exact internal torsion-tree coordinates:
    delta = (delta_trans [P, 3], delta_rotvec [P, 3], delta_torsions [P, nt])
around initial conformations (t0, q0, theta0), automatically preserving 100% exact covalent
bond lengths, bond angles, ring geometry, and stereochemistry (PB-valid by construction).

Supports ANY differentiable PyTorch energy function `loss_fn(heavy_xyz) -> [P]`,
plus built-in exact AutoDock Vina receptor-grid + intra-ligand steric physics and
smooth C^1 factorized GenScore MDN radial potential (zero GNN calls during optimization!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

W_GAUSS1 = -0.035579
W_GAUSS2 = -0.005156
W_REPULSE = 0.840245
W_HYDRO = -0.035069
W_HBOND = -0.587439
VINA_CUTOFF = 8.0


def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions [..., 4] (w, x, y, z) to rotation matrices [..., 3, 3]."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    a, b, c, d = q.unbind(-1)
    aa, ab, ac, ad = a * a, a * b, a * c, a * d
    bb, bc, bd = b * b, b * c, b * d
    cc, cd, dd = c * c, c * d, d * d
    row0 = torch.stack([aa + bb - cc - dd, 2.0 * (-ad + bc), 2.0 * (ac + bd)], dim=-1)
    row1 = torch.stack([2.0 * (ad + bc), aa - bb + cc - dd, 2.0 * (-ab + cd)], dim=-1)
    row2 = torch.stack([2.0 * (-ac + bd), 2.0 * (ab + cd), aa - bb - cc + dd], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices [..., 3, 3] to unit quaternions [..., 4] (w, x, y, z)."""
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = r00 + r11 + r22
    q0 = torch.stack([
        (1.0 + tr).clamp_min(1e-12).sqrt() * 0.5,
        (r21 - r12) / (2.0 * (1.0 + tr).clamp_min(1e-12).sqrt()),
        (r02 - r20) / (2.0 * (1.0 + tr).clamp_min(1e-12).sqrt()),
        (r10 - r01) / (2.0 * (1.0 + tr).clamp_min(1e-12).sqrt()),
    ], dim=-1)
    s1 = (1.0 + r00 - r11 - r22).clamp_min(1e-12).sqrt() * 2.0
    q1 = torch.stack([(r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1], dim=-1)
    s2 = (1.0 + r11 - r00 - r22).clamp_min(1e-12).sqrt() * 2.0
    q2 = torch.stack([(r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2], dim=-1)
    s3 = (1.0 + r22 - r00 - r11).clamp_min(1e-12).sqrt() * 2.0
    q3 = torch.stack([(r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3], dim=-1)
    cond0 = tr > 0.0
    cond1 = (r00 > r11) & (r00 > r22)
    cond2 = r11 > r22
    q = torch.where(cond0.unsqueeze(-1), q0, torch.where(cond1.unsqueeze(-1), q1, torch.where(cond2.unsqueeze(-1), q2, q3)))
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _rodrigues(rotvec: torch.Tensor) -> torch.Tensor:
    """Smooth NaN-free Rodrigues exponential map so(3) -> SO(3), [..., 3] -> [..., 3, 3]."""
    theta2 = (rotvec * rotvec).sum(dim=-1, keepdim=True)  # [..., 1]
    small = theta2 < 1e-8
    theta = torch.sqrt(torch.where(small, torch.ones_like(theta2), theta2))
    # Taylor series near 0: sin(t)/t ~ 1 - t^2/6, (1-cos(t))/t^2 ~ 1/2 - t^2/24
    c1 = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta).unsqueeze(-1)
    c2 = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-12)).unsqueeze(-1)
    rx, ry, rz = rotvec.unbind(-1)
    z = torch.zeros_like(rx)
    K = torch.stack([
        torch.stack([z, -rz, ry], dim=-1),
        torch.stack([rz, z, -rx], dim=-1),
        torch.stack([-ry, rx, z], dim=-1),
    ], dim=-2)
    I = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand_as(K)
    return I + c1 * K + c2 * torch.matmul(K, K)


def _axis_angle_rotmat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation matrix for unit axis [..., 3] and scalar angle [...] -> [..., 3, 3]."""
    s = torch.sin(angle).unsqueeze(-1).unsqueeze(-1)
    c = torch.cos(angle).unsqueeze(-1).unsqueeze(-1)
    omc = 1.0 - c
    ax, ay, az = axis.unbind(-1)
    z = torch.zeros_like(ax)
    K = torch.stack([
        torch.stack([z, -az, ay], dim=-1),
        torch.stack([az, z, -ax], dim=-1),
        torch.stack([-ay, ax, z], dim=-1),
    ], dim=-2)
    I = torch.eye(3, dtype=axis.dtype, device=axis.device).expand_as(K)
    return I + s * K + omc * torch.matmul(K, K)


@dataclass
class LigandTorsionTree:
    """Single-ligand torsion tree unpacked on GPU from FastVinaCUDA's OpenMP packed batch."""
    n_atoms: int
    n_heavy: int
    n_rigid: int
    n_tors: int
    local_xyz: torch.Tensor    # [na, 3] float32
    xs: torch.Tensor           # [na] int64
    parents: list[int]         # [nr]
    abeg: list[int]            # [nr]
    aend: list[int]            # [nr]
    rel_orig: torch.Tensor     # [nr, 3] float32
    rel_axis: torch.Tensor     # [nr, 3] float32
    heavy_idx: torch.Tensor    # [nh] int64
    pair_a: torch.Tensor       # [np] int64
    pair_b: torch.Tensor       # [np] int64
    pair_flags: torch.Tensor   # [np] int64
    pair_ropt: torch.Tensor    # [np] float32
    atom_to_rigid: torch.Tensor  # [na] int64


def extract_ligand_tree(packed: dict, lig_idx: int = 0) -> LigandTorsionTree:
    """Extract a single ligand's torsion tree and intra pairs from `parse_and_bucket_ligands_omp` output."""
    device = packed["lxyz_g"].device
    # Read LigandDesc (10 x 4-byte fields: 8 int32 + 1 float32 + 1 int32)
    desc_bytes = packed["descs_g"].view(torch.uint8).cpu().numpy()
    off = lig_idx * 40
    ints = np.frombuffer(desc_bytes[off : off + 32], dtype=np.int32)
    atom_off, na, nh, rigid_off, nr, pair_off, npairs, heavy_off = [int(x) for x in ints]

    lxyz = packed["lxyz_g"].view(-1, 3)[atom_off : atom_off + na].contiguous()
    xs = packed["xs_g"][atom_off : atom_off + na].long().contiguous()
    par = packed["par_g"][rigid_off : rigid_off + nr].cpu().tolist()
    ab = packed["ab_g"][rigid_off : rigid_off + nr].cpu().tolist()
    ae = packed["ae_g"][rigid_off : rigid_off + nr].cpu().tolist()
    ro = packed["ro_g"].view(-1, 3)[rigid_off : rigid_off + nr].contiguous()
    ra = packed["ra_g"].view(-1, 3)[rigid_off : rigid_off + nr].contiguous()
    hidx = packed["hidx_g"][heavy_off : heavy_off + nh].long().contiguous()

    # Unpack IntraPair (8 bytes each: uint8 a, b, flags, pad; float32 r_opt)
    if npairs > 0:
        p_u8 = packed["pairs_g"].view(torch.uint8)[pair_off * 8 : (pair_off + npairs) * 8].cpu().numpy()
        p_a = torch.from_numpy(p_u8[0::8].astype(np.int64)).to(device)
        p_b = torch.from_numpy(p_u8[1::8].astype(np.int64)).to(device)
        p_fl = torch.from_numpy(p_u8[2::8].astype(np.int64)).to(device)
        p_ro = torch.from_numpy(np.frombuffer(p_u8.tobytes(), dtype=np.float32)[1::2].copy()).to(device)
    else:
        p_a = torch.empty(0, dtype=torch.long, device=device)
        p_b = torch.empty(0, dtype=torch.long, device=device)
        p_fl = torch.empty(0, dtype=torch.long, device=device)
        p_ro = torch.empty(0, dtype=torch.float32, device=device)

    a2r = torch.zeros(na, dtype=torch.long, device=device)
    for r in range(nr):
        a2r[ab[r] : ae[r]] = r

    return LigandTorsionTree(
        n_atoms=na, n_heavy=nh, n_rigid=nr, n_tors=nr - 1,
        local_xyz=lxyz, xs=xs, parents=par, abeg=ab, aend=ae,
        rel_orig=ro, rel_axis=ra, heavy_idx=hidx,
        pair_a=p_a, pair_b=p_b, pair_flags=p_fl, pair_ropt=p_ro,
        atom_to_rigid=a2r,
    )


def forward_kinematics_batch(
    tree: LigandTorsionTree,
    t0: torch.Tensor,        # [P, 3]
    R0_base: torch.Tensor,   # [P, 3, 3]
    theta0: torch.Tensor,    # [P, nt]
    delta: torch.Tensor,     # [P, 6 + nt]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable batched forward kinematics: (t0, R0_base, theta0, delta) -> all_coords [P, na, 3].

    Returns:
        coords: [P, na, 3] all atom coordinates (including polar Hs for Vina grid/intra)
        R_root: [P, 3, 3] updated root rotation matrices
        theta:  [P, nt] updated torsion angles
    """
    P = t0.size(0)
    dtype, device = delta.dtype, delta.device
    dt = delta[:, :3]
    dr = delta[:, 3:6]
    dth = delta[:, 6:] if tree.n_tors > 0 else delta[:, 6:6]

    t_root = t0.to(dtype) + dt
    R_root = torch.matmul(_rodrigues(dr), R0_base.to(dtype))
    theta = theta0.to(dtype) + dth

    r_orig = [t_root]
    r_mat = [R_root]
    ro_t = tree.rel_orig.to(dtype)
    ra_t = tree.rel_axis.to(dtype)

    for r in range(1, tree.n_rigid):
        par = tree.parents[r]
        Rp = r_mat[par]
        op = r_orig[par]
        orig_r = op + torch.matmul(Rp, ro_t[r])
        axis_w = torch.matmul(Rp, ra_t[r])
        dR = _axis_angle_rotmat(axis_w, theta[:, r - 1])
        R_r = torch.matmul(dR, Rp)
        r_orig.append(orig_r)
        r_mat.append(R_r)

    # Stack [P, nr, 3] and [P, nr, 3, 3] and transform all atoms in one vectorized op!
    orig_all = torch.stack(r_orig, dim=1)  # [P, nr, 3]
    mat_all = torch.stack(r_mat, dim=1)    # [P, nr, 3, 3]
    a2r = tree.atom_to_rigid
    atom_orig = orig_all[:, a2r, :]                                       # [P, na, 3]
    atom_mat = mat_all[:, a2r, :, :]                                      # [P, na, 3, 3]
    loc = tree.local_xyz.to(dtype).unsqueeze(0).unsqueeze(-1)             # [1, na, 3, 1]
    coords = atom_orig + torch.matmul(atom_mat, loc).squeeze(-1)          # [P, na, 3]
    return coords, R_root, theta


def vina_energy_batch(
    coords: torch.Tensor,     # [P, na, 3]
    tree: LigandTorsionTree,
    g32: torch.Tensor,        # [19, ni, nj, nk] float32
    init_xyz: tuple[float, float, float],
    spacing: float,
    slope: float = 1e6,
    v_cap: float = 1000.0,
) -> torch.Tensor:
    """Exact differentiable AutoDock Vina energy (receptor grid + intra-ligand pairs) [P]."""
    P = coords.size(0)
    dtype, device = coords.dtype, coords.device
    _, ni, nj, nk = g32.shape
    ix, iy, iz = init_xyz
    inv_sp = 1.0 / spacing

    # 1. Intermolecular Vina trilinear grid lookup (matches eval_grid_pt_prod bit-exact!)
    valid_mask = tree.xs < 19
    if valid_mask.any():
        c_val = coords[:, valid_mask, :]                  # [P, nv, 3]
        xs_val = tree.xs[valid_mask]                      # [nv]
        fx = (c_val[..., 0] - ix) * inv_sp
        fy = (c_val[..., 1] - iy) * inv_sp
        fz = (c_val[..., 2] - iz) * inv_sp

        # Exact out-of-box linear penalty
        dm_x, dm_y, dm_z = float(ni - 1), float(nj - 1), float(nk - 1)
        pen = (
            F.relu(-fx) + F.relu(fx - dm_x)
            + F.relu(-fy) + F.relu(fy - dm_y)
            + F.relu(-fz) + F.relu(fz - dm_z)
        ) * (spacing * slope)

        fx_c = fx.clamp(0.0, dm_x - 1e-4)
        fy_c = fy.clamp(0.0, dm_y - 1e-4)
        fz_c = fz.clamp(0.0, dm_z - 1e-4)
        x0 = fx_c.long()
        y0 = fy_c.long()
        z0 = fz_c.long()
        sx = fx_c - x0.to(dtype)
        sy = fy_c - y0.to(dtype)
        sz = fz_c - z0.to(dtype)
        omx, omy, omz = 1.0 - sx, 1.0 - sy, 1.0 - sz

        xs_b = xs_val.unsqueeze(0).expand(P, -1)
        g_t = g32.to(dtype)
        f000 = g_t[xs_b, x0, y0, z0]
        f001 = g_t[xs_b, x0, y0, z0 + 1]
        f010 = g_t[xs_b, x0, y0 + 1, z0]
        f011 = g_t[xs_b, x0, y0 + 1, z0 + 1]
        f100 = g_t[xs_b, x0 + 1, y0, z0]
        f101 = g_t[xs_b, x0 + 1, y0, z0 + 1]
        f110 = g_t[xs_b, x0 + 1, y0 + 1, z0]
        f111 = g_t[xs_b, x0 + 1, y0 + 1, z0 + 1]

        c00 = f000 * omx + f100 * sx
        c01 = f001 * omx + f101 * sx
        c10 = f010 * omx + f110 * sx
        c11 = f011 * omx + f111 * sx
        e_pt = (c00 * omy + c10 * sy) * omz + (c01 * omy + c11 * sy) * sz
        # Exact Vina curl
        e_pt = torch.where(e_pt > 0.0, e_pt * (v_cap / (v_cap + e_pt)), e_pt)
        e_inter = (e_pt + pen).sum(dim=1)
    else:
        e_inter = torch.zeros(P, dtype=dtype, device=device)

    # 2. Intramolecular Vina pairs
    if tree.pair_a.numel() > 0:
        ca = coords[:, tree.pair_a, :]
        cb = coords[:, tree.pair_b, :]
        r2 = ((cb - ca) ** 2).sum(dim=-1)
        in_cut = r2 < (VINA_CUTOFF * VINA_CUTOFF)
        r = torch.sqrt(r2.clamp_min(1e-12))
        d = r - tree.pair_ropt.to(dtype).unsqueeze(0)
        e = W_GAUSS1 * torch.exp(-4.0 * d * d) + W_GAUSS2 * torch.exp(-0.25 * (d - 3.0) ** 2)
        e = e + torch.where(d < 0.0, W_REPULSE * d * d, torch.zeros_like(d))

        fl = tree.pair_flags.unsqueeze(0)
        is_hyd = (fl & 1) != 0
        hyd_e = torch.where(d <= 0.5, torch.full_like(d, W_HYDRO),
                            torch.where(d < 1.5, W_HYDRO * (1.5 - d), torch.zeros_like(d)))
        e = e + torch.where(is_hyd, hyd_e, torch.zeros_like(d))

        is_hb = (fl & 2) != 0
        hb_e = torch.where(d <= -0.7, torch.full_like(d, W_HBOND),
                           torch.where(d < 0.0, W_HBOND * (-d / 0.7), torch.zeros_like(d)))
        e = e + torch.where(is_hb, hb_e, torch.zeros_like(d))

        e = torch.where(e > 0.0, e * (v_cap / (v_cap + e)), e)
        e = torch.where(in_cut, e, torch.zeros_like(e))
        e_intra = e.sum(dim=1)
    else:
        e_intra = torch.zeros(P, dtype=dtype, device=device)

    return e_inter + e_intra


def genscore_smooth_energy_batch(
    heavy_xyz: torch.Tensor,   # [P, N_l, 3]
    pi: torch.Tensor,          # [N_l, N_t, G]
    sigma: torch.Tensor,       # [N_l, N_t, G]
    mu: torch.Tensor,          # [N_l, N_t, G]
    pos_clean: torch.Tensor,   # [N_t, M, 3] (padded slots set to 1e4)
    dist_thresh: float = 5.0,
    taper_width: float = 0.5,
    softmin_beta: float = 20.0,
) -> torch.Tensor:
    """Smooth C^1 negative GenScore potential -E_GenScore(heavy_xyz) [P] for gradient refinement.

    Uses smooth softmin over residue atoms (beta=20 A^-1 -> <0.03 A from exact min, C^inf smooth)
    and a C^1 cubic Hermite switching taper on [dist_thresh - taper_width, dist_thresh]
    so L-BFGS/Adam never hits a cutoff discontinuity at 5.0 A.
    """
    dtype = heavy_xyz.dtype
    P, N_l, _ = heavy_xyz.shape
    N_t, M, _ = pos_clean.shape

    Y = pos_clean.to(dtype).reshape(N_t * M, 3)  # [N_t*M, 3]
    d_all = torch.cdist(heavy_xyz, Y.unsqueeze(0).expand(P, -1, -1)).view(P, N_l, N_t, M)  # [P, N_l, N_t, M]

    if softmin_beta > 0.0:
        # Numerically stable softmin: d_min - (1/beta) * log(sum exp(-beta*(d - d_min)))
        d_min = d_all.min(dim=-1, keepdim=True).values
        d = d_min.squeeze(-1) - (1.0 / softmin_beta) * torch.log(
            torch.exp(-softmin_beta * (d_all - d_min)).sum(dim=-1).clamp_min(1e-30)
        )
    else:
        d = d_all.min(dim=-1).values

    # Gaussian mixture PDF [P, N_l, N_t]
    inv_sig = 1.0 / sigma.to(dtype).unsqueeze(0)
    z = (d.unsqueeze(-1) - mu.to(dtype).unsqueeze(0)) * inv_sig
    pdf = (pi.to(dtype).unsqueeze(0) * inv_sig * 0.3989422804014327) * torch.exp(-0.5 * z * z)
    prob = pdf.sum(dim=-1)

    # C^1 smoothstep switching taper over [r_on, r_off] = [dist_thresh - taper_width, dist_thresh]
    r_on = dist_thresh - taper_width
    t = ((d - r_on) / max(taper_width, 1e-6)).clamp(0.0, 1.0)
    w = 1.0 - t * t * (3.0 - 2.0 * t)
    return -(prob * w).sum(dim=(1, 2))


def steric_clash_barrier_batch(
    heavy_xyz: torch.Tensor,   # [P, nh, 3]
    rec_xyz: torch.Tensor,     # [n_rec, 3]
    rec_rad: torch.Tensor,     # [n_rec]
    lig_rad: torch.Tensor,     # [nh]
    ratio_thresh: float = 0.80,
    weight: float = 50.0,
) -> torch.Tensor:
    """Smooth quadratic steric-clash wall enforcing PoseBusters physical validity (d >= 0.75*(r_i+r_j))."""
    P = heavy_xyz.size(0)
    d = torch.cdist(heavy_xyz, rec_xyz.unsqueeze(0).expand(P, -1, -1))  # [P, nh, n_rec]
    min_allowed = ratio_thresh * (lig_rad.view(1, -1, 1) + rec_rad.view(1, 1, -1))
    overlap = F.relu(min_allowed - d)
    return weight * (overlap * overlap).sum(dim=(1, 2))


def refine_poses_torsion_tree(
    init_confs: torch.Tensor,          # [P, 7 + max_t] float32
    tree: LigandTorsionTree,
    g32: torch.Tensor,                 # [19, ni, nj, nk] float32
    init_xyz: tuple[float, float, float],
    spacing: float,
    ext_energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    lambda_vina: float = 2.0,
    n_steps: int = 50,
    lr: float = 0.06,
    max_trans: float = 2.0,
    max_rot: float = 0.6,
    max_tors: float = 0.8,
    rec_xyz: torch.Tensor | None = None,
    rec_rad: torch.Tensor | None = None,
    lig_rad: torch.Tensor | None = None,
    clash_ratio: float = 0.80,
    clash_weight: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU torsion-tree gradient refinement of P poses simultaneously.

    Minimizes:
        L(delta) = ext_energy_fn(heavy_xyz) + lambda_vina * E_Vina(all_xyz)
    with per-pose best-energy tracking so no pose ever degrades.

    Returns:
        best_confs:     [P, 7 + max_t] refined torsion-tree conformations
        best_heavy_xyz: [P, nh, 3] refined heavy-atom coordinates
        best_vina:      [P] exact refined Vina energy
    """
    device = init_confs.device
    P = init_confs.size(0)
    nt = tree.n_tors

    t0 = init_confs[:, :3].detach().clone()
    q0 = init_confs[:, 3:7].detach().clone()
    R0_base = _quat_to_rotmat(q0)
    theta0 = init_confs[:, 7 : 7 + nt].detach().clone() if nt > 0 else torch.empty((P, 0), device=device)

    delta = torch.zeros((P, 6 + nt), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    best_loss: torch.Tensor | None = None
    best_vina: torch.Tensor | None = None
    best_delta = delta.detach().clone()
    v_init: torch.Tensor | None = None

    for step in range(n_steps + 1):
        cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(step, n_steps) / max(n_steps, 1))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        coords, _, _ = forward_kinematics_batch(tree, t0, R0_base, theta0, delta)
        h_xyz = coords[:, tree.heavy_idx, :]
        v_e = vina_energy_batch(coords, tree, g32, init_xyz, spacing)
        ext_e = ext_energy_fn(h_xyz) if ext_energy_fn is not None else torch.zeros_like(v_e)
        if rec_xyz is not None and rec_rad is not None and lig_rad is not None and clash_weight > 0.0:
            c_e = steric_clash_barrier_batch(h_xyz, rec_xyz, rec_rad, lig_rad, clash_ratio, clash_weight)
        else:
            c_e = torch.zeros_like(v_e)
        per_pose_loss = ext_e + lambda_vina * v_e + c_e

        with torch.no_grad():
            if step == 0:
                v_init = v_e.detach().clone()
                best_loss = per_pose_loss.detach().clone()
                best_vina = v_e.detach().clone()
                best_delta = delta.detach().clone()
            else:
                phys_ok = v_e <= torch.clamp_min(v_init + 2.0, 0.0)
                improved = (per_pose_loss < best_loss) & phys_ok & torch.isfinite(per_pose_loss)
                if improved.any():
                    best_loss = torch.where(improved, per_pose_loss.detach(), best_loss)
                    best_vina = torch.where(improved, v_e.detach(), best_vina)
                    best_delta = torch.where(improved.unsqueeze(-1), delta.detach(), best_delta)

        if step == n_steps:
            break

        per_pose_loss.sum().backward()
        with torch.no_grad():
            g = delta.grad
            if g is not None:
                g_nan = torch.isnan(g) | torch.isinf(g)
                if g_nan.any():
                    g[g_nan] = 0.0
                gnorm = g.norm(dim=1, keepdim=True).clamp_min(1e-8)
                g.mul_((10.0 / gnorm).clamp_max(1.0))

        opt.step()
        with torch.no_grad():
            delta[:, :3].clamp_(-max_trans, max_trans)
            delta[:, 3:6].clamp_(-max_rot, max_rot)
            if nt > 0:
                delta[:, 6:].clamp_(-max_tors, max_tors)

    with torch.no_grad():
        best_coords, best_R, best_theta = forward_kinematics_batch(tree, t0, R0_base, theta0, best_delta)
        best_heavy = best_coords[:, tree.heavy_idx, :].contiguous()
        best_confs = init_confs.clone()
        best_confs[:, :3] = t0 + best_delta[:, :3]
        best_confs[:, 3:7] = _rotmat_to_quat(best_R)
        if nt > 0:
            # Wrap angles into [-pi, pi]
            best_confs[:, 7 : 7 + nt] = torch.remainder(best_theta + math.pi, 2.0 * math.pi) - math.pi

    return best_confs, best_heavy, best_vina
