// AccurateVinaCUDA Engine (accurate_vina_cuda.cu)
// High-accuracy, high-throughput GPU docking & refinement engine:
//   1. accurate_vina_mc_kernel: LBFGS_M=8, DOF-adaptive depth (base + dpr*nt), flexible MC moves
//      (balanced rigid + crankshaft + coupled), smart early-polish skip, high-occupancy 1-lig dispatch.
//   2. cluster_and_expand_accurate_kernel: GPU-native pooled cross-seed RMSD clustering with
//      warp-parallel distance check, energy_range cutoff, and Vina <= 0 physical clash filter.
//   3. refine_genscore_vina_cuda_kernel: Warp-parallel (32 threads/pose) fused 50-step cosine-Adam
//      torsion-tree refiner with exact analytical Vina grid + intra + smooth GenScore MDN + PB steric wall.

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#define NUM_XS_TYPES 19
#define M_PI_F 3.14159265358979323846f
#define INV_SQRT_2PI 0.3989422804014327f
#define EPS_FL 1e-6f

#define W_GAUSS1   (-0.035579f)
#define W_GAUSS2   (-0.005156f)
#define W_REPULSE  ( 0.840245f)
#define W_HYDRO    (-0.035069f)
#define W_HBOND    (-0.587439f)
#define VINA_CUTOFF    8.0f
#define VINA_CUTOFF_SQ 64.0f

#define DLUT_N        512
#define DLUT_MIN      (-4.0f)
#define DLUT_INV_STEP (51.2f)

struct __align__(8) IntraPair {
    uint8_t a;
    uint8_t b;
    uint8_t flags;
    uint8_t pad;
    float r_opt;
};

struct LigandDesc {
    int atom_off;
    int n_atoms;
    int n_heavy;
    int rigid_off;
    int n_rigid;
    int pair_off;
    int n_pairs;
    int heavy_off;
    float gyration_r;
    int seed_id;
};

struct VinaGridDesc {
    const float* data;
    int ni, nj, nk;
    int njk;
    size_t nijk;
    float init_x, init_y, init_z;
    float factor_x, factor_y, factor_z;
    float factor_inv_x, factor_inv_y, factor_inv_z;
    float dim_m1_x, dim_m1_y, dim_m1_z;
    float slope;
};

__device__ __forceinline__ void quat_norm(float q[4]) {
    float inv = rsqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3] + 1e-20f);
    q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
}

__device__ __forceinline__ void quat_mul(const float a[4], const float b[4], float out[4]) {
    float w = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    float x = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    float y = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    float z = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
    out[0] = w; out[1] = x; out[2] = y; out[3] = z;
}

__device__ __forceinline__ void quat_to_rotmat(const float q[4], float R[9]) {
    float a=q[0], b=q[1], c=q[2], d=q[3];
    float aa=a*a, ab=a*b, ac=a*c, ad=a*d, bb=b*b, bc=b*c, bd=b*d, cc=c*c, cd=c*d, dd=d*d;
    R[0]=aa+bb-cc-dd; R[1]=2.0f*(-ad+bc); R[2]=2.0f*(ac+bd);
    R[3]=2.0f*(ad+bc); R[4]=aa-bb+cc-dd; R[5]=2.0f*(-ab+cd);
    R[6]=2.0f*(-ac+bd); R[7]=2.0f*(ab+cd); R[8]=aa-bb-cc+dd;
}

__device__ __forceinline__ void axis_angle_to_quat(const float axis[3], float ang, float q[4]) {
    float h = 0.5f * ang;
    float s, c; __sincosf(h, &s, &c);
    q[0] = c; q[1] = axis[0]*s; q[2] = axis[1]*s; q[3] = axis[2]*s;
}

__device__ __forceinline__ void rotvec_to_quat(float rx, float ry, float rz, float q[4]) {
    float n2 = rx*rx + ry*ry + rz*rz;
    if (n2 < 1e-12f) { q[0]=1.0f; q[1]=0.5f*rx; q[2]=0.5f*ry; q[3]=0.5f*rz; quat_norm(q); return; }
    float n = sqrtf(n2), h = 0.5f * n, s, c; __sincosf(h, &s, &c);
    float inv = s / n;
    q[0] = c; q[1] = rx*inv; q[2] = ry*inv; q[3] = rz*inv;
}

__device__ __forceinline__ float norm_angle(float x) {
    x = fmodf(x + M_PI_F, 2.0f * M_PI_F);
    if (x < 0.0f) x += 2.0f * M_PI_F;
    return x - M_PI_F;
}

__device__ __forceinline__ void curl_deriv(float &e, float deriv[3], float v) {
    if (e > 0.0f && v < 1e5f) {
        float tmp = (v < EPS_FL) ? 0.0f : (v / (v + e));
        e *= tmp;
        float t2 = tmp * tmp;
        deriv[0] *= t2; deriv[1] *= t2; deriv[2] *= t2;
    }
}

__device__ __forceinline__ float curl_e_only(float e, float v) {
    if (e > 0.0f && v < 1e5f) {
        float tmp = (v < EPS_FL) ? 0.0f : (v / (v + e));
        return e * tmp;
    }
    return e;
}

__device__ __forceinline__ float eval_grid_pt_acc(
    const VinaGridDesc& gd, int xs, float ax, float ay, float az,
    float v_cap, float deriv[3], float &raw_e_acc
) {
    float fx = (ax - gd.init_x) * gd.factor_x;
    float fy = (ay - gd.init_y) * gd.factor_y;
    float fz = (az - gd.init_z) * gd.factor_z;
    int rx = 0, ry = 0, rz = 0;
    float penalty = 0.0f;
    if (fx < 0.0f) { rx = -1; penalty += -fx * gd.factor_inv_x; fx = 0.0f; }
    else if (fx >= gd.dim_m1_x) { rx = 1; penalty += (fx - gd.dim_m1_x) * gd.factor_inv_x; fx = gd.dim_m1_x - 1e-4f; }
    if (fy < 0.0f) { ry = -1; penalty += -fy * gd.factor_inv_y; fy = 0.0f; }
    else if (fy >= gd.dim_m1_y) { ry = 1; penalty += (fy - gd.dim_m1_y) * gd.factor_inv_y; fy = gd.dim_m1_y - 1e-4f; }
    if (fz < 0.0f) { rz = -1; penalty += -fz * gd.factor_inv_z; fz = 0.0f; }
    else if (fz >= gd.dim_m1_z) { rz = 1; penalty += (fz - gd.dim_m1_z) * gd.factor_inv_z; fz = gd.dim_m1_z - 1e-4f; }
    penalty *= gd.slope;
    int x0 = (int)fx, y0 = (int)fy, z0 = (int)fz;
    float sx = fx - (float)x0, sy = fy - (float)y0, sz = fz - (float)z0;
    float omx = 1.0f - sx, omy = 1.0f - sy, omz = 1.0f - sz;
    const float* g = gd.data + (size_t)xs * gd.nijk;
    int b00 = x0 * gd.njk + y0 * gd.nk + z0;
    int b01 = b00 + gd.nk, b10 = b00 + gd.njk, b11 = b10 + gd.nk;
    float f000=__ldg(g+b00), f001=__ldg(g+b00+1), f010=__ldg(g+b01), f011=__ldg(g+b01+1);
    float f100=__ldg(g+b10), f101=__ldg(g+b10+1), f110=__ldg(g+b11), f111=__ldg(g+b11+1);
    float c00=f000*omx+f100*sx, c01=f001*omx+f101*sx, c10=f010*omx+f110*sx, c11=f011*omx+f111*sx;
    float c0=c00*omy+c10*sy, c1=c01*omy+c11*sy;
    float f = c0*omz + c1*sz;
    raw_e_acc += curl_e_only(f, 1000.0f) + penalty;
    float grad[3];
    grad[0]=((f100-f000)*omy+(f110-f010)*sy)*omz+((f101-f001)*omy+(f111-f011)*sy)*sz;
    grad[1]=(c10-c00)*omz+(c11-c01)*sz;
    grad[2]=c1-c0;
    curl_deriv(f, grad, v_cap);
    deriv[0]=(rx==0 ? gd.factor_x*grad[0] : 0.0f)+gd.slope*(float)rx;
    deriv[1]=(ry==0 ? gd.factor_y*grad[1] : 0.0f)+gd.slope*(float)ry;
    deriv[2]=(rz==0 ? gd.factor_z*grad[2] : 0.0f)+gd.slope*(float)rz;
    return f + penalty;
}

__device__ __forceinline__ float eval_vina_pair_lut_acc(
    float r2, float r_opt, uint8_t flags, float v_cap,
    float rx, float ry, float rz, const float2* __restrict__ s_dlut,
    float f_out[3], float &raw_e_acc
) {
    float inv_r = rsqrtf(r2 + 1e-12f);
    float r = r2 * inv_r;
    float d = r - r_opt;
    float t = (d - DLUT_MIN) * DLUT_INV_STEP;
    int idx = (int)t;
    if (idx < 0) idx = 0; else if (idx >= DLUT_N - 1) idx = DLUT_N - 2;
    float frac = t - (float)idx;
    float2 v0 = s_dlut[idx], v1 = s_dlut[idx + 1];
    float e = v0.x + frac * (v1.x - v0.x);
    float dedr = v0.y + frac * (v1.y - v0.y);
    if (d < 0.0f) { e += W_REPULSE * d * d; dedr += (2.0f * W_REPULSE) * d; }
    if (flags & 1u) { if (d <= 0.5f) e += W_HYDRO; else if (d < 1.5f) { e += W_HYDRO * (1.5f - d); dedr += -W_HYDRO; } }
    if (flags & 2u) { if (d <= -0.7f) e += W_HBOND; else if (d < 0.0f) { e += W_HBOND * (-d / 0.7f); dedr += W_HBOND * (-1.0f / 0.7f); } }
    raw_e_acc += curl_e_only(e, 1000.0f);
    float dor = dedr * inv_r;
    f_out[0] = rx * dor; f_out[1] = ry * dor; f_out[2] = rz * dor;
    curl_deriv(e, f_out, v_cap);
    return e;
}

#define LOG2E_F 1.4426950408889634f

__device__ __forceinline__ float eval_vina_pair_exp2f_acc(
    float r2, float r_opt, uint8_t flags, float v_cap,
    float rx, float ry, float rz,
    float f_out[3], float &raw_e_acc
) {
    float inv_r = rsqrtf(r2 + 1e-12f);
    float r = r2 * inv_r;
    float d = r - r_opt;
    float g1 = exp2f((-4.0f * LOG2E_F) * d * d);
    float dm3 = d - 3.0f;
    float g2 = exp2f((-0.25f * LOG2E_F) * dm3 * dm3);
    float e = W_GAUSS1 * g1 + W_GAUSS2 * g2;
    float dedr = W_GAUSS1 * (-8.0f * d * g1) + W_GAUSS2 * (-0.5f * dm3 * g2);
    if (d < 0.0f) { e += W_REPULSE * d * d; dedr += (2.0f * W_REPULSE) * d; }
    if (flags & 1u) { if (d <= 0.5f) e += W_HYDRO; else if (d < 1.5f) { e += W_HYDRO * (1.5f - d); dedr += -W_HYDRO; } }
    if (flags & 2u) { if (d <= -0.7f) e += W_HBOND; else if (d < 0.0f) { e += W_HBOND * (-d / 0.7f); dedr += W_HBOND * (-1.0f / 0.7f); } }
    raw_e_acc += curl_e_only(e, 1000.0f);
    float dor = dedr * inv_r;
    f_out[0] = rx * dor; f_out[1] = ry * dor; f_out[2] = rz * dor;
    curl_deriv(e, f_out, v_cap);
    return e;
}

// ============================================================================
// PART 1: ACCURATE VINA MC + L-BFGS(M=8) KERNEL
// ============================================================================
__device__ __forceinline__ int float_to_ord(float f) {
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ord_to_float(int u) {
    int i = (u >= 0) ? u : (u ^ 0x7fffffff);
    return __int_as_float(i);
}

template<int MAX_A, int MAX_T, int MAX_R, int MAX_P, int LBFGS_M>
__global__ void accurate_vina_mc_kernel(
    const VinaGridDesc gd,
    const LigandDesc* __restrict__ lig_descs,
    const float* __restrict__ all_local_xyz, const uint8_t* __restrict__ all_xs,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis, const IntraPair* __restrict__ all_pairs,
    int n_ligands, int chains_per_lig, int base_search_depth, int depth_per_rot,
    int bfgs_explore_steps, int bfgs_polish_steps, int ls_trials,
    float v_grid_exp, float polish_raw_margin,
    int mutate_mode, float temp_init, float temp_final,
    int pol_start, int fast_exp, float mid_frac1, float prune_margin1, float mid_frac2, float prune_margin2,
    int* __restrict__ g_lig_next_chain, int* __restrict__ g_lig_best_ord,
    unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    float* __restrict__ out_energies, float* __restrict__ out_confs
) {
    int lig_idx = blockIdx.x;
    if (lig_idx >= n_ligands) return;
    int tid = threadIdx.x;

    __shared__ LigandDesc s_desc;
    __shared__ float s_local_xyz[MAX_A][3];
    __shared__ uint8_t s_xs[MAX_A], s_atom_rigid[MAX_A];
    __shared__ int s_parent[MAX_R], s_abeg[MAX_R], s_aend[MAX_R];
    __shared__ float s_rel_orig[MAX_R][3], s_rel_axis[MAX_R][3];
    __shared__ IntraPair s_pairs[MAX_P];
    __shared__ float2 s_dlut[DLUT_N];

    if (tid == 0) { s_desc = lig_descs[lig_idx]; }
    for (int i = tid; i < DLUT_N; i += blockDim.x) {
        float d = DLUT_MIN + (float)i * (1.0f / DLUT_INV_STEP);
        float g1 = __expf(-4.0f * d * d), dm3 = d - 3.0f, g2 = __expf(-0.25f * dm3 * dm3);
        s_dlut[i].x = W_GAUSS1 * g1 + W_GAUSS2 * g2;
        s_dlut[i].y = W_GAUSS1 * (-8.0f * d * g1) + W_GAUSS2 * (-0.5f * dm3 * g2);
    }
    __syncthreads();

    int na = s_desc.n_atoms, nr = s_desc.n_rigid, nt = nr - 1, np = s_desc.n_pairs;
    if (na <= 0 || na > MAX_A || nr <= 0 || nr > MAX_R || nt > MAX_T || np > MAX_P) return;

    for (int i = tid; i < na; i += blockDim.x) {
        int g = s_desc.atom_off + i;
        s_local_xyz[i][0]=all_local_xyz[3*g+0]; s_local_xyz[i][1]=all_local_xyz[3*g+1]; s_local_xyz[i][2]=all_local_xyz[3*g+2];
        s_xs[i]=all_xs[g];
    }
    for (int r = tid; r < nr; r += blockDim.x) {
        int g = s_desc.rigid_off + r;
        s_parent[r]=all_rigid_parent[g]; int ab=all_atom_begin[g], ae=all_atom_end[g];
        s_abeg[r]=ab; s_aend[r]=ae;
        s_rel_orig[r][0]=all_rel_origin[3*g+0]; s_rel_orig[r][1]=all_rel_origin[3*g+1]; s_rel_orig[r][2]=all_rel_origin[3*g+2];
        s_rel_axis[r][0]=all_rel_axis[3*g+0];   s_rel_axis[r][1]=all_rel_axis[3*g+1];   s_rel_axis[r][2]=all_rel_axis[3*g+2];
        for (int a = ab; a < ae; ++a) s_atom_rigid[a]=(uint8_t)r;
    }
    for (int p = tid; p < np; p += blockDim.x) s_pairs[p]=all_pairs[s_desc.pair_off+p];
    __syncthreads();

    const int D = 6 + nt;
    const int eff_depth = base_search_depth + depth_per_rot * nt;
    const int anneal_steps = max(1, (eff_depth * 35) / 100);
    const int mid_step1 = (mid_frac1 > 0.0f) ? max(pol_start + 2, (int)((float)eff_depth * mid_frac1)) : 0;
    const int mid_step2 = (mid_frac2 > 0.0f) ? max(mid_step1 + 4, (int)((float)eff_depth * mid_frac2)) : 0;
    const int auto_exp = (fast_exp > 0)
        ? min(40, max(18, (25 + na + nt) / 2))
        : min(64, max(24, (30 + na + 2 * nt) / 2));
    const int auto_pol = (fast_exp > 0)
        ? min(64, max(28, (36 + na + 2 * nt) / 2))
        : min(80, max(32, (40 + na + 2 * nt) / 2));
    const int n_exp = (bfgs_explore_steps > 0) ? bfgs_explore_steps : auto_exp;
    const int n_pol = (bfgs_polish_steps > 0) ? bfgs_polish_steps : auto_pol;
    const int min_bfgs_it = (fast_exp > 0) ? 6 : 8;
    const float bfgs_df_tol = (fast_exp > 0) ? 2e-3f : 1e-3f;
    const float gr = fmaxf(s_desc.gyration_r, 0.5f);
    const size_t seed_lig = (size_t)s_desc.seed_id;
    int* lig_best_arr = g_lig_best_ord ? (g_lig_best_ord + lig_idx * 9) : nullptr;

    float cur_conf[7+MAX_T], best_conf[7+MAX_T], x[7+MAX_T], x_orig[7+MAX_T], x_eval[7+MAX_T];
    float g[6+MAX_T], g_eval[6+MAX_T], p_dir[6+MAX_T];
    float l_s[LBFGS_M][6+MAX_T], l_y[LBFGS_M][6+MAX_T], l_rho[LBFGS_M];
    int l_cnt = 0, l_head = 0; float l_gamma = 1.0f;
    float coords[MAX_A][3], r_orig[MAX_R][3], r_axis[MAX_R][3], r_quat[MAX_R][4];
    curandStatePhilox4_32_10_t rng;

    auto conf_inc = [&](const float base[7+MAX_T], const float dir[6+MAX_T], float a, float dst[7+MAX_T]) {
        dst[0]=base[0]+a*dir[0]; dst[1]=base[1]+a*dir[1]; dst[2]=base[2]+a*dir[2];
        float dq[4]; rotvec_to_quat(a*dir[3], a*dir[4], a*dir[5], dq);
        quat_mul(dq, &base[3], &dst[3]); quat_norm(&dst[3]);
        for (int t = 0; t < nt; ++t) dst[7+t] = norm_angle(base[7+t] + a*dir[6+t]);
    };

    auto rand_ball = [&](float &sx, float &sy, float &sz, float &sw) {
        while (true) {
            float4 r4 = curand_uniform4(&rng);
            sx=(r4.x-0.5f)*2.0f; sy=(r4.y-0.5f)*2.0f; sz=(r4.z-0.5f)*2.0f; sw=r4.w;
            if (sx*sx + sy*sy + sz*sz < 1.0f) break;
        }
    };

    auto mutate_into_x = [&](int step_idx) {
        for (int i = 0; i < 7 + nt; ++i) x[i] = cur_conf[i];
        float sx, sy, sz, sw;
        rand_ball(sx, sy, sz, sw);
        if (mutate_mode == 0 || nt == 0) {
            int which = curand(&rng) % (2 + nt);
            if (which == 0) { x[0]+=2.0f*sx; x[1]+=2.0f*sy; x[2]+=2.0f*sz; }
            else if (which == 1) {
                float fac = 2.0f / gr, dq[4]; rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
                float qold[4] = {x[3], x[4], x[5], x[6]};
                quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
            } else {
                x[7 + (which - 2)] = (sw - 0.5f) * 2.0f * M_PI_F;
            }
            return;
        }

        float p_rigid = fmaxf(0.40f, 2.0f / (float)(2 + nt));
        float u = curand_uniform(&rng);
        if (u < 0.5f * p_rigid) {
            float amp = (step_idx < anneal_steps && sw < 0.25f) ? 3.5f : 2.0f;
            x[0] += amp * sx; x[1] += amp * sy; x[2] += amp * sz;
        } else if (u < p_rigid) {
            float fac = 2.0f / gr, dq[4];
            rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
            float qold[4] = {x[3], x[4], x[5], x[6]};
            quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
        } else {
            float v = curand_uniform(&rng);
            if (nt >= 4 && v < 0.35f) {
                int k = (nt >= 12) ? 3 : 2;
                float4 n4 = curand_normal4(&rng);
                float ns[3] = {n4.x, n4.y, n4.z};
                for (int j = 0; j < k; ++j) {
                    int t = curand(&rng) % nt;
                    x[7 + t] = norm_angle(x[7 + t] + 0.55f * ns[j]);
                }
            } else if (nt >= 4 && v < 0.55f) {
                if (sw < 0.5f) {
                    x[0] += 1.0f * sx; x[1] += 1.0f * sy; x[2] += 1.0f * sz;
                } else {
                    float fac = 0.6f / gr, dq[4];
                    rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
                    float qold[4] = {x[3], x[4], x[5], x[6]};
                    quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
                }
                int t = curand(&rng) % nt;
                x[7 + t] = (curand_uniform(&rng) - 0.5f) * 2.0f * M_PI_F;
            } else {
                int t = curand(&rng) % nt;
                x[7 + t] = (sw - 0.5f) * 2.0f * M_PI_F;
            }
        }
    };

    int chain_local = atomicAdd(&g_lig_next_chain[lig_idx], 1);
    int state = (chain_local < chains_per_lig) ? 0 : 2;
    int mc_step=0, bfgs_step=0, ls_tr=0, bfgs_max_it=n_exp, phase=0;
    float v_intra=10.0f, v_grid=v_grid_exp, f_orig=1e30f, f0=1e30f, f0_raw=1e30f, f_orig_raw=1e30f;
    float pg=0.0f, alpha=1.0f, cur_e=1e30f, best_e=1e30f;

    auto init_new_chain = [&](int cloc) {
        size_t gchain = seed_lig * (size_t)chains_per_lig + (size_t)cloc;
        curand_init(base_seed, gchain, 0, &rng);
        float4 u4 = curand_uniform4(&rng);
        cur_conf[0]=box_cx+(u4.x-0.5f)*box_sx; cur_conf[1]=box_cy+(u4.y-0.5f)*box_sy; cur_conf[2]=box_cz+(u4.z-0.5f)*box_sz;
        float4 qn = curand_normal4(&rng);
        cur_conf[3]=qn.x; cur_conf[4]=qn.y; cur_conf[5]=qn.z; cur_conf[6]=qn.w; quat_norm(&cur_conf[3]);
        for (int t = 0; t < nt; ++t) cur_conf[7+t] = (curand_uniform(&rng) - 0.5f) * 2.0f * M_PI_F;
        for (int i = 0; i < 7 + nt; ++i) best_conf[i] = cur_conf[i];
        mc_step=0; bfgs_step=0; ls_tr=0; bfgs_max_it=n_exp; phase=0; state=0;
        v_intra=10.0f; v_grid=v_grid_exp; f_orig=1e30f; f0=1e30f; f0_raw=1e30f; f_orig_raw=1e30f;
        pg=0.0f; alpha=1.0f; cur_e=1e30f; best_e=1e30f;
        mutate_into_x(0);
        for (int i = 0; i < 7 + nt; ++i) x_eval[i] = x[i];
    };

    if (state != 2) init_new_chain(chain_local);

    while (__any_sync(0xffffffff, state != 2)) {
        if (state != 2) {
            float eval_e = 0.0f, eval_raw_e = 0.0f;
            {
                float R_cur[9], R_par[9], p_node[MAX_R][3], o_node[MAX_R][3];
                r_orig[0][0]=x_eval[0]; r_orig[0][1]=x_eval[1]; r_orig[0][2]=x_eval[2];
                r_quat[0][0]=x_eval[3]; r_quat[0][1]=x_eval[4]; r_quat[0][2]=x_eval[5]; r_quat[0][3]=x_eval[6];
                quat_to_rotmat(r_quat[0], R_cur);
                {
                    float px=0,py=0,pz=0,ox=0,oy=0,oz=0, rx0=r_orig[0][0], ry0=r_orig[0][1], rz0=r_orig[0][2];
                    for (int a = s_abeg[0]; a < s_aend[0]; ++a) {
                        float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                        float dx=R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz, dy=R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz, dz=R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
                        float ax=rx0+dx, ay=ry0+dy, az=rz0+dz;
                        coords[a][0]=ax; coords[a][1]=ay; coords[a][2]=az;
                        int xs=(int)s_xs[a];
                        if (xs < NUM_XS_TYPES) {
                            float f[3]; eval_e += eval_grid_pt_acc(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
                            px+=f[0]; py+=f[1]; pz+=f[2]; ox+=dy*f[2]-dz*f[1]; oy+=dz*f[0]-dx*f[2]; oz+=dx*f[1]-dy*f[0];
                        }
                    }
                    p_node[0][0]=px; p_node[0][1]=py; p_node[0][2]=pz; o_node[0][0]=ox; o_node[0][1]=oy; o_node[0][2]=oz;
                }
                int last_par = -1;
                for (int r = 1; r < nr; ++r) {
                    int par = s_parent[r];
                    if (par != last_par) { quat_to_rotmat(r_quat[par], R_par); last_par = par; }
                    float rox=s_rel_orig[r][0], roy=s_rel_orig[r][1], roz=s_rel_orig[r][2];
                    float rx0=r_orig[par][0]+R_par[0]*rox+R_par[1]*roy+R_par[2]*roz;
                    float ry0=r_orig[par][1]+R_par[3]*rox+R_par[4]*roy+R_par[5]*roz;
                    float rz0=r_orig[par][2]+R_par[6]*rox+R_par[7]*roy+R_par[8]*roz;
                    r_orig[r][0]=rx0; r_orig[r][1]=ry0; r_orig[r][2]=rz0;
                    float rax=s_rel_axis[r][0], ray=s_rel_axis[r][1], raz=s_rel_axis[r][2];
                    float axw=R_par[0]*rax+R_par[1]*ray+R_par[2]*raz;
                    float ayw=R_par[3]*rax+R_par[4]*ray+R_par[5]*raz;
                    float azw=R_par[6]*rax+R_par[7]*ray+R_par[8]*raz;
                    r_axis[r][0]=axw; r_axis[r][1]=ayw; r_axis[r][2]=azw;
                    float dq[4]; axis_angle_to_quat(r_axis[r], x_eval[7+r-1], dq);
                    quat_mul(dq, r_quat[par], r_quat[r]); quat_norm(r_quat[r]); quat_to_rotmat(r_quat[r], R_cur);
                    float px=0,py=0,pz=0,ox=0,oy=0,oz=0;
                    for (int a = s_abeg[r]; a < s_aend[r]; ++a) {
                        float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                        float dx=R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz, dy=R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz, dz=R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
                        float ax=rx0+dx, ay=ry0+dy, az=rz0+dz;
                        coords[a][0]=ax; coords[a][1]=ay; coords[a][2]=az;
                        int xs=(int)s_xs[a];
                        if (xs < NUM_XS_TYPES) {
                            float f[3]; eval_e += eval_grid_pt_acc(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
                            px+=f[0]; py+=f[1]; pz+=f[2]; ox+=dy*f[2]-dz*f[1]; oy+=dz*f[0]-dx*f[2]; oz+=dx*f[1]-dy*f[0];
                        }
                    }
                    p_node[r][0]=px; p_node[r][1]=py; p_node[r][2]=pz; o_node[r][0]=ox; o_node[r][1]=oy; o_node[r][2]=oz;
                }
                {
                    int cur_ra = -1, cur_rb = -1;
                    float pra_x=0,pra_y=0,pra_z=0, ora_x=0,ora_y=0,ora_z=0;
                    float prb_x=0,prb_y=0,prb_z=0, orb_x=0,orb_y=0,orb_z=0;
                    float roa_x=0,roa_y=0,roa_z=0, rob_x=0,rob_y=0,rob_z=0;
                    for (int p = 0; p < np; ++p) {
                        IntraPair ip = s_pairs[p];
                        int ra = (int)s_atom_rigid[ip.a], rb = (int)s_atom_rigid[ip.b];
                        if (ra != cur_ra || rb != cur_rb) {
                            if (cur_ra >= 0) {
                                p_node[cur_ra][0]-=pra_x; p_node[cur_ra][1]-=pra_y; p_node[cur_ra][2]-=pra_z;
                                o_node[cur_ra][0]-=ora_x; o_node[cur_ra][1]-=ora_y; o_node[cur_ra][2]-=ora_z;
                                p_node[cur_rb][0]+=prb_x; p_node[cur_rb][1]+=prb_y; p_node[cur_rb][2]+=prb_z;
                                o_node[cur_rb][0]+=orb_x; o_node[cur_rb][1]+=orb_y; o_node[cur_rb][2]+=orb_z;
                            }
                            cur_ra = ra; cur_rb = rb;
                            pra_x=pra_y=pra_z=ora_x=ora_y=ora_z=0.0f;
                            prb_x=prb_y=prb_z=orb_x=orb_y=orb_z=0.0f;
                            roa_x=r_orig[ra][0]; roa_y=r_orig[ra][1]; roa_z=r_orig[ra][2];
                            rob_x=r_orig[rb][0]; rob_y=r_orig[rb][1]; rob_z=r_orig[rb][2];
                        }
                        float ax=coords[ip.a][0], ay=coords[ip.a][1], az=coords[ip.a][2];
                        float bx=coords[ip.b][0], by=coords[ip.b][1], bz=coords[ip.b][2];
                        float rx=bx-ax, ry=by-ay, rz=bz-az;
                        float r2=rx*rx+ry*ry+rz*rz;
                        if (r2 < VINA_CUTOFF_SQ) {
                            float fp[3];
                            eval_e += eval_vina_pair_lut_acc(r2, ip.r_opt, ip.flags, v_intra, rx, ry, rz, s_dlut, fp, eval_raw_e);
                            pra_x+=fp[0]; pra_y+=fp[1]; pra_z+=fp[2];
                            float dax=ax-roa_x, day=ay-roa_y, daz=az-roa_z;
                            ora_x+=day*fp[2]-daz*fp[1]; ora_y+=daz*fp[0]-dax*fp[2]; ora_z+=dax*fp[1]-day*fp[0];
                            prb_x+=fp[0]; prb_y+=fp[1]; prb_z+=fp[2];
                            float dbx=bx-rob_x, dby=by-rob_y, dbz=bz-rob_z;
                            orb_x+=dby*fp[2]-dbz*fp[1]; orb_y+=dbz*fp[0]-dbx*fp[2]; orb_z+=dbx*fp[1]-dby*fp[0];
                        }
                    }
                    if (cur_ra >= 0) {
                        p_node[cur_ra][0]-=pra_x; p_node[cur_ra][1]-=pra_y; p_node[cur_ra][2]-=pra_z;
                        o_node[cur_ra][0]-=ora_x; o_node[cur_ra][1]-=ora_y; o_node[cur_ra][2]-=ora_z;
                        p_node[cur_rb][0]+=prb_x; p_node[cur_rb][1]+=prb_y; p_node[cur_rb][2]+=prb_z;
                        o_node[cur_rb][0]+=orb_x; o_node[cur_rb][1]+=orb_y; o_node[cur_rb][2]+=orb_z;
                    }
                }
                for (int r = nr - 1; r >= 1; --r) {
                    int par = s_parent[r];
                    float ppx=p_node[r][0], ppy=p_node[r][1], ppz=p_node[r][2];
                    p_node[par][0]+=ppx; p_node[par][1]+=ppy; p_node[par][2]+=ppz;
                    float dx=r_orig[r][0]-r_orig[par][0], dy=r_orig[r][1]-r_orig[par][1], dz=r_orig[r][2]-r_orig[par][2];
                    o_node[par][0]+=o_node[r][0]+(dy*ppz-dz*ppy);
                    o_node[par][1]+=o_node[r][1]+(dz*ppx-dx*ppz);
                    o_node[par][2]+=o_node[r][2]+(dx*ppy-dy*ppx);
                }
                g_eval[0]=p_node[0][0]; g_eval[1]=p_node[0][1]; g_eval[2]=p_node[0][2];
                g_eval[3]=o_node[0][0]; g_eval[4]=o_node[0][1]; g_eval[5]=o_node[0][2];
                for (int r = 1; r < nr; ++r)
                    g_eval[6+r-1]=o_node[r][0]*r_axis[r][0]+o_node[r][1]*r_axis[r][1]+o_node[r][2]*r_axis[r][2];
            }

            bool bfgs_finished = false;
            if (state == 0) {
                l_cnt=0; l_head=0; l_gamma=1.0f;
                f_orig=eval_e; f0=eval_e; f_orig_raw=eval_raw_e; f0_raw=eval_raw_e;
                for (int i = 0; i < 7 + nt; ++i) x_orig[i] = x[i];
                pg = 0.0f;
                for (int i = 0; i < D; ++i) { g[i]=g_eval[i]; p_dir[i]=-g_eval[i]; pg -= g_eval[i]*g_eval[i]; }
                bfgs_step=0; ls_tr=0; alpha=1.0f; conf_inc(x, p_dir, alpha, x_eval); state=1;
            } else {
                bool ls_done = (eval_e - f0 < 1e-4f * alpha * pg) || (ls_tr + 1 >= ls_trials);
                if (!ls_done) { ls_tr++; alpha *= 0.5f; conf_inc(x, p_dir, alpha, x_eval); }
                else {
                    float df = f0 - eval_e, gg = 0.0f;
                    f0 = eval_e; f0_raw = eval_raw_e;
                    for (int i = 0; i < 7 + nt; ++i) x[i] = x_eval[i];
                    float sy = 0.0f, yy = 0.0f;
                    int slot = l_head;
                    for (int i = 0; i < D; ++i) {
                        float si = alpha * p_dir[i], yi = g_eval[i] - g[i];
                        l_s[slot][i]=si; l_y[slot][i]=yi; sy+=si*yi; yy+=yi*yi;
                        g[i]=g_eval[i]; gg+=g_eval[i]*g_eval[i];
                    }
                    if (gg < 1e-8f || (bfgs_step >= min_bfgs_it && df >= 0.0f && df < bfgs_df_tol) || (bfgs_step + 1 >= bfgs_max_it)) {
                        bfgs_finished = true;
                    } else {
                        if (sy >= EPS_FL && yy > EPS_FL) {
                            l_rho[slot] = 1.0f / sy; l_gamma = sy / yy;
                            l_head = (l_head + 1) % LBFGS_M; if (l_cnt < LBFGS_M) l_cnt++;
                        }
                        float q_vec[6+MAX_T], a_hist[LBFGS_M];
                        for (int i = 0; i < D; ++i) q_vec[i] = g[i];
                        for (int k = 0; k < l_cnt; ++k) {
                            int idx = (l_head - 1 - k + LBFGS_M) % LBFGS_M;
                            float sq = 0.0f; for (int i = 0; i < D; ++i) sq += l_s[idx][i] * q_vec[i];
                            float ak = l_rho[idx] * sq; a_hist[k] = ak;
                            for (int i = 0; i < D; ++i) q_vec[i] -= ak * l_y[idx][i];
                        }
                        for (int i = 0; i < D; ++i) q_vec[i] *= l_gamma;
                        for (int k = l_cnt - 1; k >= 0; --k) {
                            int idx = (l_head - 1 - k + LBFGS_M) % LBFGS_M;
                            float yq = 0.0f; for (int i = 0; i < D; ++i) yq += l_y[idx][i] * q_vec[i];
                            float diff = a_hist[k] - l_rho[idx] * yq;
                            for (int i = 0; i < D; ++i) q_vec[i] += l_s[idx][i] * diff;
                        }
                        pg = 0.0f;
                        for (int i = 0; i < D; ++i) { p_dir[i] = -q_vec[i]; pg += p_dir[i] * g[i]; }
                        if (pg >= 0.0f) {
                            pg = 0.0f;
                            for (int i = 0; i < D; ++i) { p_dir[i] = -g[i]; pg -= g[i]*g[i]; }
                        }
                        bfgs_step++; ls_tr = 0; alpha = 1.0f;
                        conf_inc(x, p_dir, alpha, x_eval);
                    }
                }
            }

            if (bfgs_finished) {
                if (f0 > f_orig) { f0 = f_orig; f0_raw = f_orig_raw; for (int i = 0; i < 7 + nt; ++i) x[i] = x_orig[i]; }
                auto check_prune = [&]() -> bool {
                    if (!lig_best_arr || best_e > 1e20f) return false;
                    int oct = ((best_conf[0] >= box_cx) ? 1 : 0) | ((best_conf[1] >= box_cy) ? 2 : 0) | ((best_conf[2] >= box_cz) ? 4 : 0);
                    if (mid_step1 > 0 && mc_step == mid_step1 && prune_margin1 > 0.0f) {
                        float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                        float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                        if ((o_best < 1e19f && best_e > o_best + prune_margin1) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin1))
                            return true;
                    }
                    if (mid_step2 > 0 && mc_step == mid_step2 && prune_margin2 > 0.0f) {
                        float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                        float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                        if ((o_best < 1e19f && best_e > o_best + prune_margin2) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin2))
                            return true;
                    }
                    return false;
                };

                if (phase == 0) {
                    float cur_T = temp_final;
                    if (temp_init > temp_final && mc_step < anneal_steps) {
                        float frac = (float)mc_step / (float)anneal_steps;
                        cur_T = temp_init + (temp_final - temp_init) * frac;
                    }
                    bool accepted = (mc_step == 0) || (f0 < cur_e) ||
                                    (curand_uniform(&rng) < __expf((cur_e - f0) / cur_T));
                    bool trig_pol = false;
                    if (accepted) {
                        cur_e = f0;
                        for (int i = 0; i < 7 + nt; ++i) cur_conf[i] = x[i];
                        bool past_warm = (pol_start <= 0) || (mc_step >= pol_start) || (mc_step + 1 >= eff_depth);
                        if (past_warm && cur_e < best_e && (polish_raw_margin <= 0.0f || mc_step == 0 || f0_raw < best_e + polish_raw_margin))
                            trig_pol = true;
                    }
                    if (!trig_pol && (mc_step + 1 >= eff_depth || (mid_step1 > 0 && mc_step + 1 == mid_step1)) && best_e > 1e20f) {
                        trig_pol = true;
                    }
                    if (trig_pol) {
                        phase=1; v_intra=1000.0f; v_grid=1000.0f; bfgs_max_it=n_pol;
                        for (int i = 0; i < 7 + nt; ++i) { x[i]=cur_conf[i]; x_eval[i]=cur_conf[i]; }
                        state=0;
                    } else {
                        mc_step++;
                        if (mc_step < eff_depth && !check_prune()) {
                            v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp; mutate_into_x(mc_step);
                            for (int i = 0; i < 7 + nt; ++i) x_eval[i] = x[i];
                            state=0;
                        } else state=2;
                    }
                } else {
                    cur_e = f0;
                    for (int i = 0; i < 7 + nt; ++i) cur_conf[i] = x[i];
                    if (f0 < best_e) {
                        best_e = f0;
                        for (int i = 0; i < 7 + nt; ++i) best_conf[i] = x[i];
                        if (lig_best_arr) {
                            int eo = float_to_ord(best_e);
                            atomicMin(&lig_best_arr[0], eo);
                            int oct = ((best_conf[0] >= box_cx) ? 1 : 0) | ((best_conf[1] >= box_cy) ? 2 : 0) | ((best_conf[2] >= box_cz) ? 4 : 0);
                            atomicMin(&lig_best_arr[1 + oct], eo);
                        }
                    }
                    phase=0; mc_step++;
                    if (mc_step < eff_depth && !check_prune()) {
                        v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp; mutate_into_x(mc_step);
                        for (int i = 0; i < 7 + nt; ++i) x_eval[i] = x[i];
                        state=0;
                    } else state=2;
                }

                if (state == 2) {
                    size_t gchain = (size_t)lig_idx * (size_t)chains_per_lig + (size_t)chain_local;
                    out_energies[gchain] = best_e;
                    float* dst = out_confs + gchain * (7 + MAX_T);
                    for (int i = 0; i < 7 + nt; ++i) dst[i] = best_conf[i];
                    int next_c = atomicAdd(&g_lig_next_chain[lig_idx], 1);
                    if (next_c < chains_per_lig) { chain_local = next_c; init_new_chain(chain_local); }
                }
            }
        }
    }
}

// ============================================================================
// PART 1B: WARP-COOPERATIVE (32 THREADS / CHAIN) ACCURATE VINA MC + L-BFGS(M=8)
// Zero-approximation parallelization for low-batch / single-ligand redocking:
//   - 32 threads cooperate on ONE MC chain (zero SIMT branch divergence!)
//   - Parallel atom FK + Vina grid eval + contiguous-chunk intra-pair eval
//   - Register-distributed L-BFGS(M=8) via warp shuffles (0 bytes local stack!)
// ============================================================================
__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template<int MAX_A, int MAX_T, int MAX_R>
struct WarpMCState {
    float coords[MAX_A][3];
    float r_orig[MAX_R][3];
    float r_axis[MAX_R][3];
    float r_quat[MAX_R][4];
    float r_rotmat[MAX_R][9];
    float p_node[MAX_R][3];
    float o_node[MAX_R][3];
    float cur_conf[7 + MAX_T];
    float best_conf[7 + MAX_T];
    float x[7 + MAX_T];
    float x_orig[7 + MAX_T];
    float x_eval[7 + MAX_T];
    float g_eval[6 + MAX_T];
    float p_dir[6 + MAX_T];
};

template<int MAX_A, int MAX_T, int MAX_R, int MAX_P, int LBFGS_M>
__global__ void accurate_vina_mc_warp_kernel(
    const VinaGridDesc gd,
    const LigandDesc* __restrict__ lig_descs,
    const float* __restrict__ all_local_xyz, const uint8_t* __restrict__ all_xs,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis, const IntraPair* __restrict__ all_pairs,
    int n_ligands, int chains_per_lig, int base_search_depth, int depth_per_rot,
    int bfgs_explore_steps, int bfgs_polish_steps, int ls_trials,
    float v_grid_exp, float polish_raw_margin,
    int mutate_mode, float temp_init, float temp_final,
    int pol_start, int fast_exp, float mid_frac1, float prune_margin1, float mid_frac2, float prune_margin2,
    int* __restrict__ g_lig_next_chain, int* __restrict__ g_lig_best_ord,
    unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    float* __restrict__ out_energies, float* __restrict__ out_confs
) {
    int lig_idx = blockIdx.x;
    if (lig_idx >= n_ligands) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ LigandDesc s_desc;
    __shared__ float s_local_xyz[MAX_A][3];
    __shared__ uint8_t s_xs[MAX_A], s_atom_rigid[MAX_A];
    __shared__ int s_parent[MAX_R], s_abeg[MAX_R], s_aend[MAX_R];
    __shared__ float s_rel_orig[MAX_R][3], s_rel_axis[MAX_R][3];
    __shared__ IntraPair s_pairs[MAX_P];

    extern __shared__ float dyn_smem[];
    WarpMCState<MAX_A, MAX_T, MAX_R>* ws = reinterpret_cast<WarpMCState<MAX_A, MAX_T, MAX_R>*>(dyn_smem) + wid;

    if (tid == 0) { s_desc = lig_descs[lig_idx]; }
    __syncthreads();

    int na = s_desc.n_atoms, nr = s_desc.n_rigid, nt = nr - 1, np = s_desc.n_pairs;
    if (na <= 0 || na > MAX_A || nr <= 0 || nr > MAX_R || nt > MAX_T || np > MAX_P) return;

    for (int i = tid; i < na; i += blockDim.x) {
        int g = s_desc.atom_off + i;
        s_local_xyz[i][0]=all_local_xyz[3*g+0]; s_local_xyz[i][1]=all_local_xyz[3*g+1]; s_local_xyz[i][2]=all_local_xyz[3*g+2];
        s_xs[i]=all_xs[g];
    }
    for (int r = tid; r < nr; r += blockDim.x) {
        int g = s_desc.rigid_off + r;
        s_parent[r]=all_rigid_parent[g]; int ab=all_atom_begin[g], ae=all_atom_end[g];
        s_abeg[r]=ab; s_aend[r]=ae;
        s_rel_orig[r][0]=all_rel_origin[3*g+0]; s_rel_orig[r][1]=all_rel_origin[3*g+1]; s_rel_orig[r][2]=all_rel_origin[3*g+2];
        s_rel_axis[r][0]=all_rel_axis[3*g+0];   s_rel_axis[r][1]=all_rel_axis[3*g+1];   s_rel_axis[r][2]=all_rel_axis[3*g+2];
        for (int a = ab; a < ae; ++a) s_atom_rigid[a]=(uint8_t)r;
    }
    for (int p = tid; p < np; p += blockDim.x) s_pairs[p]=all_pairs[s_desc.pair_off+p];
    __syncthreads();

    const int D = 6 + nt;
    const int eff_depth = base_search_depth + depth_per_rot * nt;
    const int anneal_steps = max(1, (eff_depth * 35) / 100);
    const int mid_step1 = (mid_frac1 > 0.0f) ? max(pol_start + 2, (int)((float)eff_depth * mid_frac1)) : 0;
    const int mid_step2 = (mid_frac2 > 0.0f) ? max(mid_step1 + 4, (int)((float)eff_depth * mid_frac2)) : 0;
    const int auto_exp = (fast_exp > 0)
        ? min(40, max(18, (25 + na + nt) / 2))
        : min(64, max(24, (30 + na + 2 * nt) / 2));
    const int auto_pol = (fast_exp > 0)
        ? min(64, max(28, (36 + na + 2 * nt) / 2))
        : min(80, max(32, (40 + na + 2 * nt) / 2));
    const int n_exp = (bfgs_explore_steps > 0) ? bfgs_explore_steps : auto_exp;
    const int n_pol = (bfgs_polish_steps > 0) ? bfgs_polish_steps : auto_pol;
    const int min_bfgs_it = (fast_exp > 0) ? 6 : 8;
    const float bfgs_df_tol = (fast_exp > 0) ? 2e-3f : 1e-3f;
    const float gr = fmaxf(s_desc.gyration_r, 0.5f);
    const size_t seed_lig = (size_t)s_desc.seed_id;
    int* lig_best_arr = g_lig_best_ord ? (g_lig_best_ord + lig_idx * 9) : nullptr;

    // Register-distributed L-BFGS(M=8) state across the 32 lanes of the warp!
    constexpr bool HAS_HI = (6 + MAX_T > 32);
    const int i0 = lane;
    const int i1 = lane + 32;
    float ls0[LBFGS_M], ly0[LBFGS_M], l_rho[LBFGS_M];
    float ls1[HAS_HI ? LBFGS_M : 1], ly1[HAS_HI ? LBFGS_M : 1];
    float g0 = 0.0f, p0 = 0.0f, g1 = 0.0f, p1 = 0.0f;
    int l_cnt = 0, l_head = 0;
    float l_gamma = 1.0f;

    curandStatePhilox4_32_10_t rng; // Only used on lane 0!

    auto conf_inc_w = [&](const float* base, const float* dir, float a, float* dst) {
        if (lane == 0) {
            dst[0] = base[0] + a * dir[0];
            dst[1] = base[1] + a * dir[1];
            dst[2] = base[2] + a * dir[2];
            float dq[4];
            rotvec_to_quat(a * dir[3], a * dir[4], a * dir[5], dq);
            quat_mul(dq, &base[3], &dst[3]);
            quat_norm(&dst[3]);
        }
        if (lane < nt) {
            dst[7 + lane] = norm_angle(base[7 + lane] + a * dir[6 + lane]);
        }
        __syncwarp();
    };

    auto rand_ball = [&](float &sx, float &sy, float &sz, float &sw) {
        while (true) {
            float4 r4 = curand_uniform4(&rng);
            sx=(r4.x-0.5f)*2.0f; sy=(r4.y-0.5f)*2.0f; sz=(r4.z-0.5f)*2.0f; sw=r4.w;
            if (sx*sx + sy*sy + sz*sz < 1.0f) break;
        }
    };

    auto mutate_into_x_w = [&](int step_idx) {
        for (int i = lane; i < 7 + nt; i += 32) ws->x[i] = ws->cur_conf[i];
        __syncwarp();
        if (lane == 0) {
            float sx, sy, sz, sw;
            rand_ball(sx, sy, sz, sw);
            if (mutate_mode == 0 || nt == 0) {
                int which = curand(&rng) % (2 + nt);
                if (which == 0) { ws->x[0]+=2.0f*sx; ws->x[1]+=2.0f*sy; ws->x[2]+=2.0f*sz; }
                else if (which == 1) {
                    float fac = 2.0f / gr, dq[4]; rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
                    float qold[4] = {ws->x[3], ws->x[4], ws->x[5], ws->x[6]};
                    quat_mul(dq, qold, &ws->x[3]); quat_norm(&ws->x[3]);
                } else {
                    ws->x[7 + (which - 2)] = (sw - 0.5f) * 2.0f * M_PI_F;
                }
            } else {
                float p_rigid = fmaxf(0.40f, 2.0f / (float)(2 + nt));
                float u = curand_uniform(&rng);
                if (u < 0.5f * p_rigid) {
                    float amp = (step_idx < anneal_steps && sw < 0.25f) ? 3.5f : 2.0f;
                    ws->x[0] += amp * sx; ws->x[1] += amp * sy; ws->x[2] += amp * sz;
                } else if (u < p_rigid) {
                    float fac = 2.0f / gr, dq[4];
                    rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
                    float qold[4] = {ws->x[3], ws->x[4], ws->x[5], ws->x[6]};
                    quat_mul(dq, qold, &ws->x[3]); quat_norm(&ws->x[3]);
                } else {
                    float v = curand_uniform(&rng);
                    if (nt >= 4 && v < 0.35f) {
                        int k = (nt >= 12) ? 3 : 2;
                        float4 n4 = curand_normal4(&rng);
                        float ns[3] = {n4.x, n4.y, n4.z};
                        for (int j = 0; j < k; ++j) {
                            int t = curand(&rng) % nt;
                            ws->x[7 + t] = norm_angle(ws->x[7 + t] + 0.55f * ns[j]);
                        }
                    } else if (nt >= 4 && v < 0.55f) {
                        if (sw < 0.5f) {
                            ws->x[0] += 1.0f * sx; ws->x[1] += 1.0f * sy; ws->x[2] += 1.0f * sz;
                        } else {
                            float fac = 0.6f / gr, dq[4];
                            rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
                            float qold[4] = {ws->x[3], ws->x[4], ws->x[5], ws->x[6]};
                            quat_mul(dq, qold, &ws->x[3]); quat_norm(&ws->x[3]);
                        }
                        int t = curand(&rng) % nt;
                        ws->x[7 + t] = (curand_uniform(&rng) - 0.5f) * 2.0f * M_PI_F;
                    } else {
                        int t = curand(&rng) % nt;
                        ws->x[7 + t] = (sw - 0.5f) * 2.0f * M_PI_F;
                    }
                }
            }
        }
        __syncwarp();
    };

    int chain_local = 0;
    if (lane == 0) chain_local = atomicAdd(&g_lig_next_chain[lig_idx], 1);
    chain_local = __shfl_sync(0xffffffffu, chain_local, 0);

    int mc_step=0, bfgs_step=0, ls_tr=0, bfgs_max_it=n_exp, phase=0, state=0;
    float v_intra=10.0f, v_grid=v_grid_exp, f_orig=1e30f, f0=1e30f, f0_raw=1e30f, f_orig_raw=1e30f;
    float pg=0.0f, alpha=1.0f, cur_e=1e30f, best_e=1e30f;

    auto init_new_chain_w = [&](int cloc) {
        if (lane == 0) {
            size_t gchain = seed_lig * (size_t)chains_per_lig + (size_t)cloc;
            curand_init(base_seed, gchain, 0, &rng);
            float4 u4 = curand_uniform4(&rng);
            ws->cur_conf[0]=box_cx+(u4.x-0.5f)*box_sx;
            ws->cur_conf[1]=box_cy+(u4.y-0.5f)*box_sy;
            ws->cur_conf[2]=box_cz+(u4.z-0.5f)*box_sz;
            float4 qn = curand_normal4(&rng);
            ws->cur_conf[3]=qn.x; ws->cur_conf[4]=qn.y; ws->cur_conf[5]=qn.z; ws->cur_conf[6]=qn.w;
            quat_norm(&ws->cur_conf[3]);
            for (int t = 0; t < nt; ++t) ws->cur_conf[7+t] = (curand_uniform(&rng) - 0.5f) * 2.0f * M_PI_F;
        }
        __syncwarp();
        for (int i = lane; i < 7 + nt; i += 32) ws->best_conf[i] = ws->cur_conf[i];
        __syncwarp();
        mc_step=0; bfgs_step=0; ls_tr=0; bfgs_max_it=n_exp; phase=0; state=0;
        v_intra=10.0f; v_grid=v_grid_exp; f_orig=1e30f; f0=1e30f; f0_raw=1e30f; f_orig_raw=1e30f;
        pg=0.0f; alpha=1.0f; cur_e=1e30f; best_e=1e30f;
        mutate_into_x_w(0);
        for (int i = lane; i < 7 + nt; i += 32) ws->x_eval[i] = ws->x[i];
        __syncwarp();
    };

    // Contiguous chunk bounds for atoms & intra pairs per lane (batches shared atomicAdds per rigid!)
    const int a_begin = (lane * na) >> 5;
    const int a_end = ((lane + 1) * na) >> 5;
    const int p_begin = (lane * np) >> 5;
    const int p_end = ((lane + 1) * np) >> 5;

    while (chain_local < chains_per_lig) {
        init_new_chain_w(chain_local);

        while (state != 2) {
            // ---- 1. Forward kinematics (rigid frames on lane 0, atoms across all 32 lanes) ----
            if (lane == 0) {
                ws->r_orig[0][0] = ws->x_eval[0];
                ws->r_orig[0][1] = ws->x_eval[1];
                ws->r_orig[0][2] = ws->x_eval[2];
                ws->r_quat[0][0] = ws->x_eval[3];
                ws->r_quat[0][1] = ws->x_eval[4];
                ws->r_quat[0][2] = ws->x_eval[5];
                ws->r_quat[0][3] = ws->x_eval[6];
                quat_to_rotmat(ws->r_quat[0], ws->r_rotmat[0]);
                for (int r = 1; r < nr; ++r) {
                    int par = s_parent[r];
                    const float* R_par = ws->r_rotmat[par];
                    float rox=s_rel_orig[r][0], roy=s_rel_orig[r][1], roz=s_rel_orig[r][2];
                    ws->r_orig[r][0] = ws->r_orig[par][0] + R_par[0]*rox + R_par[1]*roy + R_par[2]*roz;
                    ws->r_orig[r][1] = ws->r_orig[par][1] + R_par[3]*rox + R_par[4]*roy + R_par[5]*roz;
                    ws->r_orig[r][2] = ws->r_orig[par][2] + R_par[6]*rox + R_par[7]*roy + R_par[8]*roz;
                    float rax=s_rel_axis[r][0], ray=s_rel_axis[r][1], raz=s_rel_axis[r][2];
                    ws->r_axis[r][0] = R_par[0]*rax + R_par[1]*ray + R_par[2]*raz;
                    ws->r_axis[r][1] = R_par[3]*rax + R_par[4]*ray + R_par[5]*raz;
                    ws->r_axis[r][2] = R_par[6]*rax + R_par[7]*ray + R_par[8]*raz;
                    float dq[4];
                    axis_angle_to_quat(ws->r_axis[r], ws->x_eval[7 + r - 1], dq);
                    quat_mul(dq, ws->r_quat[par], ws->r_quat[r]);
                    quat_norm(ws->r_quat[r]);
                    quat_to_rotmat(ws->r_quat[r], ws->r_rotmat[r]);
                }
            }
            for (int r = lane; r < nr; r += 32) {
                ws->p_node[r][0]=0.0f; ws->p_node[r][1]=0.0f; ws->p_node[r][2]=0.0f;
                ws->o_node[r][0]=0.0f; ws->o_node[r][1]=0.0f; ws->o_node[r][2]=0.0f;
            }
            __syncwarp();

            // ---- 2. Parallel contiguous-chunk atom coords + Vina grid eval (batched per-rigid atomics!) ----
            float my_e = 0.0f, my_raw_e = 0.0f;
            if (a_begin < a_end) {
                int cur_r = -1;
                float px=0,py=0,pz=0, ox=0,oy=0,oz=0;
                for (int a = a_begin; a < a_end; ++a) {
                    int r = (int)s_atom_rigid[a];
                    if (r != cur_r) {
                        if (cur_r >= 0) {
                            atomicAdd(&ws->p_node[cur_r][0], px); atomicAdd(&ws->p_node[cur_r][1], py); atomicAdd(&ws->p_node[cur_r][2], pz);
                            atomicAdd(&ws->o_node[cur_r][0], ox); atomicAdd(&ws->o_node[cur_r][1], oy); atomicAdd(&ws->o_node[cur_r][2], oz);
                        }
                        cur_r = r; px=py=pz=ox=oy=oz=0.0f;
                    }
                    const float* R = ws->r_rotmat[r];
                    float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                    float dx = R[0]*lx + R[1]*ly + R[2]*lz;
                    float dy = R[3]*lx + R[4]*ly + R[5]*lz;
                    float dz = R[6]*lx + R[7]*ly + R[8]*lz;
                    float ax = ws->r_orig[r][0] + dx;
                    float ay = ws->r_orig[r][1] + dy;
                    float az = ws->r_orig[r][2] + dz;
                    ws->coords[a][0]=ax; ws->coords[a][1]=ay; ws->coords[a][2]=az;
                    int xs = (int)s_xs[a];
                    if (xs < NUM_XS_TYPES) {
                        float f[3];
                        my_e += eval_grid_pt_acc(gd, xs, ax, ay, az, v_grid, f, my_raw_e);
                        px += f[0]; py += f[1]; pz += f[2];
                        ox += dy*f[2] - dz*f[1]; oy += dz*f[0] - dx*f[2]; oz += dx*f[1] - dy*f[0];
                    }
                }
                if (cur_r >= 0) {
                    atomicAdd(&ws->p_node[cur_r][0], px); atomicAdd(&ws->p_node[cur_r][1], py); atomicAdd(&ws->p_node[cur_r][2], pz);
                    atomicAdd(&ws->o_node[cur_r][0], ox); atomicAdd(&ws->o_node[cur_r][1], oy); atomicAdd(&ws->o_node[cur_r][2], oz);
                }
            }
            __syncwarp();

            // ---- 3. Parallel Vina intra-ligand pair evaluation (contiguous chunk per lane) ----
            if (p_begin < p_end) {
                int cur_ra = -1, cur_rb = -1;
                float pra_x=0,pra_y=0,pra_z=0, ora_x=0,ora_y=0,ora_z=0;
                float prb_x=0,prb_y=0,prb_z=0, orb_x=0,orb_y=0,orb_z=0;
                float roa_x=0,roa_y=0,roa_z=0, rob_x=0,rob_y=0,rob_z=0;
                for (int p = p_begin; p < p_end; ++p) {
                    IntraPair ip = s_pairs[p];
                    int ra = (int)s_atom_rigid[ip.a], rb = (int)s_atom_rigid[ip.b];
                    if (ra != cur_ra || rb != cur_rb) {
                        if (cur_ra >= 0) {
                            if (pra_x != 0.0f || pra_y != 0.0f || pra_z != 0.0f) {
                                atomicAdd(&ws->p_node[cur_ra][0], -pra_x);
                                atomicAdd(&ws->p_node[cur_ra][1], -pra_y);
                                atomicAdd(&ws->p_node[cur_ra][2], -pra_z);
                                atomicAdd(&ws->o_node[cur_ra][0], -ora_x);
                                atomicAdd(&ws->o_node[cur_ra][1], -ora_y);
                                atomicAdd(&ws->o_node[cur_ra][2], -ora_z);
                                atomicAdd(&ws->p_node[cur_rb][0],  prb_x);
                                atomicAdd(&ws->p_node[cur_rb][1],  prb_y);
                                atomicAdd(&ws->p_node[cur_rb][2],  prb_z);
                                atomicAdd(&ws->o_node[cur_rb][0],  orb_x);
                                atomicAdd(&ws->o_node[cur_rb][1],  orb_y);
                                atomicAdd(&ws->o_node[cur_rb][2],  orb_z);
                            }
                        }
                        cur_ra=ra; cur_rb=rb;
                        pra_x=pra_y=pra_z=ora_x=ora_y=ora_z=0.0f;
                        prb_x=prb_y=prb_z=orb_x=orb_y=orb_z=0.0f;
                        roa_x=ws->r_orig[ra][0]; roa_y=ws->r_orig[ra][1]; roa_z=ws->r_orig[ra][2];
                        rob_x=ws->r_orig[rb][0]; rob_y=ws->r_orig[rb][1]; rob_z=ws->r_orig[rb][2];
                    }
                    float ax=ws->coords[ip.a][0], ay=ws->coords[ip.a][1], az=ws->coords[ip.a][2];
                    float bx=ws->coords[ip.b][0], by=ws->coords[ip.b][1], bz=ws->coords[ip.b][2];
                    float rx=bx-ax, ry=by-ay, rz=bz-az;
                    float r2=rx*rx+ry*ry+rz*rz;
                    if (r2 < VINA_CUTOFF_SQ) {
                        float fp[3];
                        my_e += eval_vina_pair_exp2f_acc(r2, ip.r_opt, ip.flags, v_intra, rx, ry, rz, fp, my_raw_e);
                        pra_x+=fp[0]; pra_y+=fp[1]; pra_z+=fp[2];
                        float dax=ax-roa_x, day=ay-roa_y, daz=az-roa_z;
                        ora_x+=day*fp[2]-daz*fp[1]; ora_y+=daz*fp[0]-dax*fp[2]; ora_z+=dax*fp[1]-day*fp[0];
                        prb_x+=fp[0]; prb_y+=fp[1]; prb_z+=fp[2];
                        float dbx=bx-rob_x, dby=by-rob_y, dbz=bz-rob_z;
                        orb_x+=dby*fp[2]-dbz*fp[1]; orb_y+=dbz*fp[0]-dbx*fp[2]; orb_z+=dbx*fp[1]-dby*fp[0];
                    }
                }
                if (cur_ra >= 0 && (pra_x != 0.0f || pra_y != 0.0f || pra_z != 0.0f)) {
                    atomicAdd(&ws->p_node[cur_ra][0], -pra_x);
                    atomicAdd(&ws->p_node[cur_ra][1], -pra_y);
                    atomicAdd(&ws->p_node[cur_ra][2], -pra_z);
                    atomicAdd(&ws->o_node[cur_ra][0], -ora_x);
                    atomicAdd(&ws->o_node[cur_ra][1], -ora_y);
                    atomicAdd(&ws->o_node[cur_ra][2], -ora_z);
                    atomicAdd(&ws->p_node[cur_rb][0],  prb_x);
                    atomicAdd(&ws->p_node[cur_rb][1],  prb_y);
                    atomicAdd(&ws->p_node[cur_rb][2],  prb_z);
                    atomicAdd(&ws->o_node[cur_rb][0],  orb_x);
                    atomicAdd(&ws->o_node[cur_rb][1],  orb_y);
                    atomicAdd(&ws->o_node[cur_rb][2],  orb_z);
                }
            }
            __syncwarp();

            // ---- 4. Reduce energy + backward rigid-tree torque sweep ----
            float eval_e = warp_sum32(my_e);
            float eval_raw_e = warp_sum32(my_raw_e);
            if (lane == 0) {
                for (int r = nr - 1; r >= 1; --r) {
                    int par = s_parent[r];
                    float ppx=ws->p_node[r][0], ppy=ws->p_node[r][1], ppz=ws->p_node[r][2];
                    ws->p_node[par][0]+=ppx; ws->p_node[par][1]+=ppy; ws->p_node[par][2]+=ppz;
                    float dx=ws->r_orig[r][0]-ws->r_orig[par][0];
                    float dy=ws->r_orig[r][1]-ws->r_orig[par][1];
                    float dz=ws->r_orig[r][2]-ws->r_orig[par][2];
                    ws->o_node[par][0]+=ws->o_node[r][0]+(dy*ppz-dz*ppy);
                    ws->o_node[par][1]+=ws->o_node[r][1]+(dz*ppx-dx*ppz);
                    ws->o_node[par][2]+=ws->o_node[r][2]+(dx*ppy-dy*ppx);
                }
                ws->g_eval[0]=ws->p_node[0][0]; ws->g_eval[1]=ws->p_node[0][1]; ws->g_eval[2]=ws->p_node[0][2];
                ws->g_eval[3]=ws->o_node[0][0]; ws->g_eval[4]=ws->o_node[0][1]; ws->g_eval[5]=ws->o_node[0][2];
                for (int r = 1; r < nr; ++r)
                    ws->g_eval[6+r-1]=ws->o_node[r][0]*ws->r_axis[r][0]+ws->o_node[r][1]*ws->r_axis[r][1]+ws->o_node[r][2]*ws->r_axis[r][2];
            }
            __syncwarp();

            // ---- 5. Warp-distributed L-BFGS(M=8) + Armijo Line Search ----
            bool bfgs_finished = false;
            if (state == 0) {
                l_cnt=0; l_head=0; l_gamma=1.0f;
                f_orig=eval_e; f0=eval_e; f_orig_raw=eval_raw_e; f0_raw=eval_raw_e;
                for (int i = lane; i < 7 + nt; i += 32) ws->x_orig[i] = ws->x[i];
                float my_pg = 0.0f;
                if (i0 < D) { g0 = ws->g_eval[i0]; p0 = -g0; ws->p_dir[i0] = p0; my_pg -= g0 * g0; }
                if (HAS_HI && i1 < D) { g1 = ws->g_eval[i1]; p1 = -g1; ws->p_dir[i1] = p1; my_pg -= g1 * g1; }
                pg = warp_sum32(my_pg);
                __syncwarp();
                bfgs_step=0; ls_tr=0; alpha=1.0f;
                conf_inc_w(ws->x, ws->p_dir, alpha, ws->x_eval);
                state=1;
            } else {
                bool ls_done = (eval_e - f0 < 1e-4f * alpha * pg) || (ls_tr + 1 >= ls_trials);
                if (!ls_done) {
                    ls_tr++; alpha *= 0.5f;
                    conf_inc_w(ws->x, ws->p_dir, alpha, ws->x_eval);
                } else {
                    float df = f0 - eval_e;
                    f0 = eval_e; f0_raw = eval_raw_e;
                    for (int i = lane; i < 7 + nt; i += 32) ws->x[i] = ws->x_eval[i];
                    int slot = l_head;
                    float my_sy = 0.0f, my_yy = 0.0f, my_gg = 0.0f;
                    if (i0 < D) {
                        float ge = ws->g_eval[i0], si = alpha * p0, yi = ge - g0;
                        ls0[slot] = si; ly0[slot] = yi;
                        my_sy += si * yi; my_yy += yi * yi;
                        g0 = ge; my_gg += ge * ge;
                    }
                    if (HAS_HI && i1 < D) {
                        float ge = ws->g_eval[i1], si = alpha * p1, yi = ge - g1;
                        ls1[slot] = si; ly1[slot] = yi;
                        my_sy += si * yi; my_yy += yi * yi;
                        g1 = ge; my_gg += ge * ge;
                    }
                    float sy = warp_sum32(my_sy), yy = warp_sum32(my_yy), gg = warp_sum32(my_gg);
                    if (gg < 1e-8f || (bfgs_step >= min_bfgs_it && df >= 0.0f && df < bfgs_df_tol) || (bfgs_step + 1 >= bfgs_max_it)) {
                        bfgs_finished = true;
                    } else {
                        if (sy >= EPS_FL && yy > EPS_FL) {
                            l_rho[slot] = 1.0f / sy; l_gamma = sy / yy;
                            l_head = (l_head + 1) % LBFGS_M; if (l_cnt < LBFGS_M) l_cnt++;
                        }
                        float q0 = g0, q1 = g1, a_hist[LBFGS_M];
                        for (int k = 0; k < l_cnt; ++k) {
                            int idx = (l_head - 1 - k + LBFGS_M) % LBFGS_M;
                            float my_sq = (i0 < D ? ls0[idx] * q0 : 0.0f) + ((HAS_HI && i1 < D) ? ls1[idx] * q1 : 0.0f);
                            float ak = l_rho[idx] * warp_sum32(my_sq);
                            a_hist[k] = ak;
                            if (i0 < D) q0 -= ak * ly0[idx];
                            if (HAS_HI && i1 < D) q1 -= ak * ly1[idx];
                        }
                        q0 *= l_gamma; q1 *= l_gamma;
                        for (int k = l_cnt - 1; k >= 0; --k) {
                            int idx = (l_head - 1 - k + LBFGS_M) % LBFGS_M;
                            float my_yq = (i0 < D ? ly0[idx] * q0 : 0.0f) + ((HAS_HI && i1 < D) ? ly1[idx] * q1 : 0.0f);
                            float diff = a_hist[k] - l_rho[idx] * warp_sum32(my_yq);
                            if (i0 < D) q0 += ls0[idx] * diff;
                            if (HAS_HI && i1 < D) q1 += ls1[idx] * diff;
                        }
                        p0 = -q0; p1 = -q1;
                        float my_pg = (i0 < D ? p0 * g0 : 0.0f) + ((HAS_HI && i1 < D) ? p1 * g1 : 0.0f);
                        pg = warp_sum32(my_pg);
                        if (pg >= 0.0f) { p0 = -g0; p1 = -g1; pg = -gg; }
                        if (i0 < D) ws->p_dir[i0] = p0;
                        if (HAS_HI && i1 < D) ws->p_dir[i1] = p1;
                        __syncwarp();
                        bfgs_step++; ls_tr = 0; alpha = 1.0f;
                        conf_inc_w(ws->x, ws->p_dir, alpha, ws->x_eval);
                    }
                }
            }

            // ---- 6. Metropolis Accept/Reject, Polish Trigger & Spatial Pruning ----
            if (bfgs_finished) {
                if (f0 > f_orig) {
                    f0 = f_orig; f0_raw = f_orig_raw;
                    for (int i = lane; i < 7 + nt; i += 32) ws->x[i] = ws->x_orig[i];
                    __syncwarp();
                }
                auto check_prune_w = [&]() -> bool {
                    if (!lig_best_arr || best_e > 1e20f) return false;
                    int pruned = 0;
                    if (lane == 0) {
                        int oct = ((ws->best_conf[0] >= box_cx) ? 1 : 0) | ((ws->best_conf[1] >= box_cy) ? 2 : 0) | ((ws->best_conf[2] >= box_cz) ? 4 : 0);
                        if (mid_step1 > 0 && mc_step == mid_step1 && prune_margin1 > 0.0f) {
                            float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                            float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                            if ((o_best < 1e19f && best_e > o_best + prune_margin1) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin1))
                                pruned = 1;
                        }
                        if (!pruned && mid_step2 > 0 && mc_step == mid_step2 && prune_margin2 > 0.0f) {
                            float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                            float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                            if ((o_best < 1e19f && best_e > o_best + prune_margin2) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin2))
                                pruned = 1;
                        }
                    }
                    return __shfl_sync(0xffffffffu, pruned, 0) != 0;
                };

                if (phase == 0) {
                    float cur_T = temp_final;
                    if (temp_init > temp_final && mc_step < anneal_steps) {
                        float frac = (float)mc_step / (float)anneal_steps;
                        cur_T = temp_init + (temp_final - temp_init) * frac;
                    }
                    int acc_i = 0;
                    if (lane == 0) {
                        bool acc = (mc_step == 0) || (f0 < cur_e) || (curand_uniform(&rng) < __expf((cur_e - f0) / cur_T));
                        acc_i = acc ? 1 : 0;
                    }
                    bool accepted = (__shfl_sync(0xffffffffu, acc_i, 0) != 0);
                    bool trig_pol = false;
                    if (accepted) {
                        cur_e = f0;
                        for (int i = lane; i < 7 + nt; i += 32) ws->cur_conf[i] = ws->x[i];
                        __syncwarp();
                        bool past_warm = (pol_start <= 0) || (mc_step >= pol_start) || (mc_step + 1 >= eff_depth);
                        if (past_warm && cur_e < best_e && (polish_raw_margin <= 0.0f || mc_step == 0 || f0_raw < best_e + polish_raw_margin))
                            trig_pol = true;
                    }
                    if (!trig_pol && (mc_step + 1 >= eff_depth || (mid_step1 > 0 && mc_step + 1 == mid_step1)) && best_e > 1e20f) {
                        trig_pol = true;
                    }
                    if (trig_pol) {
                        phase=1; v_intra=1000.0f; v_grid=1000.0f; bfgs_max_it=n_pol;
                        for (int i = lane; i < 7 + nt; i += 32) { float v = ws->cur_conf[i]; ws->x[i]=v; ws->x_eval[i]=v; }
                        __syncwarp();
                        state=0;
                    } else {
                        mc_step++;
                        if (mc_step < eff_depth && !check_prune_w()) {
                            v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp;
                            mutate_into_x_w(mc_step);
                            for (int i = lane; i < 7 + nt; i += 32) ws->x_eval[i] = ws->x[i];
                            __syncwarp();
                            state=0;
                        } else state=2;
                    }
                } else {
                    cur_e = f0;
                    for (int i = lane; i < 7 + nt; i += 32) ws->cur_conf[i] = ws->x[i];
                    if (f0 < best_e) {
                        best_e = f0;
                        for (int i = lane; i < 7 + nt; i += 32) ws->best_conf[i] = ws->x[i];
                        __syncwarp();
                        if (lane == 0 && lig_best_arr) {
                            int eo = float_to_ord(best_e);
                            atomicMin(&lig_best_arr[0], eo);
                            int oct = ((ws->best_conf[0] >= box_cx) ? 1 : 0) | ((ws->best_conf[1] >= box_cy) ? 2 : 0) | ((ws->best_conf[2] >= box_cz) ? 4 : 0);
                            atomicMin(&lig_best_arr[1 + oct], eo);
                        }
                    } else {
                        __syncwarp();
                    }
                    phase=0; mc_step++;
                    if (mc_step < eff_depth && !check_prune_w()) {
                        v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp;
                        mutate_into_x_w(mc_step);
                        for (int i = lane; i < 7 + nt; i += 32) ws->x_eval[i] = ws->x[i];
                        __syncwarp();
                        state=0;
                    } else state=2;
                }
            }
        }

        // Write completed chain and steal next chain from global ligand queue
        size_t gchain = (size_t)lig_idx * (size_t)chains_per_lig + (size_t)chain_local;
        if (lane == 0) out_energies[gchain] = best_e;
        float* dst = out_confs + gchain * (7 + MAX_T);
        for (int i = lane; i < 7 + nt; i += 32) dst[i] = ws->best_conf[i];
        if (lane == 0) chain_local = atomicAdd(&g_lig_next_chain[lig_idx], 1);
        chain_local = __shfl_sync(0xffffffffu, chain_local, 0);
    }
}


// ============================================================================
// PART 1C: HIGH-THROUGHPUT NO-SYNC BIG-BLOCK BATCH MC KERNEL (Group A: Zero Loss!)
//   - Direct exp2f (eliminates 4KB s_dlut shared memory & bank conflicts -> 188 KB L1 cache)
//   - Zero warp-wide __any_sync barriers (full SM 8.0+ Independent Thread Scheduling)
//   - Block-size 512 (XXS/S), 256 (M), 128 (L) with __launch_bounds__ -> 122 regs, 0 spills
//   - Writes best_conf directly to out_confs (shrinks local stack frame)
//   - Supports XXS (28,6,7,200) & S (40,8,9,400) concurrent 2-stream execution (~2.41x faster!)
// ============================================================================
template<int MAX_A, int MAX_T, int MAX_R, int MAX_P, int LBFGS_M, int BLK_SZ, int MIN_BLKS>
__global__ void __launch_bounds__(BLK_SZ, MIN_BLKS) accurate_vina_mc_fastbatch_kernel(
    const VinaGridDesc gd,
    const LigandDesc* __restrict__ lig_descs,
    const float* __restrict__ all_local_xyz, const uint8_t* __restrict__ all_xs,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis, const IntraPair* __restrict__ all_pairs,
    int n_ligands, int chains_per_lig, int base_search_depth, int depth_per_rot,
    int bfgs_explore_steps, int bfgs_polish_steps, int ls_trials,
    float v_grid_exp, float polish_raw_margin,
    int mutate_mode, float temp_init, float temp_final, int pol_start,
    float mid_frac1, float prune_margin1, float mid_frac2, float prune_margin2,
    int* __restrict__ g_lig_next_chain, int* __restrict__ g_lig_best_ord, unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    float* __restrict__ out_energies, float* __restrict__ out_confs, int out_conf_stride
) {
    int lig_idx = blockIdx.x;
    if (lig_idx >= n_ligands) return;
    int tid = threadIdx.x;

    __shared__ LigandDesc s_desc;
    __shared__ float4 s_local_xyz[MAX_A];
    __shared__ uint8_t s_xs[MAX_A], s_atom_rigid[MAX_A];
    __shared__ int s_parent[MAX_R], s_abeg[MAX_R], s_aend[MAX_R];
    __shared__ float s_rel_orig[MAX_R][3], s_rel_axis[MAX_R][3];
    __shared__ IntraPair s_pairs[MAX_P];

    if (tid == 0) s_desc = lig_descs[lig_idx];
    __syncthreads();

    int na = s_desc.n_atoms, nr = s_desc.n_rigid, nt = nr - 1, np = s_desc.n_pairs;
    if (na <= 0 || na > MAX_A || nr <= 0 || nr > MAX_R || nt > MAX_T || np > MAX_P) return;

    for (int i = tid; i < na; i += blockDim.x) {
        int g = s_desc.atom_off + i;
        s_local_xyz[i] = make_float4(all_local_xyz[3*g+0], all_local_xyz[3*g+1], all_local_xyz[3*g+2], 0.0f);
        s_xs[i] = all_xs[g];
    }
    for (int r = tid; r < nr; r += blockDim.x) {
        int g = s_desc.rigid_off + r;
        s_parent[r]=all_rigid_parent[g]; int ab=all_atom_begin[g], ae=all_atom_end[g];
        s_abeg[r]=ab; s_aend[r]=ae;
        s_rel_orig[r][0]=all_rel_origin[3*g+0]; s_rel_orig[r][1]=all_rel_origin[3*g+1]; s_rel_orig[r][2]=all_rel_origin[3*g+2];
        s_rel_axis[r][0]=all_rel_axis[3*g+0];   s_rel_axis[r][1]=all_rel_axis[3*g+1];   s_rel_axis[r][2]=all_rel_axis[3*g+2];
        for (int a = ab; a < ae; ++a) s_atom_rigid[a]=(uint8_t)r;
    }
    for (int p = tid; p < np; p += blockDim.x) s_pairs[p]=all_pairs[s_desc.pair_off+p];
    __syncthreads();

    const int D = 6 + nt;
    const int eff_depth = base_search_depth + depth_per_rot * nt;
    const int anneal_steps = max(1, (eff_depth * 35) / 100);
    const int mid_step1 = (mid_frac1 > 0.0f) ? max(pol_start + 2, (int)((float)eff_depth * mid_frac1)) : 0;
    const int mid_step2 = (mid_frac2 > 0.0f) ? max(mid_step1 + 4, (int)((float)eff_depth * mid_frac2)) : 0;
    int* lig_best_arr = g_lig_best_ord ? (g_lig_best_ord + lig_idx * 9) : nullptr;
    const int auto_exp = min(64, max(24, (30 + na + 2 * nt) / 2));
    const int auto_pol = min(80, max(32, (40 + na + 2 * nt) / 2));
    const int n_exp = (bfgs_explore_steps > 0) ? bfgs_explore_steps : auto_exp;
    const int n_pol = (bfgs_polish_steps > 0) ? bfgs_polish_steps : auto_pol;
    const float gr = fmaxf(s_desc.gyration_r, 0.5f);
    const size_t seed_lig = (size_t)s_desc.seed_id;

    float cur_conf[7+MAX_T], x[7+MAX_T], x_orig[7+MAX_T], x_eval[7+MAX_T];
    float g[6+MAX_T], g_eval[6+MAX_T], p_dir[6+MAX_T];
    float l_s[LBFGS_M][6+MAX_T], l_y[LBFGS_M][6+MAX_T], l_rho[LBFGS_M];
    int l_cnt = 0, l_head = 0; float l_gamma = 1.0f;
    float coords[MAX_A][3], r_orig[MAX_R][3], r_axis[MAX_R][3], r_quat[MAX_R][4];
    curandStatePhilox4_32_10_t rng;

    auto conf_inc = [&](const float base[7+MAX_T], const float dir[6+MAX_T], float a, float dst[7+MAX_T]) {
        dst[0]=base[0]+a*dir[0]; dst[1]=base[1]+a*dir[1]; dst[2]=base[2]+a*dir[2];
        float dq[4]; rotvec_to_quat(a*dir[3], a*dir[4], a*dir[5], dq);
        quat_mul(dq, &base[3], &dst[3]); quat_norm(&dst[3]);
        for (int t = 0; t < nt; ++t) dst[7+t] = norm_angle(base[7+t] + a*dir[6+t]);
    };
    auto rand_ball = [&](float &sx, float &sy, float &sz, float &sw) {
        while (true) {
            float4 r4 = curand_uniform4(&rng);
            sx=(r4.x-0.5f)*2.0f; sy=(r4.y-0.5f)*2.0f; sz=(r4.z-0.5f)*2.0f; sw=r4.w;
            if (sx*sx + sy*sy + sz*sz < 1.0f) break;
        }
    };
    auto mutate_into_x = [&](int step_idx) {
        for (int i = 0; i < 7 + nt; ++i) x[i] = cur_conf[i];
        float sx, sy, sz, sw; rand_ball(sx, sy, sz, sw);
        if (mutate_mode == 0 || nt == 0) {
            int which = curand(&rng) % (2 + nt);
            if (which == 0) { x[0]+=2.0f*sx; x[1]+=2.0f*sy; x[2]+=2.0f*sz; }
            else if (which == 1) {
                float fac = 2.0f / gr, dq[4]; rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
                float qold[4] = {x[3], x[4], x[5], x[6]}; quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
            } else x[7 + (which - 2)] = (sw - 0.5f) * 2.0f * M_PI_F;
            return;
        }
        float p_rigid = fmaxf(0.40f, 2.0f / (float)(2 + nt));
        float u = curand_uniform(&rng);
        if (u < 0.5f * p_rigid) {
            float amp = (step_idx < anneal_steps && sw < 0.25f) ? 3.5f : 2.0f;
            x[0] += amp * sx; x[1] += amp * sy; x[2] += amp * sz;
        } else if (u < p_rigid) {
            float fac = 2.0f / gr, dq[4]; rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
            float qold[4] = {x[3], x[4], x[5], x[6]}; quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
        } else {
            float v = curand_uniform(&rng);
            if (nt >= 4 && v < 0.35f) {
                int k = (nt >= 12) ? 3 : 2;
                float4 n4 = curand_normal4(&rng); float ns[3] = {n4.x, n4.y, n4.z};
                for (int j = 0; j < k; ++j) { int t = curand(&rng) % nt; x[7+t] = norm_angle(x[7+t] + 0.55f * ns[j]); }
            } else if (nt >= 4 && v < 0.55f) {
                if (sw < 0.5f) { x[0]+=sx; x[1]+=sy; x[2]+=sz; }
                else {
                    float fac = 0.6f / gr, dq[4]; rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
                    float qold[4] = {x[3], x[4], x[5], x[6]}; quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
                }
                int t = curand(&rng) % nt; x[7+t] = (curand_uniform(&rng) - 0.5f) * 2.0f * M_PI_F;
            } else {
                int t = curand(&rng) % nt; x[7+t] = (sw - 0.5f) * 2.0f * M_PI_F;
            }
        }
    };

    int chain_local = atomicAdd(&g_lig_next_chain[lig_idx], 1);
    while (chain_local < chains_per_lig) {
        size_t gchain_out = (size_t)lig_idx * (size_t)chains_per_lig + (size_t)chain_local;
        float* best_dst = out_confs + gchain_out * out_conf_stride;
        size_t gchain_seed = seed_lig * (size_t)chains_per_lig + (size_t)chain_local;
        curand_init(base_seed, gchain_seed, 0, &rng);
        float4 u4 = curand_uniform4(&rng);
        cur_conf[0]=box_cx+(u4.x-0.5f)*box_sx; cur_conf[1]=box_cy+(u4.y-0.5f)*box_sy; cur_conf[2]=box_cz+(u4.z-0.5f)*box_sz;
        float4 qn = curand_normal4(&rng);
        cur_conf[3]=qn.x; cur_conf[4]=qn.y; cur_conf[5]=qn.z; cur_conf[6]=qn.w; quat_norm(&cur_conf[3]);
        for (int t = 0; t < nt; ++t) cur_conf[7+t] = (curand_uniform(&rng) - 0.5f) * 2.0f * M_PI_F;
        for (int i = 0; i < 7+nt; ++i) best_dst[i] = cur_conf[i];

        int mc_step=0, bfgs_step=0, ls_tr=0, bfgs_max_it=n_exp, phase=0, state=0;
        float v_intra=10.0f, v_grid=v_grid_exp, f_orig=1e30f, f0=1e30f, f0_raw=1e30f, f_orig_raw=1e30f;
        float pg=0.0f, alpha=1.0f, cur_e=1e30f, best_e=1e30f;
        mutate_into_x(0);
        for (int i = 0; i < 7+nt; ++i) x_eval[i] = x[i];

        while (state != 2) {
            float eval_e = 0.0f, eval_raw_e = 0.0f;
            float p_node[MAX_R][3], o_node[MAX_R][3];
            r_orig[0][0]=x_eval[0]; r_orig[0][1]=x_eval[1]; r_orig[0][2]=x_eval[2];
            r_quat[0][0]=x_eval[3]; r_quat[0][1]=x_eval[4]; r_quat[0][2]=x_eval[5]; r_quat[0][3]=x_eval[6];
            float R_cur[9], R_par[9];
            quat_to_rotmat(r_quat[0], R_cur);
            {
                float px=0,py=0,pz=0, ox=0,oy=0,oz=0;
                float rx0=r_orig[0][0], ry0=r_orig[0][1], rz0=r_orig[0][2];
                for (int a = s_abeg[0]; a < s_aend[0]; ++a) {
                    float4 l4 = s_local_xyz[a];
                    float dx=R_cur[0]*l4.x+R_cur[1]*l4.y+R_cur[2]*l4.z;
                    float dy=R_cur[3]*l4.x+R_cur[4]*l4.y+R_cur[5]*l4.z;
                    float dz=R_cur[6]*l4.x+R_cur[7]*l4.y+R_cur[8]*l4.z;
                    float ax=rx0+dx, ay=ry0+dy, az=rz0+dz;
                    coords[a][0]=ax; coords[a][1]=ay; coords[a][2]=az;
                    int xs = (int)s_xs[a];
                    if (xs < NUM_XS_TYPES) {
                        float f[3]; eval_e += eval_grid_pt_acc(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
                        px+=f[0]; py+=f[1]; pz+=f[2];
                        ox+=dy*f[2]-dz*f[1]; oy+=dz*f[0]-dx*f[2]; oz+=dx*f[1]-dy*f[0];
                    }
                }
                p_node[0][0]=px; p_node[0][1]=py; p_node[0][2]=pz;
                o_node[0][0]=ox; o_node[0][1]=oy; o_node[0][2]=oz;
            }
            int last_par = -1;
            for (int r = 1; r < nr; ++r) {
                int par = s_parent[r];
                if (par != last_par) { quat_to_rotmat(r_quat[par], R_par); last_par = par; }
                float rox=s_rel_orig[r][0], roy=s_rel_orig[r][1], roz=s_rel_orig[r][2];
                float rx0=r_orig[par][0]+R_par[0]*rox+R_par[1]*roy+R_par[2]*roz;
                float ry0=r_orig[par][1]+R_par[3]*rox+R_par[4]*roy+R_par[5]*roz;
                float rz0=r_orig[par][2]+R_par[6]*rox+R_par[7]*roy+R_par[8]*roz;
                r_orig[r][0]=rx0; r_orig[r][1]=ry0; r_orig[r][2]=rz0;
                float rax=s_rel_axis[r][0], ray=s_rel_axis[r][1], raz=s_rel_axis[r][2];
                r_axis[r][0]=R_par[0]*rax+R_par[1]*ray+R_par[2]*raz;
                r_axis[r][1]=R_par[3]*rax+R_par[4]*ray+R_par[5]*raz;
                r_axis[r][2]=R_par[6]*rax+R_par[7]*ray+R_par[8]*raz;
                float dq[4]; axis_angle_to_quat(r_axis[r], x_eval[7+r-1], dq);
                quat_mul(dq, r_quat[par], r_quat[r]); quat_norm(r_quat[r]);
                quat_to_rotmat(r_quat[r], R_cur);
                float px=0,py=0,pz=0, ox=0,oy=0,oz=0;
                for (int a = s_abeg[r]; a < s_aend[r]; ++a) {
                    float4 l4 = s_local_xyz[a];
                    float dx=R_cur[0]*l4.x+R_cur[1]*l4.y+R_cur[2]*l4.z;
                    float dy=R_cur[3]*l4.x+R_cur[4]*l4.y+R_cur[5]*l4.z;
                    float dz=R_cur[6]*l4.x+R_cur[7]*l4.y+R_cur[8]*l4.z;
                    float ax=rx0+dx, ay=ry0+dy, az=rz0+dz;
                    coords[a][0]=ax; coords[a][1]=ay; coords[a][2]=az;
                    int xs = (int)s_xs[a];
                    if (xs < NUM_XS_TYPES) {
                        float f[3]; eval_e += eval_grid_pt_acc(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
                        px+=f[0]; py+=f[1]; pz+=f[2];
                        ox+=dy*f[2]-dz*f[1]; oy+=dz*f[0]-dx*f[2]; oz+=dx*f[1]-dy*f[0];
                    }
                }
                p_node[r][0]=px; p_node[r][1]=py; p_node[r][2]=pz;
                o_node[r][0]=ox; o_node[r][1]=oy; o_node[r][2]=oz;
            }
            {
                int cur_ra=-1, cur_rb=-1;
                float pra_x=0,pra_y=0,pra_z=0, ora_x=0,ora_y=0,ora_z=0;
                float prb_x=0,prb_y=0,prb_z=0, orb_x=0,orb_y=0,orb_z=0;
                float roa_x=0,roa_y=0,roa_z=0, rob_x=0,rob_y=0,rob_z=0;
                for (int p = 0; p < np; ++p) {
                    IntraPair ip = s_pairs[p];
                    int ra = (int)s_atom_rigid[ip.a], rb = (int)s_atom_rigid[ip.b];
                    if (ra != cur_ra || rb != cur_rb) {
                        if (cur_ra >= 0) {
                            p_node[cur_ra][0]-=pra_x; p_node[cur_ra][1]-=pra_y; p_node[cur_ra][2]-=pra_z;
                            o_node[cur_ra][0]-=ora_x; o_node[cur_ra][1]-=ora_y; o_node[cur_ra][2]-=ora_z;
                            p_node[cur_rb][0]+=prb_x; p_node[cur_rb][1]+=prb_y; p_node[cur_rb][2]+=prb_z;
                            o_node[cur_rb][0]+=orb_x; o_node[cur_rb][1]+=orb_y; o_node[cur_rb][2]+=orb_z;
                        }
                        cur_ra=ra; cur_rb=rb;
                        pra_x=pra_y=pra_z=ora_x=ora_y=ora_z=0.0f;
                        prb_x=prb_y=prb_z=orb_x=orb_y=orb_z=0.0f;
                        roa_x=r_orig[ra][0]; roa_y=r_orig[ra][1]; roa_z=r_orig[ra][2];
                        rob_x=r_orig[rb][0]; rob_y=r_orig[rb][1]; rob_z=r_orig[rb][2];
                    }
                    float ax=coords[ip.a][0], ay=coords[ip.a][1], az=coords[ip.a][2];
                    float bx=coords[ip.b][0], by=coords[ip.b][1], bz=coords[ip.b][2];
                    float rx=bx-ax, ry=by-ay, rz=bz-az;
                    float r2=rx*rx+ry*ry+rz*rz;
                    if (r2 < VINA_CUTOFF_SQ) {
                        float fp[3];
                        eval_e += eval_vina_pair_exp2f_acc(r2, ip.r_opt, ip.flags, v_intra, rx, ry, rz, fp, eval_raw_e);
                        pra_x+=fp[0]; pra_y+=fp[1]; pra_z+=fp[2];
                        float dax=ax-roa_x, day=ay-roa_y, daz=az-roa_z;
                        ora_x+=day*fp[2]-daz*fp[1]; ora_y+=daz*fp[0]-dax*fp[2]; ora_z+=dax*fp[1]-day*fp[0];
                        prb_x+=fp[0]; prb_y+=fp[1]; prb_z+=fp[2];
                        float dbx=bx-rob_x, dby=by-rob_y, dbz=bz-rob_z;
                        orb_x+=dby*fp[2]-dbz*fp[1]; orb_y+=dbz*fp[0]-dbx*fp[2]; orb_z+=dbx*fp[1]-dby*fp[0];
                    }
                }
                if (cur_ra >= 0) {
                    p_node[cur_ra][0]-=pra_x; p_node[cur_ra][1]-=pra_y; p_node[cur_ra][2]-=pra_z;
                    o_node[cur_ra][0]-=ora_x; o_node[cur_ra][1]-=ora_y; o_node[cur_ra][2]-=ora_z;
                    p_node[cur_rb][0]+=prb_x; p_node[cur_rb][1]+=prb_y; p_node[cur_rb][2]+=prb_z;
                    o_node[cur_rb][0]+=orb_x; o_node[cur_rb][1]+=orb_y; o_node[cur_rb][2]+=orb_z;
                }
            }
            for (int r = nr - 1; r >= 1; --r) {
                int par = s_parent[r];
                float ppx=p_node[r][0], ppy=p_node[r][1], ppz=p_node[r][2];
                p_node[par][0]+=ppx; p_node[par][1]+=ppy; p_node[par][2]+=ppz;
                float dx=r_orig[r][0]-r_orig[par][0], dy=r_orig[r][1]-r_orig[par][1], dz=r_orig[r][2]-r_orig[par][2];
                o_node[par][0]+=o_node[r][0]+(dy*ppz-dz*ppy);
                o_node[par][1]+=o_node[r][1]+(dz*ppx-dx*ppz);
                o_node[par][2]+=o_node[r][2]+(dx*ppy-dy*ppx);
            }
            g_eval[0]=p_node[0][0]; g_eval[1]=p_node[0][1]; g_eval[2]=p_node[0][2];
            g_eval[3]=o_node[0][0]; g_eval[4]=o_node[0][1]; g_eval[5]=o_node[0][2];
            for (int r = 1; r < nr; ++r)
                g_eval[6+r-1]=o_node[r][0]*r_axis[r][0]+o_node[r][1]*r_axis[r][1]+o_node[r][2]*r_axis[r][2];

            bool bfgs_finished = false;
            if (state == 0) {
                l_cnt=0; l_head=0; l_gamma=1.0f;
                f_orig=eval_e; f0=eval_e; f_orig_raw=eval_raw_e; f0_raw=eval_raw_e;
                for (int i = 0; i < 7+nt; ++i) x_orig[i]=x[i];
                pg = 0.0f;
                for (int i = 0; i < D; ++i) { g[i]=g_eval[i]; p_dir[i]=-g_eval[i]; pg -= g_eval[i]*g_eval[i]; }
                bfgs_step=0; ls_tr=0; alpha=1.0f; conf_inc(x, p_dir, alpha, x_eval); state=1;
            } else {
                bool ls_done = (eval_e - f0 < 1e-4f * alpha * pg) || (ls_tr + 1 >= ls_trials);
                if (!ls_done) { ls_tr++; alpha *= 0.5f; conf_inc(x, p_dir, alpha, x_eval); }
                else {
                    float df = f0 - eval_e; f0 = eval_e; f0_raw = eval_raw_e;
                    for (int i = 0; i < 7+nt; ++i) x[i] = x_eval[i];
                    int slot = l_head; float sy=0, yy=0, gg=0;
                    for (int i = 0; i < D; ++i) {
                        float ge=g_eval[i], si=alpha*p_dir[i], yi=ge-g[i];
                        l_s[slot][i]=si; l_y[slot][i]=yi; sy+=si*yi; yy+=yi*yi; g[i]=ge; gg+=ge*ge;
                    }
                    if (gg < 1e-8f || (bfgs_step >= 8 && df >= 0.0f && df < 1e-3f) || (bfgs_step + 1 >= bfgs_max_it)) {
                        bfgs_finished = true;
                    } else {
                        if (sy >= EPS_FL && yy > EPS_FL) {
                            l_rho[slot]=1.0f/sy; l_gamma=sy/yy;
                            l_head=(l_head+1)&(LBFGS_M-1); if (l_cnt < LBFGS_M) l_cnt++;
                        }
                        float qv[6+MAX_T], la[LBFGS_M];
                        for (int i = 0; i < D; ++i) qv[i]=g[i];
                        for (int m = 0; m < l_cnt; ++m) {
                            int im = (l_head - 1 - m + LBFGS_M) & (LBFGS_M - 1);
                            float sq=0; for (int i=0;i<D;++i) sq+=l_s[im][i]*qv[i];
                            float am = l_rho[im]*sq; la[m]=am;
                            for (int i=0;i<D;++i) qv[i]-=am*l_y[im][i];
                        }
                        for (int i = 0; i < D; ++i) qv[i]*=l_gamma;
                        for (int m = l_cnt - 1; m >= 0; --m) {
                            int im = (l_head - 1 - m + LBFGS_M) & (LBFGS_M - 1);
                            float yq=0; for (int i=0;i<D;++i) yq+=l_y[im][i]*qv[i];
                            float diff = la[m] - l_rho[im]*yq;
                            for (int i=0;i<D;++i) qv[i]+=l_s[im][i]*diff;
                        }
                        pg = 0.0f;
                        for (int i = 0; i < D; ++i) { p_dir[i]=-qv[i]; pg += p_dir[i]*g[i]; }
                        if (pg >= 0.0f) {
                            l_cnt=0; l_head=0; l_gamma=1.0f; pg=0.0f;
                            for (int i=0;i<D;++i) { p_dir[i]=-g[i]; pg-=g[i]*g[i]; }
                        }
                        bfgs_step++; ls_tr=0; alpha=1.0f; conf_inc(x, p_dir, alpha, x_eval);
                    }
                }
            }
            if (bfgs_finished) {
                if (!(f0 < f_orig)) {
                    f0=f_orig; f0_raw=f_orig_raw;
                    for (int i=0;i<7+nt;++i) x[i]=x_orig[i];
                }
                if (phase == 0) {
                    float cur_T = (temp_init > temp_final && mc_step < anneal_steps)
                        ? (temp_init + (temp_final - temp_init) * ((float)mc_step / (float)anneal_steps))
                        : temp_final;
                    bool acc = (mc_step == 0) || (f0 < cur_e) || (curand_uniform(&rng) < __expf((cur_e - f0) / cur_T));
                    bool trig_pol = false;
                    if (acc) {
                        cur_e = f0;
                        for (int i=0;i<7+nt;++i) cur_conf[i]=x[i];
                        bool past_warm = (pol_start <= 0) || (mc_step >= pol_start) || (mc_step + 1 >= eff_depth);
                        if (past_warm && cur_e < best_e && (polish_raw_margin <= 0.0f || mc_step == 0 || f0_raw < best_e + polish_raw_margin))
                            trig_pol = true;
                    }
                    if (!trig_pol && (mc_step + 1 >= eff_depth) && best_e > 1e20f) trig_pol = true;
                    if (trig_pol) {
                        phase=1; v_intra=1000.0f; v_grid=1000.0f; bfgs_max_it=n_pol;
                        for (int i=0;i<7+nt;++i) { x[i]=cur_conf[i]; x_eval[i]=cur_conf[i]; }
                        state=0;
                    } else {
                        mc_step++;
                        bool pruned = false;
                        if (lig_best_arr && best_e < 1e19f) {
                            if (mid_step1 > 0 && mc_step == mid_step1 && prune_margin1 > 0.0f) {
                                int oct = ((best_dst[0] >= box_cx) ? 1 : 0) | ((best_dst[1] >= box_cy) ? 2 : 0) | ((best_dst[2] >= box_cz) ? 4 : 0);
                                float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                                float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                                if ((o_best < 1e19f && best_e > o_best + prune_margin1) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin1))
                                    pruned = true;
                            } else if (mid_step2 > 0 && mc_step == mid_step2 && prune_margin2 > 0.0f) {
                                int oct = ((best_dst[0] >= box_cx) ? 1 : 0) | ((best_dst[1] >= box_cy) ? 2 : 0) | ((best_dst[2] >= box_cz) ? 4 : 0);
                                float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                                float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                                if ((o_best < 1e19f && best_e > o_best + prune_margin2) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin2))
                                    pruned = true;
                            }
                        }
                        if (!pruned && mc_step < eff_depth) {
                            v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp;
                            mutate_into_x(mc_step);
                            for (int i=0;i<7+nt;++i) x_eval[i]=x[i];
                            state=0;
                        } else state=2;
                    }
                } else {
                    cur_e = f0;
                    for (int i=0;i<7+nt;++i) cur_conf[i]=x[i];
                    if (f0 < best_e) {
                        best_e = f0;
                        for (int i=0;i<7+nt;++i) best_dst[i] = x[i];
                        if (lig_best_arr) {
                            int eo = float_to_ord(best_e);
                            atomicMin(&lig_best_arr[0], eo);
                            int oct = ((x[0] >= box_cx) ? 1 : 0) | ((x[1] >= box_cy) ? 2 : 0) | ((x[2] >= box_cz) ? 4 : 0);
                            atomicMin(&lig_best_arr[1 + oct], eo);
                        }
                    }
                    phase=0; mc_step++;
                    bool pruned = false;
                    if (lig_best_arr && best_e < 1e19f) {
                        if (mid_step1 > 0 && mc_step == mid_step1 && prune_margin1 > 0.0f) {
                            int oct = ((best_dst[0] >= box_cx) ? 1 : 0) | ((best_dst[1] >= box_cy) ? 2 : 0) | ((best_dst[2] >= box_cz) ? 4 : 0);
                            float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                            float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                            if ((o_best < 1e19f && best_e > o_best + prune_margin1) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin1))
                                pruned = true;
                        } else if (mid_step2 > 0 && mc_step == mid_step2 && prune_margin2 > 0.0f) {
                            int oct = ((best_dst[0] >= box_cx) ? 1 : 0) | ((best_dst[1] >= box_cy) ? 2 : 0) | ((best_dst[2] >= box_cz) ? 4 : 0);
                            float g_best = ord_to_float(__ldcg(&lig_best_arr[0]));
                            float o_best = ord_to_float(__ldcg(&lig_best_arr[1 + oct]));
                            if ((o_best < 1e19f && best_e > o_best + prune_margin2) || (g_best < 1e19f && best_e > g_best + 2.0f * prune_margin2))
                                pruned = true;
                        }
                    }
                    if (!pruned && mc_step < eff_depth) {
                        v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp;
                        mutate_into_x(mc_step);
                        for (int i=0;i<7+nt;++i) x_eval[i]=x[i];
                        state=0;
                    } else state=2;
                }
            }
        }
        out_energies[gchain_out] = best_e;
        chain_local = atomicAdd(&g_lig_next_chain[lig_idx], 1);
    }
}

// ============================================================================
// PART 2: FAST GPU POOLED CLUSTERING (WARP-PARALLEL RMSD + NO-CLASH FILTER)
// ============================================================================
template<int MAX_A, int MAX_T, int MAX_R, int MAX_CAND>
__global__ void cluster_and_expand_accurate_kernel(
    const LigandDesc* __restrict__ lig_descs, const float* __restrict__ all_local_xyz,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis, const int* __restrict__ all_heavy_idx,
    const float* __restrict__ cand_energies, const float* __restrict__ cand_confs,
    int n_ligands, int n_seed_groups, int cands_per_group, int max_modes, float min_rmsd_sq, float energy_range,
    int no_clash,
    int* __restrict__ out_group_counts, float* __restrict__ out_vina, float* __restrict__ out_centers,
    float* __restrict__ out_heavy_xyz, int* __restrict__ out_cand_idx, int* __restrict__ out_cluster_sizes
) {
    int grp_id = blockIdx.x;
    if (grp_id >= n_ligands * n_seed_groups) return;
    int lig_idx = grp_id / n_seed_groups, tid = threadIdx.x;
    __shared__ LigandDesc s_desc;
    __shared__ float s_local_xyz[MAX_A][3];
    __shared__ int s_parent[MAX_R], s_abeg[MAX_R], s_aend[MAX_R], s_hidx[MAX_A];
    __shared__ float s_rel_orig[MAX_R][3], s_rel_axis[MAX_R][3];
    __shared__ float s_e[MAX_CAND];
    __shared__ int s_ord[MAX_CAND], s_n_valid;
    __shared__ float s_cur_h[MAX_A][3];
    __shared__ int s_match_k;

    if (tid == 0) s_desc = lig_descs[lig_idx];
    __syncthreads();
    int na = s_desc.n_atoms, nh = s_desc.n_heavy, nr = s_desc.n_rigid;
    if (na <= 0 || na > MAX_A || nr <= 0 || nr > MAX_R) { if (tid == 0) out_group_counts[grp_id] = 0; return; }
    for (int i = tid; i < na; i += blockDim.x) {
        int g = s_desc.atom_off + i;
        s_local_xyz[i][0]=all_local_xyz[3*g+0]; s_local_xyz[i][1]=all_local_xyz[3*g+1]; s_local_xyz[i][2]=all_local_xyz[3*g+2];
    }
    for (int i = tid; i < nh; i += blockDim.x) s_hidx[i] = all_heavy_idx[s_desc.heavy_off + i];
    for (int r = tid; r < nr; r += blockDim.x) {
        int g = s_desc.rigid_off + r;
        s_parent[r]=all_rigid_parent[g]; s_abeg[r]=all_atom_begin[g]; s_aend[r]=all_atom_end[g];
        s_rel_orig[r][0]=all_rel_origin[3*g+0]; s_rel_orig[r][1]=all_rel_origin[3*g+1]; s_rel_orig[r][2]=all_rel_origin[3*g+2];
        s_rel_axis[r][0]=all_rel_axis[3*g+0];   s_rel_axis[r][1]=all_rel_axis[3*g+1];   s_rel_axis[r][2]=all_rel_axis[3*g+2];
    }
    int nc = (cands_per_group < MAX_CAND) ? cands_per_group : MAX_CAND;
    size_t cand_base = (size_t)grp_id * (size_t)cands_per_group;
    for (int i = tid; i < nc; i += blockDim.x) { s_e[i] = cand_energies[cand_base + i]; s_ord[i] = i; }
    __syncthreads();

    if (tid == 0) {
        int nv = 0; float min_e = 1e30f;
        for (int i = 0; i < nc; ++i) if (s_e[i] < 1e20f) { s_ord[nv++] = i; if (s_e[i] < min_e) min_e = s_e[i]; }
        for (int gap = nv / 2; gap > 0; gap /= 2) {
            for (int i = gap; i < nv; ++i) {
                int key = s_ord[i]; float ke = s_e[key]; int j = i;
                while (j >= gap && s_e[s_ord[j - gap]] > ke) { s_ord[j] = s_ord[j - gap]; j -= gap; }
                s_ord[j] = key;
            }
        }
        int nv2 = 0;
        for (int i = 0; i < nv; ++i) {
            float ev = s_e[s_ord[i]];
            if (ev > min_e + energy_range) break;
            if (no_clash && min_e <= 0.0f && ev > 0.0f && nv2 > 0) break;
            nv2++;
        }
        s_n_valid = nv2;
    }
    __syncthreads();
    int nv = s_n_valid;
    if (nv == 0) { if (tid == 0) out_group_counts[grp_id] = 0; return; }

    size_t out_base = (size_t)grp_id * (size_t)max_modes;
    float thresh_sum = min_rmsd_sq * (float)nh;
    int n_kept = 0;
    float coords[MAX_A][3], r_orig[MAX_R][3], r_axis[MAX_R][3], r_quat[MAX_R][4], R_cur[9], R_par[9];

    // Fast path when min_rmsd_sq <= 0 (pure parallel expand without O(N^2) dedup!)
    if (min_rmsd_sq <= 0.0f) {
        int lim = (nv < max_modes) ? nv : max_modes;
        for (int ci = tid; ci < lim; ci += blockDim.x) {
            int idx = s_ord[ci];
            const float* conf = cand_confs + (cand_base + idx) * (7 + MAX_T);
            r_orig[0][0]=conf[0]; r_orig[0][1]=conf[1]; r_orig[0][2]=conf[2];
            r_quat[0][0]=conf[3]; r_quat[0][1]=conf[4]; r_quat[0][2]=conf[5]; r_quat[0][3]=conf[6];
            quat_to_rotmat(r_quat[0], R_cur);
            for (int a = s_abeg[0]; a < s_aend[0]; ++a) {
                float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                coords[a][0]=r_orig[0][0]+R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz;
                coords[a][1]=r_orig[0][1]+R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz;
                coords[a][2]=r_orig[0][2]+R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
            }
            for (int r = 1; r < nr; ++r) {
                int par = s_parent[r]; quat_to_rotmat(r_quat[par], R_par);
                float rox=s_rel_orig[r][0], roy=s_rel_orig[r][1], roz=s_rel_orig[r][2];
                r_orig[r][0]=r_orig[par][0]+R_par[0]*rox+R_par[1]*roy+R_par[2]*roz;
                r_orig[r][1]=r_orig[par][1]+R_par[3]*rox+R_par[4]*roy+R_par[5]*roz;
                r_orig[r][2]=r_orig[par][2]+R_par[6]*rox+R_par[7]*roy+R_par[8]*roz;
                float rax=s_rel_axis[r][0], ray=s_rel_axis[r][1], raz=s_rel_axis[r][2];
                r_axis[r][0]=R_par[0]*rax+R_par[1]*ray+R_par[2]*raz;
                r_axis[r][1]=R_par[3]*rax+R_par[4]*ray+R_par[5]*raz;
                r_axis[r][2]=R_par[6]*rax+R_par[7]*ray+R_par[8]*raz;
                float dq[4]; axis_angle_to_quat(r_axis[r], conf[7+r-1], dq);
                quat_mul(dq, r_quat[par], r_quat[r]); quat_norm(r_quat[r]); quat_to_rotmat(r_quat[r], R_cur);
                for (int a = s_abeg[r]; a < s_aend[r]; ++a) {
                    float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                    coords[a][0]=r_orig[r][0]+R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz;
                    coords[a][1]=r_orig[r][1]+R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz;
                    coords[a][2]=r_orig[r][2]+R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
                }
            }
            size_t slot = out_base + ci;
            out_vina[slot] = s_e[idx];
            if (out_cand_idx) out_cand_idx[slot] = (int)(cand_base + idx);
            if (out_cluster_sizes) out_cluster_sizes[slot] = 1;
            float cx=0, cy=0, cz=0;
            for (int a = 0; a < na; ++a) { cx+=coords[a][0]; cy+=coords[a][1]; cz+=coords[a][2]; }
            out_centers[3*slot+0]=cx/(float)na; out_centers[3*slot+1]=cy/(float)na; out_centers[3*slot+2]=cz/(float)na;
            float* dst = out_heavy_xyz + slot * (size_t)MAX_A * 3;
            for (int h = 0; h < nh; ++h) {
                int a = s_hidx[h]; dst[3*h+0]=coords[a][0]; dst[3*h+1]=coords[a][1]; dst[3*h+2]=coords[a][2];
            }
        }
        if (tid == 0) out_group_counts[grp_id] = lim;
        return;
    }

    // Parallelized RMSD clustering: tid 0 expands candidate, all 64 threads check k < n_kept in parallel!
    for (int ci = 0; ci < nv; ++ci) {
        if (n_kept >= max_modes && !out_cluster_sizes) break;
        if (tid == 0) {
            int idx = s_ord[ci];
            const float* conf = cand_confs + (cand_base + idx) * (7 + MAX_T);
            r_orig[0][0]=conf[0]; r_orig[0][1]=conf[1]; r_orig[0][2]=conf[2];
            r_quat[0][0]=conf[3]; r_quat[0][1]=conf[4]; r_quat[0][2]=conf[5]; r_quat[0][3]=conf[6];
            quat_to_rotmat(r_quat[0], R_cur);
            for (int a = s_abeg[0]; a < s_aend[0]; ++a) {
                float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                coords[a][0]=r_orig[0][0]+R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz;
                coords[a][1]=r_orig[0][1]+R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz;
                coords[a][2]=r_orig[0][2]+R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
            }
            for (int r = 1; r < nr; ++r) {
                int par = s_parent[r]; quat_to_rotmat(r_quat[par], R_par);
                float rox=s_rel_orig[r][0], roy=s_rel_orig[r][1], roz=s_rel_orig[r][2];
                r_orig[r][0]=r_orig[par][0]+R_par[0]*rox+R_par[1]*roy+R_par[2]*roz;
                r_orig[r][1]=r_orig[par][1]+R_par[3]*rox+R_par[4]*roy+R_par[5]*roz;
                r_orig[r][2]=r_orig[par][2]+R_par[6]*rox+R_par[7]*roy+R_par[8]*roz;
                float rax=s_rel_axis[r][0], ray=s_rel_axis[r][1], raz=s_rel_axis[r][2];
                r_axis[r][0]=R_par[0]*rax+R_par[1]*ray+R_par[2]*raz;
                r_axis[r][1]=R_par[3]*rax+R_par[4]*ray+R_par[5]*raz;
                r_axis[r][2]=R_par[6]*rax+R_par[7]*ray+R_par[8]*raz;
                float dq[4]; axis_angle_to_quat(r_axis[r], conf[7+r-1], dq);
                quat_mul(dq, r_quat[par], r_quat[r]); quat_norm(r_quat[r]); quat_to_rotmat(r_quat[r], R_cur);
                for (int a = s_abeg[r]; a < s_aend[r]; ++a) {
                    float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                    coords[a][0]=r_orig[r][0]+R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz;
                    coords[a][1]=r_orig[r][1]+R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz;
                    coords[a][2]=r_orig[r][2]+R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
                }
            }
            for (int h = 0; h < nh; ++h) {
                int a = s_hidx[h];
                s_cur_h[h][0]=coords[a][0]; s_cur_h[h][1]=coords[a][1]; s_cur_h[h][2]=coords[a][2];
            }
            s_match_k = 1000000;
        }
        __syncthreads();

        // All 64 threads check k in [0, n_kept) in parallel!
        for (int k = tid; k < n_kept; k += blockDim.x) {
            const float* prev = out_heavy_xyz + (out_base + k) * (size_t)MAX_A * 3;
            float sum_d2 = 0.0f;
            for (int h = 0; h < nh; ++h) {
                float dx = s_cur_h[h][0] - prev[3*h+0];
                float dy = s_cur_h[h][1] - prev[3*h+1];
                float dz = s_cur_h[h][2] - prev[3*h+2];
                sum_d2 += dx*dx + dy*dy + dz*dz;
            }
            if (sum_d2 < thresh_sum) atomicMin(&s_match_k, k);
        }
        __syncthreads();

        int mk = s_match_k;
        if (mk < n_kept) {
            if (tid == 0 && out_cluster_sizes) out_cluster_sizes[out_base + mk] += 1;
        } else if (n_kept < max_modes) {
            size_t slot = out_base + n_kept;
            float* dst = out_heavy_xyz + slot * (size_t)MAX_A * 3;
            for (int h = tid; h < nh; h += blockDim.x) {
                dst[3*h+0]=s_cur_h[h][0]; dst[3*h+1]=s_cur_h[h][1]; dst[3*h+2]=s_cur_h[h][2];
            }
            if (tid == 0) {
                int idx = s_ord[ci];
                out_vina[slot] = s_e[idx];
                if (out_cand_idx) out_cand_idx[slot] = (int)(cand_base + idx);
                if (out_cluster_sizes) out_cluster_sizes[slot] = 1;
                float cx=0, cy=0, cz=0;
                for (int h = 0; h < nh; ++h) { cx+=s_cur_h[h][0]; cy+=s_cur_h[h][1]; cz+=s_cur_h[h][2]; }
                out_centers[3*slot+0]=cx/(float)nh; out_centers[3*slot+1]=cy/(float)nh; out_centers[3*slot+2]=cz/(float)nh;
            }
            n_kept++;
        }
        __syncthreads();
    }
    if (tid == 0) out_group_counts[grp_id] = n_kept;
}

// ============================================================================
// PART 3: WARP-PARALLEL FUSED CUDA STAGE-4 TORSION-TREE REFINER
// Exact analytical Vina grid + intra + smooth GenScore MDN + PB steric wall!
// 1 block (32 threads = 1 warp) per pose -> ~1.5 ms for all 50 cosine-Adam steps!
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

template<int MAX_A, int MAX_T, int MAX_R, int MAX_P>
__global__ void refine_genscore_vina_cuda_kernel(
    const VinaGridDesc gd,
    const LigandDesc* __restrict__ lig_descs,
    const float* __restrict__ all_local_xyz, const uint8_t* __restrict__ all_xs,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis,
    const int* __restrict__ all_heavy_idx, const IntraPair* __restrict__ all_pairs,
    const float* __restrict__ lig_hrad,
    const float* __restrict__ rec_xyz, const float* __restrict__ rec_rad, int n_rec,
    const float* __restrict__ pocket_pos, int n_res, int max_res_atoms,
    const float* __restrict__ all_pi, const float* __restrict__ all_sigma, const float* __restrict__ all_mu,
    const int* __restrict__ pose_mdn_off, int n_gauss,
    const int* __restrict__ pose_lig_idx,
    const float* __restrict__ init_confs,
    int n_poses,
    float lambda_vina, int n_steps, float lr_base,
    float max_trans, float max_rot, float max_tors,
    float clash_ratio, float clash_weight,
    float* __restrict__ out_confs,
    float* __restrict__ out_heavy_xyz,
    float* __restrict__ out_vina
) {
    int p_idx = blockIdx.x;
    if (p_idx >= n_poses) return;
    int lane = threadIdx.x; // 0..31

    __shared__ LigandDesc s_desc;
    __shared__ float s_local_xyz[MAX_A][3];
    __shared__ uint8_t s_xs[MAX_A], s_atom_rigid[MAX_A];
    __shared__ int s_parent[MAX_R], s_abeg[MAX_R], s_aend[MAX_R], s_hidx[MAX_A];
    __shared__ float s_rel_orig[MAX_R][3], s_rel_axis[MAX_R][3];
    __shared__ float s_lrad[MAX_A];
    __shared__ IntraPair s_pairs[MAX_P];
    __shared__ float2 s_dlut[DLUT_N];

    __shared__ float s_coords[MAX_A][3];
    __shared__ float s_grad_a[MAX_A][3];
    __shared__ float s_r_orig[MAX_R][3];
    __shared__ float s_r_axis[MAX_R][3];
    __shared__ float s_delta[6 + MAX_T];
    __shared__ float s_best_delta[6 + MAX_T];
    __shared__ float s_m[6 + MAX_T], s_v[6 + MAX_T];
    __shared__ float s_t0[3], s_q0[4], s_th0[MAX_T > 0 ? MAX_T : 1];
    __shared__ float s_best_loss, s_best_vina, s_v_init;

    int lig_idx = pose_lig_idx[p_idx];
    if (lane == 0) s_desc = lig_descs[lig_idx];
    for (int i = lane; i < DLUT_N; i += 32) {
        float d = DLUT_MIN + (float)i * (1.0f / DLUT_INV_STEP);
        float g1 = __expf(-4.0f * d * d), dm3 = d - 3.0f, g2 = __expf(-0.25f * dm3 * dm3);
        s_dlut[i].x = W_GAUSS1 * g1 + W_GAUSS2 * g2;
        s_dlut[i].y = W_GAUSS1 * (-8.0f * d * g1) + W_GAUSS2 * (-0.5f * dm3 * g2);
    }
    __syncwarp();

    int na = s_desc.n_atoms, nh = s_desc.n_heavy, nr = s_desc.n_rigid, nt = nr - 1, np = s_desc.n_pairs;
    int D = 6 + nt;
    if (na <= 0 || na > MAX_A || nr <= 0 || nr > MAX_R || nt > MAX_T || np > MAX_P) return;

    for (int i = lane; i < na; i += 32) {
        int g = s_desc.atom_off + i;
        s_local_xyz[i][0]=all_local_xyz[3*g+0]; s_local_xyz[i][1]=all_local_xyz[3*g+1]; s_local_xyz[i][2]=all_local_xyz[3*g+2];
        s_xs[i]=all_xs[g];
    }
    for (int h = lane; h < nh; h += 32) {
        s_hidx[h] = all_heavy_idx[s_desc.heavy_off + h];
        s_lrad[h] = lig_hrad[lig_idx * MAX_A + h];
    }
    for (int r = lane; r < nr; r += 32) {
        int g = s_desc.rigid_off + r;
        s_parent[r]=all_rigid_parent[g]; int ab=all_atom_begin[g], ae=all_atom_end[g];
        s_abeg[r]=ab; s_aend[r]=ae;
        s_rel_orig[r][0]=all_rel_origin[3*g+0]; s_rel_orig[r][1]=all_rel_origin[3*g+1]; s_rel_orig[r][2]=all_rel_origin[3*g+2];
        s_rel_axis[r][0]=all_rel_axis[3*g+0];   s_rel_axis[r][1]=all_rel_axis[3*g+1];   s_rel_axis[r][2]=all_rel_axis[3*g+2];
        for (int a = ab; a < ae; ++a) s_atom_rigid[a]=(uint8_t)r;
    }
    for (int p = lane; p < np; p += 32) s_pairs[p]=all_pairs[s_desc.pair_off+p];

    const float* ic = init_confs + (size_t)p_idx * (7 + MAX_T);
    if (lane == 0) {
        s_t0[0]=ic[0]; s_t0[1]=ic[1]; s_t0[2]=ic[2];
        s_q0[0]=ic[3]; s_q0[1]=ic[4]; s_q0[2]=ic[5]; s_q0[3]=ic[6];
        quat_norm(s_q0);
        for (int t = 0; t < nt; ++t) s_th0[t] = ic[7 + t];
        s_best_loss = 1e30f; s_best_vina = 1e30f; s_v_init = 1e30f;
    }
    for (int i = lane; i < D; i += 32) { s_delta[i]=0.0f; s_best_delta[i]=0.0f; s_m[i]=0.0f; s_v[i]=0.0f; }
    __syncwarp();

    size_t mdn_base = (size_t)pose_mdn_off[p_idx];
    const float* pi_p = all_pi + mdn_base;
    const float* sig_p = all_sigma + mdn_base;
    const float* mu_p = all_mu + mdn_base;
    const float beta_sm = 20.0f;
    const float inv_beta_sm = 1.0f / 20.0f;

    auto run_fk = [&](const float* del) {
        if (lane == 0) {
            float r_quat[MAX_R][4], R_cur[9], R_par[9], dq_r[4];
            s_r_orig[0][0] = s_t0[0] + del[0];
            s_r_orig[0][1] = s_t0[1] + del[1];
            s_r_orig[0][2] = s_t0[2] + del[2];
            rotvec_to_quat(del[3], del[4], del[5], dq_r);
            quat_mul(dq_r, s_q0, r_quat[0]);
            quat_norm(r_quat[0]);
            quat_to_rotmat(r_quat[0], R_cur);
            for (int a = s_abeg[0]; a < s_aend[0]; ++a) {
                float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                s_coords[a][0]=s_r_orig[0][0]+R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz;
                s_coords[a][1]=s_r_orig[0][1]+R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz;
                s_coords[a][2]=s_r_orig[0][2]+R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
            }
            for (int r = 1; r < nr; ++r) {
                int par = s_parent[r];
                quat_to_rotmat(r_quat[par], R_par);
                float rox=s_rel_orig[r][0], roy=s_rel_orig[r][1], roz=s_rel_orig[r][2];
                s_r_orig[r][0]=s_r_orig[par][0]+R_par[0]*rox+R_par[1]*roy+R_par[2]*roz;
                s_r_orig[r][1]=s_r_orig[par][1]+R_par[3]*rox+R_par[4]*roy+R_par[5]*roz;
                s_r_orig[r][2]=s_r_orig[par][2]+R_par[6]*rox+R_par[7]*roy+R_par[8]*roz;
                float rax=s_rel_axis[r][0], ray=s_rel_axis[r][1], raz=s_rel_axis[r][2];
                s_r_axis[r][0]=R_par[0]*rax+R_par[1]*ray+R_par[2]*raz;
                s_r_axis[r][1]=R_par[3]*rax+R_par[4]*ray+R_par[5]*raz;
                s_r_axis[r][2]=R_par[6]*rax+R_par[7]*ray+R_par[8]*raz;
                float dq[4]; axis_angle_to_quat(s_r_axis[r], s_th0[r-1] + del[6+r-1], dq);
                quat_mul(dq, r_quat[par], r_quat[r]); quat_norm(r_quat[r]); quat_to_rotmat(r_quat[r], R_cur);
                for (int a = s_abeg[r]; a < s_aend[r]; ++a) {
                    float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                    s_coords[a][0]=s_r_orig[r][0]+R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz;
                    s_coords[a][1]=s_r_orig[r][1]+R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz;
                    s_coords[a][2]=s_r_orig[r][2]+R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
                }
            }
        }
        __syncwarp();
    };

    float beta1_pow = 1.0f, beta2_pow = 1.0f;

    for (int step = 0; step <= n_steps; ++step) {
        run_fk(s_delta);
        for (int a = lane; a < na; a += 32) { s_grad_a[a][0]=0.0f; s_grad_a[a][1]=0.0f; s_grad_a[a][2]=0.0f; }
        __syncwarp();

        float my_vina = 0.0f, my_gs = 0.0f, my_clash = 0.0f, dummy_raw = 0.0f;

        // 1. Vina receptor grid (exact, parallel over atoms)
        for (int a = lane; a < na; a += 32) {
            int xs = (int)s_xs[a];
            if (xs < NUM_XS_TYPES) {
                float f[3];
                my_vina += eval_grid_pt_acc(gd, xs, s_coords[a][0], s_coords[a][1], s_coords[a][2], 1000.0f, f, dummy_raw);
                s_grad_a[a][0] += lambda_vina * f[0];
                s_grad_a[a][1] += lambda_vina * f[1];
                s_grad_a[a][2] += lambda_vina * f[2];
            }
        }
        __syncwarp();

        // 2. Vina intra-ligand pairs (exact, parallel over pairs)
        for (int p = lane; p < np; p += 32) {
            IntraPair ip = s_pairs[p];
            float rx = s_coords[ip.b][0] - s_coords[ip.a][0];
            float ry = s_coords[ip.b][1] - s_coords[ip.a][1];
            float rz = s_coords[ip.b][2] - s_coords[ip.a][2];
            float r2 = rx*rx + ry*ry + rz*rz;
            if (r2 < VINA_CUTOFF_SQ) {
                float fp[3];
                my_vina += eval_vina_pair_lut_acc(r2, ip.r_opt, ip.flags, 1000.0f, rx, ry, rz, s_dlut, fp, dummy_raw);
                atomicAdd(&s_grad_a[ip.a][0], -lambda_vina * fp[0]);
                atomicAdd(&s_grad_a[ip.a][1], -lambda_vina * fp[1]);
                atomicAdd(&s_grad_a[ip.a][2], -lambda_vina * fp[2]);
                atomicAdd(&s_grad_a[ip.b][0],  lambda_vina * fp[0]);
                atomicAdd(&s_grad_a[ip.b][1],  lambda_vina * fp[1]);
                atomicAdd(&s_grad_a[ip.b][2],  lambda_vina * fp[2]);
            }
        }

        // 3. Smooth C^1 GenScore MDN potential + analytical radial forces (parallel over (h, res))
        int tot_hr = nh * n_res;
        for (int idx = lane; idx < tot_hr; idx += 32) {
            int h = idx / n_res;
            int j = idx - h * n_res;
            int a_idx = s_hidx[h];
            float hx = s_coords[a_idx][0], hy = s_coords[a_idx][1], hz = s_coords[a_idx][2];
            const float* rp = pocket_pos + (size_t)j * max_res_atoms * 3;
            float dmin = 1e20f;
            int n_act = 0;
            // First pass: find dmin and active count
            for (int k = 0; k < max_res_atoms; ++k) {
                float px = rp[3*k+0];
                if (px > 1e3f) break; // padded atoms start here
                n_act++;
                float dx = hx - px, dy = hy - rp[3*k+1], dz = hz - rp[3*k+2];
                float d = sqrtf(dx*dx + dy*dy + dz*dz + 1e-12f);
                if (d < dmin) dmin = d;
            }
            if (dmin >= 5.15f || n_act == 0) continue; // >90% pairs skip immediately!

            // Softmin(beta=20)
            float sum_w = 0.0f;
            for (int k = 0; k < n_act; ++k) {
                float dx = hx - rp[3*k+0], dy = hy - rp[3*k+1], dz = hz - rp[3*k+2];
                float d = sqrtf(dx*dx + dy*dy + dz*dz + 1e-12f);
                sum_w += __expf(-beta_sm * (d - dmin));
            }
            float d_soft = dmin - inv_beta_sm * __logf(fmaxf(sum_w, 1e-30f));
            if (d_soft >= 5.0f) continue;

            // 30-Gaussian PDF and exact d(prob)/dd
            size_t gbase = (size_t)idx * n_gauss;
            float prob = 0.0f, dprob = 0.0f;
            for (int g = 0; g < n_gauss; ++g) {
                float pi_g = __ldg(pi_p + gbase + g);
                float sig_g = __ldg(sig_p + gbase + g);
                float mu_g = __ldg(mu_p + gbase + g);
                float inv_s = 1.0f / sig_g;
                float z = (d_soft - mu_g) * inv_s;
                float pdf = (pi_g * inv_s * INV_SQRT_2PI) * __expf(-0.5f * z * z);
                prob += pdf;
                dprob += pdf * (-z * inv_s);
            }

            // C^1 smoothstep switching taper on [4.5, 5.0]
            float w_tap = 1.0f, dw_tap = 0.0f;
            if (d_soft > 4.5f) {
                float t = (d_soft - 4.5f) * 2.0f; // / 0.5
                w_tap = 1.0f - t * t * (3.0f - 2.0f * t);
                dw_tap = -12.0f * t * (1.0f - t);
            }
            my_gs += -(prob * w_tap);
            float dE_dd = -(dprob * w_tap + prob * dw_tap);
            float inv_sw = 1.0f / fmaxf(sum_w, 1e-30f);

            float gx = 0.0f, gy = 0.0f, gz = 0.0f;
            for (int k = 0; k < n_act; ++k) {
                float dx = hx - rp[3*k+0], dy = hy - rp[3*k+1], dz = hz - rp[3*k+2];
                float d = sqrtf(dx*dx + dy*dy + dz*dz + 1e-12f);
                float wk = __expf(-beta_sm * (d - dmin)) * inv_sw;
                float fac = (dE_dd * wk) / fmaxf(d, 1e-6f);
                gx += fac * dx; gy += fac * dy; gz += fac * dz;
            }
            atomicAdd(&s_grad_a[a_idx][0], gx);
            atomicAdd(&s_grad_a[a_idx][1], gy);
            atomicAdd(&s_grad_a[a_idx][2], gz);
        }

        // 4. Smooth PB steric-clash wall (parallel over (h, rec_atom))
        if (clash_weight > 0.0f && n_rec > 0) {
            for (int k = lane; k < n_rec; k += 32) {
                float rx = __ldg(rec_xyz + 3*k + 0);
                float ry = __ldg(rec_xyz + 3*k + 1);
                float rz = __ldg(rec_xyz + 3*k + 2);
                float rr = __ldg(rec_rad + k);
                for (int h = 0; h < nh; ++h) {
                    int a_idx = s_hidx[h];
                    float dx = s_coords[a_idx][0] - rx;
                    float dy = s_coords[a_idx][1] - ry;
                    float dz = s_coords[a_idx][2] - rz;
                    float r_allow = clash_ratio * (s_lrad[h] + rr);
                    float d2 = dx*dx + dy*dy + dz*dz;
                    if (d2 < r_allow * r_allow) {
                        float d = sqrtf(d2 + 1e-12f);
                        float ov = r_allow - d;
                        my_clash += clash_weight * ov * ov;
                        float fac = (-2.0f * clash_weight * ov) / fmaxf(d, 1e-6f);
                        atomicAdd(&s_grad_a[a_idx][0], fac * dx);
                        atomicAdd(&s_grad_a[a_idx][1], fac * dy);
                        atomicAdd(&s_grad_a[a_idx][2], fac * dz);
                    }
                }
            }
        }
        __syncwarp();

        float tot_vina = warp_reduce_sum(my_vina);
        float tot_gs = warp_reduce_sum(my_gs);
        float tot_clash = warp_reduce_sum(my_clash);

        // Thread 0: track monotone best, backprop atom forces -> Lie-algebra torsion gradient, Adam step!
        if (lane == 0) {
            float loss = tot_gs + lambda_vina * tot_vina + tot_clash;
            if (step == 0) {
                s_v_init = tot_vina;
                s_best_loss = loss;
                s_best_vina = tot_vina;
                for (int i = 0; i < D; ++i) s_best_delta[i] = s_delta[i];
            } else {
                float vmax = fmaxf(s_v_init + 2.0f, 0.0f);
                if (isfinite(loss) && loss < s_best_loss && tot_vina <= vmax) {
                    s_best_loss = loss;
                    s_best_vina = tot_vina;
                    for (int i = 0; i < D; ++i) s_best_delta[i] = s_delta[i];
                }
            }

            if (step < n_steps) {
                float p_node[MAX_R][3], o_node[MAX_R][3];
                for (int r = 0; r < nr; ++r) {
                    float px=0,py=0,pz=0,ox=0,oy=0,oz=0;
                    float rx0=s_r_orig[r][0], ry0=s_r_orig[r][1], rz0=s_r_orig[r][2];
                    for (int a = s_abeg[r]; a < s_aend[r]; ++a) {
                        float fx=s_grad_a[a][0], fy=s_grad_a[a][1], fz=s_grad_a[a][2];
                        float dx=s_coords[a][0]-rx0, dy=s_coords[a][1]-ry0, dz=s_coords[a][2]-rz0;
                        px+=fx; py+=fy; pz+=fz;
                        ox+=dy*fz-dz*fy; oy+=dz*fx-dx*fz; oz+=dx*fy-dy*fx;
                    }
                    p_node[r][0]=px; p_node[r][1]=py; p_node[r][2]=pz;
                    o_node[r][0]=ox; o_node[r][1]=oy; o_node[r][2]=oz;
                }
                for (int r = nr - 1; r >= 1; --r) {
                    int par = s_parent[r];
                    float ppx=p_node[r][0], ppy=p_node[r][1], ppz=p_node[r][2];
                    p_node[par][0]+=ppx; p_node[par][1]+=ppy; p_node[par][2]+=ppz;
                    float dx=s_r_orig[r][0]-s_r_orig[par][0], dy=s_r_orig[r][1]-s_r_orig[par][1], dz=s_r_orig[r][2]-s_r_orig[par][2];
                    o_node[par][0]+=o_node[r][0]+(dy*ppz-dz*ppy);
                    o_node[par][1]+=o_node[r][1]+(dz*ppx-dx*ppz);
                    o_node[par][2]+=o_node[r][2]+(dx*ppy-dy*ppx);
                }

                float g_del[6 + MAX_T];
                g_del[0] = p_node[0][0]; g_del[1] = p_node[0][1]; g_del[2] = p_node[0][2];

                // Exact SO(3) left-Jacobian transpose: J_l(dr)^T * tau
                float rx = s_delta[3], ry = s_delta[4], rz = s_delta[5];
                float tx = o_node[0][0], ty = o_node[0][1], tz = o_node[0][2];
                float th2 = rx*rx + ry*ry + rz*rz;
                float c1, c2;
                if (th2 < 1e-6f) {
                    c1 = 0.5f - th2 / 24.0f;
                    c2 = (1.0f / 6.0f) - th2 / 120.0f;
                } else {
                    float th = sqrtf(th2);
                    float s_th, c_th; __sincosf(th, &s_th, &c_th);
                    c1 = (1.0f - c_th) / th2;
                    c2 = (th - s_th) / (th2 * th);
                }
                // t_cross_r = tau x dr; r_cross_tr = dr x (tau x dr)
                float cx1 = ty*rz - tz*ry, cy1 = tz*rx - tx*rz, cz1 = tx*ry - ty*rx;
                float cx2 = ry*cz1 - rz*cy1, cy2 = rz*cx1 - rx*cz1, cz2 = rx*cy1 - ry*cx1;
                g_del[3] = tx + c1 * cx1 + c2 * cx2;
                g_del[4] = ty + c1 * cy1 + c2 * cy2;
                g_del[5] = tz + c1 * cz1 + c2 * cz2;

                for (int r = 1; r < nr; ++r)
                    g_del[6+r-1] = o_node[r][0]*s_r_axis[r][0] + o_node[r][1]*s_r_axis[r][1] + o_node[r][2]*s_r_axis[r][2];

                // Gradient sanitize + norm clip to 10.0
                float gn2 = 0.0f;
                for (int i = 0; i < D; ++i) {
                    if (!isfinite(g_del[i])) g_del[i] = 0.0f;
                    gn2 += g_del[i] * g_del[i];
                }
                float scale = (gn2 > 100.0f) ? (10.0f * rsqrtf(gn2)) : 1.0f;

                // Cosine-annealed Adam step
                float cur_lr = lr_base * (0.1f + 0.45f * (1.0f + cosf(M_PI_F * (float)step / (float)max(n_steps, 1))));
                beta1_pow *= 0.9f;
                beta2_pow *= 0.999f;
                float inv_bc1 = 1.0f / (1.0f - beta1_pow);
                float inv_bc2 = 1.0f / (1.0f - beta2_pow);

                for (int i = 0; i < D; ++i) {
                    float gi = g_del[i] * scale;
                    float mi = 0.9f * s_m[i] + 0.1f * gi;
                    float vi = 0.999f * s_v[i] + 0.001f * gi * gi;
                    s_m[i] = mi; s_v[i] = vi;
                    float mh = mi * inv_bc1;
                    float vh = vi * inv_bc2;
                    float upd = s_delta[i] - cur_lr * mh / (sqrtf(vh) + 1e-8f);
                    float lim = (i < 3) ? max_trans : ((i < 6) ? max_rot : max_tors);
                    s_delta[i] = fminf(fmaxf(upd, -lim), lim);
                }
            }
        }
        __syncwarp();
    }

    // Reconstruct final best_delta -> out_confs & out_heavy_xyz & out_vina!
    run_fk(s_best_delta);
    float* h_dst = out_heavy_xyz + (size_t)p_idx * MAX_A * 3;
    for (int h = lane; h < nh; h += 32) {
        int a = s_hidx[h];
        h_dst[3*h+0] = s_coords[a][0];
        h_dst[3*h+1] = s_coords[a][1];
        h_dst[3*h+2] = s_coords[a][2];
    }
    if (lane == 0) {
        float* c_dst = out_confs + (size_t)p_idx * (7 + MAX_T);
        c_dst[0] = s_t0[0] + s_best_delta[0];
        c_dst[1] = s_t0[1] + s_best_delta[1];
        c_dst[2] = s_t0[2] + s_best_delta[2];
        float dq_r[4], q_fin[4];
        rotvec_to_quat(s_best_delta[3], s_best_delta[4], s_best_delta[5], dq_r);
        quat_mul(dq_r, s_q0, q_fin); quat_norm(q_fin);
        c_dst[3]=q_fin[0]; c_dst[4]=q_fin[1]; c_dst[5]=q_fin[2]; c_dst[6]=q_fin[3];
        for (int t = 0; t < nt; ++t) c_dst[7+t] = norm_angle(s_th0[t] + s_best_delta[6+t]);
        out_vina[p_idx] = s_best_vina;
    }
}

extern "C" {

__global__ void init_acc_queues_kernel(int* next_chain, int* best_ord, int n_ligands) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_ligands) next_chain[i] = 0;
    if (i < n_ligands * 9) best_ord[i] = float_to_ord(1e25f);
}

void launch_accurate_vina_mc_stream(
    int bucket_id,  // -1 = XXS (28,6,7,200), 0 = S (40,8,9,400), 1 = M (72,18,19,1600), 2 = L (128,32,33,4096)
    const float* grid_fp32, int ni, int nj, int nk,
    float init_x, float init_y, float init_z, float spacing, float slope,
    const LigandDesc* lig_descs, const float* all_local_xyz, const uint8_t* all_xs,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis, const IntraPair* all_pairs,
    int n_ligands, int chains_per_lig, int base_search_depth, int depth_per_rot,
    int bfgs_explore_steps, int bfgs_polish_steps, int ls_trials,
    float v_grid_exp, float polish_raw_margin,
    int mutate_mode, float temp_init, float temp_final,
    int pol_start, int fast_exp, float mid_frac1, float prune_margin1, float mid_frac2, float prune_margin2,
    int* g_lig_next_chain, int* g_lig_best_ord,
    int force_bpl, unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    float* out_energies, float* out_confs, int out_conf_stride, void* stream_ptr
) {
    cudaStream_t st = (cudaStream_t)stream_ptr;
    VinaGridDesc gd{grid_fp32, ni, nj, nk, nj * nk, (size_t)ni * (size_t)nj * (size_t)nk,
        init_x, init_y, init_z,
        1.0f/spacing, 1.0f/spacing, 1.0f/spacing, spacing, spacing, spacing,
        (float)(ni-1), (float)(nj-1), (float)(nk-1), slope};
    int n_init = n_ligands * 9;
    init_acc_queues_kernel<<<(n_init + 255) / 256, 256, 0, st>>>(g_lig_next_chain, g_lig_best_ord, n_ligands);

    // Single-ligand / low-batch path (n_ligands < 8) + ALL Bucket 1 & 2 batches:
    // Warp-32 cooperative kernel keeps 128-192B stack (0 spills) vs 4.5-7.4KB local-mem stack in fastbatch!
    bool use_warp = (force_bpl >= 0 && bucket_id >= 0) && (n_ligands < 8 || bucket_id >= 1);
    if (use_warp) {
        int dev = 0, max_smem = 49152, sm_cnt = 108;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev);
        #define LAUNCH_WARP(MA, MT, MR, MP, SEST) do { \
            size_t ws_sz = sizeof(WarpMCState<MA, MT, MR>); \
            int nw = (bucket_id >= 1 && (size_t)(SEST) + 8 * ws_sz <= (size_t)max_smem && (bucket_id == 2 ? (max_smem >= 170000) : (max_smem >= 100000))) \
                ? 8 : (((size_t)(SEST) + 4 * ws_sz <= (size_t)max_smem) ? 4 : 2); \
            size_t dyn_bytes = (size_t)nw * ws_sz; \
            if ((size_t)(SEST) + dyn_bytes > 48000) { \
                cudaFuncSetAttribute( \
                    accurate_vina_mc_warp_kernel<MA, MT, MR, MP, 8>, \
                    cudaFuncAttributeMaxDynamicSharedMemorySize, \
                    (int)dyn_bytes); \
            } \
            int max_b = max(1, (chains_per_lig + nw - 1) / nw); \
            int mult = (bucket_id == 2) ? 2 : ((bucket_id == 1) ? 4 : 8); \
            int default_b = max(2, (mult * sm_cnt + n_ligands - 1) / n_ligands); \
            int want_b = (force_bpl > 0) ? force_bpl : default_b; \
            int blocks_per_lig = min(want_b, max_b); \
            dim3 grid(n_ligands, blocks_per_lig); \
            accurate_vina_mc_warp_kernel<MA, MT, MR, MP, 8><<<grid, nw * 32, dyn_bytes, st>>>( \
                gd, lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, \
                all_rel_origin, all_rel_axis, all_pairs, n_ligands, chains_per_lig, base_search_depth, depth_per_rot, \
                bfgs_explore_steps, bfgs_polish_steps, ls_trials, v_grid_exp, polish_raw_margin, \
                mutate_mode, temp_init, temp_final, pol_start, fast_exp, mid_frac1, prune_margin1, mid_frac2, prune_margin2, \
                g_lig_next_chain, g_lig_best_ord, base_seed, \
                box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, out_energies, out_confs); \
        } while (0)
        if (bucket_id == 0) {
            LAUNCH_WARP(40, 8, 9, 400, 4500);
        } else if (bucket_id == 1) {
            LAUNCH_WARP(72, 18, 19, 1600, 14800);
        } else {
            LAUNCH_WARP(128, 32, 33, 4096, 36500);
        }
        #undef LAUNCH_WARP
        return;
    }

    // Fast Group-A Batch Path (supports 8-octant spatial pruning!): bs=512 (XXS/S), bs=256 (M), bs=128 (L)!
    if (force_bpl >= 0 && fast_exp == 0) {
        #define LAUNCH_FB(MA, MT, MR, MP, BS, MB) do { \
            int bpl_def = max(1, (chains_per_lig + (BS) - 1) / (BS)); \
            int blocks_per_lig = (force_bpl > 0) ? force_bpl : bpl_def; \
            dim3 grid(n_ligands, blocks_per_lig); \
            accurate_vina_mc_fastbatch_kernel<MA, MT, MR, MP, 8, BS, MB><<<grid, BS, 0, st>>>( \
                gd, lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, \
                all_rel_origin, all_rel_axis, all_pairs, n_ligands, chains_per_lig, base_search_depth, depth_per_rot, \
                bfgs_explore_steps, bfgs_polish_steps, ls_trials, v_grid_exp, polish_raw_margin, \
                mutate_mode, temp_init, temp_final, pol_start, \
                mid_frac1, prune_margin1, mid_frac2, prune_margin2, \
                g_lig_next_chain, g_lig_best_ord, base_seed, \
                box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, out_energies, out_confs, out_conf_stride); \
        } while (0)
        if (bucket_id == -1) {
            LAUNCH_FB(28, 6, 7, 200, 512, 1);
        } else if (bucket_id == 0) {
            LAUNCH_FB(40, 8, 9, 400, 512, 1);
        } else if (bucket_id == 1) {
            LAUNCH_FB(72, 18, 19, 1600, 256, 1);
        } else {
            LAUNCH_FB(128, 32, 33, 4096, 128, 1);
        }
        #undef LAUNCH_FB
        return;
    }

    // Legacy fallback path (pruning enabled or forced serial bpl < 0)
    int blk_sz = 64;
    int max_b = max(1, chains_per_lig / blk_sz);
    int default_b = max(4, (648 + n_ligands - 1) / n_ligands);
    int want_b = (force_bpl > 0) ? force_bpl : default_b;
    int blocks_per_lig = min(want_b, max_b);
    dim3 grid(n_ligands, blocks_per_lig);
    #define LAUNCH_ACC(MA, MT, MR, MP) accurate_vina_mc_kernel<MA, MT, MR, MP, 8><<<grid, blk_sz, 0, st>>>( \
        gd, lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, \
        all_rel_origin, all_rel_axis, all_pairs, n_ligands, chains_per_lig, base_search_depth, depth_per_rot, \
        bfgs_explore_steps, bfgs_polish_steps, ls_trials, v_grid_exp, polish_raw_margin, \
        mutate_mode, temp_init, temp_final, pol_start, fast_exp, mid_frac1, prune_margin1, mid_frac2, prune_margin2, \
        g_lig_next_chain, g_lig_best_ord, base_seed, \
        box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, out_energies, out_confs)
    if (bucket_id <= 0) {
        LAUNCH_ACC(40, 8, 9, 400);
    } else if (bucket_id == 1) {
        LAUNCH_ACC(72, 18, 19, 1600);
    } else {
        LAUNCH_ACC(128, 32, 33, 4096);
    }
    #undef LAUNCH_ACC
}

void launch_accurate_vina_mc(
    int bucket_id,
    const float* grid_fp32, int ni, int nj, int nk,
    float init_x, float init_y, float init_z, float spacing, float slope,
    const LigandDesc* lig_descs, const float* all_local_xyz, const uint8_t* all_xs,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis, const IntraPair* all_pairs,
    int n_ligands, int chains_per_lig, int base_search_depth, int depth_per_rot,
    int bfgs_explore_steps, int bfgs_polish_steps, int ls_trials,
    float v_grid_exp, float polish_raw_margin,
    int mutate_mode, float temp_init, float temp_final,
    int pol_start, int fast_exp, float mid_frac1, float prune_margin1, float mid_frac2, float prune_margin2,
    int* g_lig_next_chain, int* g_lig_best_ord,
    int force_bpl, unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    float* out_energies, float* out_confs
) {
    int stride = (bucket_id == 0) ? 15 : ((bucket_id == 1) ? 25 : 39);
    launch_accurate_vina_mc_stream(
        bucket_id, grid_fp32, ni, nj, nk, init_x, init_y, init_z, spacing, slope,
        lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end,
        all_rel_origin, all_rel_axis, all_pairs, n_ligands, chains_per_lig, base_search_depth, depth_per_rot,
        bfgs_explore_steps, bfgs_polish_steps, ls_trials, v_grid_exp, polish_raw_margin,
        mutate_mode, temp_init, temp_final, pol_start, fast_exp, mid_frac1, prune_margin1, mid_frac2, prune_margin2,
        g_lig_next_chain, g_lig_best_ord, force_bpl, base_seed,
        box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, out_energies, out_confs, stride, nullptr
    );
}

void launch_cluster_and_expand_accurate(
    int bucket_id,
    const LigandDesc* lig_descs, const float* all_local_xyz,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis, const int* all_heavy_idx,
    const float* cand_energies, const float* cand_confs,
    int n_ligands, int n_seed_groups, int cands_per_group, int max_modes, float min_rmsd, float energy_range,
    int no_clash,
    int* out_group_counts, float* out_vina, float* out_centers, float* out_heavy_xyz,
    int* out_cand_idx, int* out_cluster_sizes
) {
    int n_blks = n_ligands * n_seed_groups;
    float r2 = min_rmsd * min_rmsd;
    #define LAUNCH_CLA(MA, MT, MR) cluster_and_expand_accurate_kernel<MA, MT, MR, 3072><<<n_blks, 64>>>( \
        lig_descs, all_local_xyz, all_rigid_parent, all_atom_begin, all_atom_end, \
        all_rel_origin, all_rel_axis, all_heavy_idx, cand_energies, cand_confs, \
        n_ligands, n_seed_groups, cands_per_group, max_modes, r2, energy_range, no_clash, \
        out_group_counts, out_vina, out_centers, out_heavy_xyz, out_cand_idx, out_cluster_sizes)
    if (bucket_id == 0) {
        LAUNCH_CLA(40, 8, 9);
    } else if (bucket_id == 1) {
        LAUNCH_CLA(72, 18, 19);
    } else {
        LAUNCH_CLA(128, 32, 33);
    }
    #undef LAUNCH_CLA
}

void launch_refine_genscore_vina_cuda(
    int bucket_id,
    const float* grid_fp32, int ni, int nj, int nk,
    float init_x, float init_y, float init_z, float spacing, float slope,
    const LigandDesc* lig_descs, const float* all_local_xyz, const uint8_t* all_xs,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis,
    const int* all_heavy_idx, const IntraPair* all_pairs,
    const float* lig_hrad,
    const float* rec_xyz, const float* rec_rad, int n_rec,
    const float* pocket_pos, int n_res, int max_res_atoms,
    const float* all_pi, const float* all_sigma, const float* all_mu,
    const int* pose_mdn_off, int n_gauss,
    const int* pose_lig_idx,
    const float* init_confs,
    int n_poses,
    float lambda_vina, int n_steps, float lr_base,
    float max_trans, float max_rot, float max_tors,
    float clash_ratio, float clash_weight,
    float* out_confs, float* out_heavy_xyz, float* out_vina
) {
    if (n_poses <= 0) return;
    VinaGridDesc gd{grid_fp32, ni, nj, nk, nj * nk, (size_t)ni * (size_t)nj * (size_t)nk,
        init_x, init_y, init_z,
        1.0f/spacing, 1.0f/spacing, 1.0f/spacing, spacing, spacing, spacing,
        (float)(ni-1), (float)(nj-1), (float)(nk-1), slope};
    #define LAUNCH_REF(MA, MT, MR, MP) refine_genscore_vina_cuda_kernel<MA, MT, MR, MP><<<n_poses, 32>>>( \
        gd, lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, \
        all_rel_origin, all_rel_axis, all_heavy_idx, all_pairs, lig_hrad, \
        rec_xyz, rec_rad, n_rec, pocket_pos, n_res, max_res_atoms, \
        all_pi, all_sigma, all_mu, pose_mdn_off, n_gauss, pose_lig_idx, init_confs, n_poses, \
        lambda_vina, n_steps, lr_base, max_trans, max_rot, max_tors, clash_ratio, clash_weight, \
        out_confs, out_heavy_xyz, out_vina)
    if (bucket_id == 0) {
        LAUNCH_REF(40, 8, 9, 400);
    } else if (bucket_id == 1) {
        LAUNCH_REF(72, 18, 19, 1600);
    } else {
        LAUNCH_REF(128, 32, 33, 4096);
    }
    #undef LAUNCH_REF
}

// ============================================================================
// PART 4: BIT-EXACT GPU POSEPOOL GREEDY RMSD DEDUPLICATION (1 WARP / LIST)
//   Eliminates GPU->CPU copy of [N*512, MAX_A, 3] and Python/NumPy dedup loops!
// ============================================================================
__global__ void gs_posepool_dedup_kernel(
    const float* __restrict__ heavy_xyz,  // [n_lig * exp_max_m, max_a, 3]
    const int* __restrict__ lig_cnts,     // [n_lig]
    const int* __restrict__ lig_nh,       // [n_lig]
    const int* __restrict__ orders,       // [n_lig * 3 * max_cand]
    int n_lig,
    int exp_max_m,
    int max_cand,
    int max_a,
    float r2_thr,
    int max_keep,
    int* __restrict__ out_kept,           // [n_lig * 3 * max_keep]
    int* __restrict__ out_nkept           // [n_lig * 3]
) {
    int task = blockIdx.x;
    if (task >= n_lig * 3) return;
    int lig_idx = task / 3;
    int lane = threadIdx.x; // 0..31 (max_keep <= 32)

    int cnt = lig_cnts[lig_idx];
    int nh = lig_nh[lig_idx];
    if (cnt <= 0 || nh <= 0) {
        if (lane == 0) out_nkept[task] = 0;
        return;
    }

    __shared__ float s_cand[128][3];
    __shared__ size_t s_kept_slot[32];
    const int* ord = orders + (size_t)task * (size_t)max_cand;
    int* kept_dst = out_kept + (size_t)task * (size_t)max_keep;
    size_t base_slot = (size_t)lig_idx * (size_t)exp_max_m;
    size_t pose_stride = (size_t)max_a * 3;
    float inv_nh = 1.0f / (float)nh;
    int n_kept = 0;
    int lim_keep = (max_keep <= 32) ? max_keep : 32;

    for (int ci = 0; ci < cnt; ++ci) {
        int idx = ord[ci];
        size_t cand_slot = base_slot + (size_t)idx;
        const float* c_ptr = heavy_xyz + cand_slot * pose_stride;
        for (int a = lane; a < nh; a += 32) {
            s_cand[a][0] = c_ptr[3 * a + 0];
            s_cand[a][1] = c_ptr[3 * a + 1];
            s_cand[a][2] = c_ptr[3 * a + 2];
        }
        __syncwarp();

        bool clash = false;
        if (lane < n_kept) {
            const float* k_ptr = heavy_xyz + s_kept_slot[lane] * pose_stride;
            float s2 = 0.0f;
            for (int a = 0; a < nh; ++a) {
                float dx = s_cand[a][0] - k_ptr[3 * a + 0];
                float dy = s_cand[a][1] - k_ptr[3 * a + 1];
                float dz = s_cand[a][2] - k_ptr[3 * a + 2];
                s2 += dx * dx + dy * dy + dz * dz;
            }
            if (s2 * inv_nh < r2_thr) clash = true;
        }
        unsigned mask = __ballot_sync(0xffffffffu, clash);
        if (mask == 0u) {
            if (lane == 0) {
                s_kept_slot[n_kept] = cand_slot;
                kept_dst[n_kept] = idx;
            }
            n_kept++;
            __syncwarp();
            if (n_kept >= lim_keep) break;
        }
    }
    if (lane == 0) out_nkept[task] = n_kept;
}

void launch_gs_posepool_dedup_gpu(
    const float* heavy_xyz,
    const int* lig_cnts,
    const int* lig_nh,
    const int* orders,
    int n_lig,
    int exp_max_m,
    int max_cand,
    int max_a,
    float min_rmsd,
    int max_keep,
    int* out_kept,
    int* out_nkept
) {
    if (n_lig <= 0) return;
    gs_posepool_dedup_kernel<<<n_lig * 3, 32>>>(
        heavy_xyz, lig_cnts, lig_nh, orders,
        n_lig, exp_max_m, max_cand, max_a,
        min_rmsd * min_rmsd, max_keep, out_kept, out_nkept
    );
}

}
