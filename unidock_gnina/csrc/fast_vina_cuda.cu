// FastVinaCUDA Production Engine (fast_vina_cuda_prod.cu)
// Exact AutoDock Vina physics + GNINA v1.3.3 24^3 CL3D fused-pool voxelizer
//   - Multi-bucket support:
//       Bucket S (0): MAX_A=40,  MAX_T=8,  MAX_R=9,  MAX_P=400   (standard drug-like ligands)
//       Bucket M (1): MAX_A=72,  MAX_T=18, MAX_R=19, MAX_P=1600  (large flexible ligands)
//       Bucket L (2): MAX_A=128, MAX_T=32, MAX_R=33, MAX_P=4096  (macrocycles / peptides)
//   - Deterministic LPT invariance via LigandDesc::seed_id
//   - Zero-stack active-channel-masked + 64-bit coalesced Pool24 CL3D FP16 voxelizer
//     (POOL_MODE=0: exact AvgPool3d(2,2) for crossdock; POOL_MODE=1: exact MaxPool3d(2,2) for dense_1.3)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#define NUM_XS_TYPES 19
#define M_PI_F 3.14159265358979323846f
#define EPS_FL 1e-6f

__device__ __constant__ float c_xs_radius[NUM_XS_TYPES] = {
    1.9f, 1.9f, 1.8f, 1.8f, 1.8f, 1.8f, 1.7f, 1.7f, 1.7f, 1.7f,
    2.0f, 2.1f, 1.5f, 1.8f, 2.0f, 2.2f, 2.2f, 2.3f, 1.2f
};

__device__ __constant__ uint32_t c_xs_hydro_mask =
    (1u << 0) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15);
__device__ __constant__ uint32_t c_xs_donor_mask =
    (1u << 3) | (1u << 5) | (1u << 7) | (1u << 9) | (1u << 18);
__device__ __constant__ uint32_t c_xs_acceptor_mask =
    (1u << 4) | (1u << 5) | (1u << 8) | (1u << 9);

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
    int seed_id; // original ligand index for deterministic LPT-invariant RNG!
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

// ============================================================================
// PART 1: ZERO-STACK ACTIVE-CHANNEL-MASKED + 64B COALESCED POOL24 VOXELIZER
// ============================================================================
template<int POOL_MODE, int MAX_A>
__global__ void vox_pool24_cl3d_fp16_prod_kernel(
    const float* __restrict__ rec_xyz,
    const int* __restrict__ rec_ch,
    const float* __restrict__ rec_rad,
    const int* __restrict__ cell_start,
    const int* __restrict__ cell_end,
    float cmin_x, float cmin_y, float cmin_z,
    float inv_cs, int ncx, int ncy, int ncz,
    const float* __restrict__ heavy_xyz,
    const int* __restrict__ pose_slots,
    const int* __restrict__ pose_ligs,
    const int* __restrict__ lig_nh,
    const int* __restrict__ lig_hch,
    const float* __restrict__ lig_hrad,
    const float* __restrict__ centers,
    __half* __restrict__ out_cl3d_24
) {
    const int brick_id = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..63

    const int bz = brick_id % 12;
    const int btmp = brick_id / 12;
    const int by = btmp % 12;
    const int bx = btmp / 12;

    const int slot = pose_slots[b];
    const int lig = pose_ligs[b];
    const float ox = centers[(size_t)slot * 3 + 0] - 11.75f;
    const float oy = centers[(size_t)slot * 3 + 1] - 11.75f;
    const float oz = centers[(size_t)slot * 3 + 2] - 11.75f;

    const float bx0 = ox + (float)(bx * 4) * 0.5f;
    const float by0 = oy + (float)(by * 4) * 0.5f;
    const float bz0 = oz + (float)(bz * 4) * 0.5f;
    const float bx1 = bx0 + 1.5f;
    const float by1 = by0 + 1.5f;
    const float bz1 = bz0 + 1.5f;

    constexpr float MAX_RCUT = 3.50f;
    constexpr int MAX_LOCAL_REC = 160;
    __shared__ float s_rx[MAX_LOCAL_REC], s_ry[MAX_LOCAL_REC], s_rz[MAX_LOCAL_REC];
    __shared__ float s_rinvr[MAX_LOCAL_REC], s_rr2[MAX_LOCAL_REC], s_rrc2[MAX_LOCAL_REC];
    __shared__ uint8_t s_rc[MAX_LOCAL_REC];
    __shared__ int s_nrec;

    __shared__ float s_lx[MAX_A], s_ly[MAX_A], s_lz[MAX_A];
    __shared__ float s_linvr[MAX_A], s_lr2[MAX_A], s_lrc2[MAX_A];
    __shared__ uint8_t s_lc[MAX_A];
    __shared__ int s_nlig;

    __shared__ uint32_t s_ch_mask;
    __shared__ float s_vox[64][29];
    __shared__ __align__(8) __half s_out[8][28];

    if (tid == 0) { s_nrec = 0; s_nlig = 0; s_ch_mask = 0u; }
    __syncthreads();

    uint32_t local_mask = 0u;

    int cx0 = max(0, (int)floorf((bx0 - MAX_RCUT - cmin_x) * inv_cs));
    int cx1 = min(ncx - 1, (int)floorf((bx1 + MAX_RCUT - cmin_x) * inv_cs));
    int cy0 = max(0, (int)floorf((by0 - MAX_RCUT - cmin_y) * inv_cs));
    int cy1 = min(ncy - 1, (int)floorf((by1 + MAX_RCUT - cmin_y) * inv_cs));
    int cz0 = max(0, (int)floorf((bz0 - MAX_RCUT - cmin_z) * inv_cs));
    int cz1 = min(ncz - 1, (int)floorf((bz1 + MAX_RCUT - cmin_z) * inv_cs));

    if (cx0 <= cx1 && cy0 <= cy1 && cz0 <= cz1) {
        int ncx_l = cx1 - cx0 + 1, ncy_l = cy1 - cy0 + 1, ncz_l = cz1 - cz0 + 1;
        int tot_cells = ncx_l * ncy_l * ncz_l;
        for (int ci = tid; ci < tot_cells; ci += 64) {
            int dz = ci % ncz_l, ct = ci / ncz_l, dy = ct % ncy_l, dx = ct / ncy_l;
            int cell_id = ((cx0 + dx) * ncy + (cy0 + dy)) * ncz + (cz0 + dz);
            int st = cell_start[cell_id], en = cell_end[cell_id];
            for (int a = st; a < en; ++a) {
                float ax = __ldg(&rec_xyz[3*a+0]), ay = __ldg(&rec_xyz[3*a+1]), az = __ldg(&rec_xyz[3*a+2]);
                float r = __ldg(&rec_rad[a]);
                float rc = 1.5f * r;
                if (ax + rc >= bx0 && ax - rc <= bx1 &&
                    ay + rc >= by0 && ay - rc <= by1 &&
                    az + rc >= bz0 && az - rc <= bz1) {
                    int ch = __ldg(&rec_ch[a]);
                    if (ch >= 0 && ch < 14) {
                        int dst = atomicAdd(&s_nrec, 1);
                        if (dst < MAX_LOCAL_REC) {
                            s_rx[dst]=ax; s_ry[dst]=ay; s_rz[dst]=az;
                            s_rinvr[dst]=1.0f/r; s_rr2[dst]=r*r; s_rrc2[dst]=2.25f*r*r;
                            s_rc[dst]=(uint8_t)ch;
                            local_mask |= (1u << ch);
                        }
                    }
                }
            }
        }
    }

    const int nh = lig_nh[lig];
    const float* pose_hxyz = heavy_xyz + (size_t)slot * (size_t)MAX_A * 3;
    const int* hch_row = lig_hch + (size_t)lig * (size_t)MAX_A;
    const float* hrad_row = lig_hrad + (size_t)lig * (size_t)MAX_A;
    for (int i = tid; i < nh; i += 64) {
        float ax = pose_hxyz[3*i+0], ay = pose_hxyz[3*i+1], az = pose_hxyz[3*i+2];
        float r = hrad_row[i];
        float rc = 1.5f * r;
        if (ax + rc >= bx0 && ax - rc <= bx1 &&
            ay + rc >= by0 && ay - rc <= by1 &&
            az + rc >= bz0 && az - rc <= bz1) {
            int ch = hch_row[i];
            if (ch >= 14 && ch < 28) {
                int dst = atomicAdd(&s_nlig, 1);
                if (dst < MAX_A) {
                    s_lx[dst]=ax; s_ly[dst]=ay; s_lz[dst]=az;
                    s_linvr[dst]=1.0f/r; s_lr2[dst]=r*r; s_lrc2[dst]=2.25f*r*r;
                    s_lc[dst]=(uint8_t)ch;
                    local_mask |= (1u << ch);
                }
            }
        }
    }
    if (local_mask) atomicOr(&s_ch_mask, local_mask);
    __syncthreads();

    const uint32_t ch_mask = s_ch_mask;
    const size_t pose_base = (size_t)b * (24 * 24 * 24 * 28);

    if (ch_mask == 0u) {
        if (tid < 56) {
            int o_sc = tid / 7, w64 = tid % 7;
            int ox_p = bx * 2 + (o_sc >> 2), oy_p = by * 2 + ((o_sc >> 1) & 1), oz_p = bz * 2 + (o_sc & 1);
            uint64_t* dst64 = (uint64_t*)(out_cl3d_24 + pose_base
                + ((size_t)ox_p * 576 + (size_t)oy_p * 24 + (size_t)oz_p) * 28);
            dst64[w64] = 0ULL;
        }
        return;
    }

    if (tid < 56) ((uint64_t*)s_out)[tid] = 0ULL;
    for (uint32_t m = ch_mask; m; m &= (m - 1)) {
        int c = __ffs(m) - 1;
        s_vox[tid][c] = 0.0f;
    }

    const int sc = tid >> 3, sub = tid & 7;
    const int sc_x = sc >> 2, sc_y = (sc >> 1) & 1, sc_z = sc & 1;
    const int sub_x = sub >> 2, sub_y = (sub >> 1) & 1, sub_z = sub & 1;
    const int ix = (bx * 2 + sc_x) * 2 + sub_x;
    const int iy = (by * 2 + sc_y) * 2 + sub_y;
    const int iz = (bz * 2 + sc_z) * 2 + sub_z;
    const float vx = ox + (float)ix * 0.5f;
    const float vy = oy + (float)iy * 0.5f;
    const float vz = oz + (float)iz * 0.5f;

    constexpr float INV_E2 = 0.1353352832366127f;
    constexpr float cA = 4.0f * INV_E2;
    constexpr float cB = -12.0f * INV_E2;
    constexpr float cC = 9.0f * INV_E2;

    const int n_loc_rec = min(s_nrec, MAX_LOCAL_REC);
    const int n_loc_lig = min(s_nlig, MAX_A);

    for (int i = 0; i < n_loc_rec; ++i) {
        float dx = vx - s_rx[i], dy = vy - s_ry[i], dz = vz - s_rz[i];
        float d2 = dx*dx + dy*dy + dz*dz;
        if (d2 <= s_rrc2[i]) {
            float inv_r = s_rinvr[i];
            float val;
            if (d2 <= s_rr2[i]) {
                val = __expf(-2.0f * d2 * inv_r * inv_r);
            } else {
                float q = sqrtf(d2) * inv_r;
                val = fmaxf((cA * q + cB) * q + cC, 0.0f);
            }
            s_vox[tid][s_rc[i]] += val;
        }
    }
    for (int i = 0; i < n_loc_lig; ++i) {
        float dx = vx - s_lx[i], dy = vy - s_ly[i], dz = vz - s_lz[i];
        float d2 = dx*dx + dy*dy + dz*dz;
        if (d2 <= s_lrc2[i]) {
            float inv_r = s_linvr[i];
            float val;
            if (d2 <= s_lr2[i]) {
                val = __expf(-2.0f * d2 * inv_r * inv_r);
            } else {
                float q = sqrtf(d2) * inv_r;
                val = fmaxf((cA * q + cB) * q + cC, 0.0f);
            }
            s_vox[tid][s_lc[i]] += val;
        }
    }

    const int warp_sc = (tid & 31) >> 3;
    const uint32_t mask = 0xFFu << (warp_sc * 8);
    for (uint32_t m = ch_mask; m; m &= (m - 1)) {
        int c = __ffs(m) - 1;
        float v = s_vox[tid][c];
        if constexpr (POOL_MODE == 0) {
            v += __shfl_xor_sync(mask, v, 4);
            v += __shfl_xor_sync(mask, v, 2);
            v += __shfl_xor_sync(mask, v, 1);
            if (sub == 0) s_out[sc][c] = __float2half(v * 0.125f);
        } else {
            v = fmaxf(v, __shfl_xor_sync(mask, v, 4));
            v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
            v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
            if (sub == 0) s_out[sc][c] = __float2half(v);
        }
    }
    __syncthreads();

    if (tid < 56) {
        int o_sc = tid / 7, w64 = tid % 7;
        int ox_p = bx * 2 + (o_sc >> 2), oy_p = by * 2 + ((o_sc >> 1) & 1), oz_p = bz * 2 + (o_sc & 1);
        uint64_t* dst64 = (uint64_t*)(out_cl3d_24 + pose_base
            + ((size_t)ox_p * 576 + (size_t)oy_p * 24 + (size_t)oz_p) * 28);
        dst64[w64] = ((uint64_t*)s_out)[tid];
    }
}

// ============================================================================
// PART 2: EXACT VINA GRIDS & EXACT V10 L-BFGS(m=3) MC KERNEL (BUCKETS S/M/L)
// ============================================================================
__device__ __forceinline__ float vina_pair_energy_raw(float r, float r_opt, bool is_hydro, bool is_hb) {
    if (r >= VINA_CUTOFF) return 0.0f;
    float d = r - r_opt;
    float g1 = __expf(-4.0f * d * d), dm3 = d - 3.0f, g2 = __expf(-0.25f * dm3 * dm3);
    float e = W_GAUSS1 * g1 + W_GAUSS2 * g2;
    if (d < 0.0f) e += W_REPULSE * d * d;
    if (is_hydro) { if (d <= 0.5f) e += W_HYDRO; else if (d < 1.5f) e += W_HYDRO * (1.5f - d); }
    if (is_hb) { if (d <= -0.7f) e += W_HBOND; else if (d < 0.0f) e += W_HBOND * (-d / 0.7f); }
    return e;
}

__global__ void build_vina_lut_prod_kernel(float* __restrict__ lut) {
    int pair_id = blockIdx.x;
    if (pair_id >= NUM_XS_TYPES * NUM_XS_TYPES) return;
    int t1 = pair_id / NUM_XS_TYPES, t2 = pair_id % NUM_XS_TYPES, tid = threadIdx.x;
    float r_opt = c_xs_radius[t1] + c_xs_radius[t2];
    uint32_t b1 = 1u << t1, b2 = 1u << t2;
    bool is_hydro = ((c_xs_hydro_mask & b1) != 0) && ((c_xs_hydro_mask & b2) != 0);
    bool is_hb = (((c_xs_donor_mask & b1) != 0) && ((c_xs_acceptor_mask & b2) != 0)) ||
                 (((c_xs_acceptor_mask & b1) != 0) && ((c_xs_donor_mask & b2) != 0));
    __shared__ float raw_e[2049];
    for (int i = tid; i <= 2048; i += blockDim.x)
        raw_e[i] = vina_pair_energy_raw(sqrtf((float)i / 32.0f), r_opt, is_hydro, is_hb);
    __syncthreads();
    float* dst = lut + (size_t)pair_id * 2048;
    for (int i = tid; i < 2048; i += blockDim.x) {
        float e0 = raw_e[i], e1 = (i + 1 < 2048) ? raw_e[i + 1] : 0.0f;
        dst[i] = 0.5f * (e0 + e1);
    }
}

__global__ void build_vina_grids_prod_kernel(
    const float* __restrict__ rec_xyz, const uint8_t* __restrict__ rec_xs, int n_rec,
    const float* __restrict__ lut, float* __restrict__ grids_fp32,
    int ni, int nj, int nk, float init_x, float init_y, float init_z, float spacing
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pts = ni * nj * nk;
    if (idx >= n_pts) return;
    int iz = idx % nk, tmp = idx / nk, iy = tmp % nj, ix = tmp / nj;
    float gx = init_x + ix * spacing, gy = init_y + iy * spacing, gz = init_z + iz * spacing;
    float acc[NUM_XS_TYPES];
    #pragma unroll
    for (int t = 0; t < NUM_XS_TYPES; ++t) acc[t] = 0.0f;
    for (int a = 0; a < n_rec; ++a) {
        int rt = (int)rec_xs[a];
        if (rt >= NUM_XS_TYPES) continue;
        float dx = gx - rec_xyz[3*a+0]; if (fabsf(dx) >= VINA_CUTOFF) continue;
        float dy = gy - rec_xyz[3*a+1]; if (fabsf(dy) >= VINA_CUTOFF) continue;
        float dz = gz - rec_xyz[3*a+2];
        float r2 = dx*dx + dy*dy + dz*dz;
        if (r2 >= VINA_CUTOFF_SQ) continue;
        int bin = (int)(r2 * 32.0f); if (bin > 2047) bin = 2047;
        const float* row = lut + (size_t)rt * NUM_XS_TYPES * 2048;
        #pragma unroll
        for (int pt = 0; pt < NUM_XS_TYPES; ++pt) acc[pt] += __ldg(&row[(size_t)pt * 2048 + bin]);
    }
    size_t stride = (size_t)n_pts;
    #pragma unroll
    for (int t = 0; t < NUM_XS_TYPES; ++t) grids_fp32[(size_t)t * stride + idx] = acc[t];
}

__device__ __forceinline__ void quat_to_rotmat(const float q[4], float R[9]) {
    float a=q[0], b=q[1], c=q[2], d=q[3];
    float aa=a*a, bb=b*b, cc=c*c, dd=d*d;
    float ab=a*b, ac=a*c, ad=a*d, bc=b*c, bd=b*d, cd=c*d;
    R[0]=aa+bb-cc-dd; R[1]=2.0f*(bc-ad); R[2]=2.0f*(ac+bd);
    R[3]=2.0f*(bc+ad); R[4]=aa-bb+cc-dd; R[5]=2.0f*(cd-ab);
    R[6]=2.0f*(bd-ac); R[7]=2.0f*(ab+cd); R[8]=aa-bb-cc+dd;
}
__device__ __forceinline__ void quat_mul(const float qa[4], const float qb[4], float out[4]) {
    float a0=qa[0], a1=qa[1], a2=qa[2], a3=qa[3];
    float b0=qb[0], b1=qb[1], b2=qb[2], b3=qb[3];
    out[0]=a0*b0-a1*b1-a2*b2-a3*b3;
    out[1]=a0*b1+a1*b0+a2*b3-a3*b2;
    out[2]=a0*b2-a1*b3+a2*b0+a3*b1;
    out[3]=a0*b3+a1*b2-a2*b1+a3*b0;
}
__device__ __forceinline__ void quat_norm(float q[4]) {
    float inv = rsqrtf(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]+1e-12f);
    q[0]*=inv; q[1]*=inv; q[2]*=inv; q[3]*=inv;
}
__device__ __forceinline__ void rotvec_to_quat(float rx, float ry, float rz, float q[4]) {
    float ang = sqrtf(rx*rx+ry*ry+rz*rz);
    if (ang > EPS_FL) {
        float s, c; __sincosf(0.5f * ang, &s, &c);
        float inv_a = s / ang;
        q[0]=c; q[1]=rx*inv_a; q[2]=ry*inv_a; q[3]=rz*inv_a;
    } else { q[0]=1.0f; q[1]=0.0f; q[2]=0.0f; q[3]=0.0f; }
}
__device__ __forceinline__ void axis_angle_to_quat(const float ax[3], float ang, float q[4]) {
    float s, c; __sincosf(0.5f * ang, &s, &c);
    q[0]=c; q[1]=ax[0]*s; q[2]=ax[1]*s; q[3]=ax[2]*s;
}
__device__ __forceinline__ float norm_angle(float a) {
    a = fmodf(a + M_PI_F, 2.0f * M_PI_F);
    if (a < 0.0f) a += 2.0f * M_PI_F;
    return a - M_PI_F;
}
__device__ __forceinline__ void curl_deriv(float &e, float g[3], float v) {
    if (e > 0.0f && v < 1e20f) {
        float tmp = (v < EPS_FL) ? 0.0f : (v / (v + e));
        e *= tmp; float tmp2 = tmp * tmp;
        g[0]*=tmp2; g[1]*=tmp2; g[2]*=tmp2;
    }
}
__device__ __forceinline__ float curl_e_only(float e, float v) {
    if (e > 0.0f && v < 1e20f) return e * (v / (v + e));
    return e;
}

__device__ __forceinline__ float eval_grid_pt_prod(
    const VinaGridDesc& gd, int xs_type, float px, float py, float pz,
    float v_cap, float deriv[3], float &raw_e_acc
) {
    float sx = (px - gd.init_x) * gd.factor_x;
    float sy = (py - gd.init_y) * gd.factor_y;
    float sz = (pz - gd.init_z) * gd.factor_z;
    float mx=0.0f, my=0.0f, mz=0.0f;
    int rx=0, ry=0, rz=0, x0, y0, z0;
    if (sx < 0.0f) { mx=-sx; rx=-1; x0=0; sx=0.0f; }
    else if (sx >= gd.dim_m1_x) { mx=sx-gd.dim_m1_x; rx=1; x0=gd.ni-2; sx=1.0f; }
    else { x0=(int)sx; sx-=(float)x0; }
    if (sy < 0.0f) { my=-sy; ry=-1; y0=0; sy=0.0f; }
    else if (sy >= gd.dim_m1_y) { my=sy-gd.dim_m1_y; ry=1; y0=gd.nj-2; sy=1.0f; }
    else { y0=(int)sy; sy-=(float)y0; }
    if (sz < 0.0f) { mz=-sz; rz=-1; z0=0; sz=0.0f; }
    else if (sz >= gd.dim_m1_z) { mz=sz-gd.dim_m1_z; rz=1; z0=gd.nk-2; sz=1.0f; }
    else { z0=(int)sz; sz-=(float)z0; }
    float penalty = gd.slope * (mx*gd.factor_inv_x + my*gd.factor_inv_y + mz*gd.factor_inv_z);
    const float* g = gd.data + (size_t)xs_type * gd.nijk;
    int njk = gd.njk, nk = gd.nk;
    int idx000 = x0 * njk + y0 * nk + z0;
    float f000=__ldg(&g[idx000]);           float f001=__ldg(&g[idx000+1]);
    float f010=__ldg(&g[idx000+nk]);        float f011=__ldg(&g[idx000+nk+1]);
    float f100=__ldg(&g[idx000+njk]);       float f101=__ldg(&g[idx000+njk+1]);
    float f110=__ldg(&g[idx000+njk+nk]);    float f111=__ldg(&g[idx000+njk+nk+1]);
    float c00=f000+sx*(f100-f000), c01=f001+sx*(f101-f001);
    float c10=f010+sx*(f110-f010), c11=f011+sx*(f111-f011);
    float c0 =c00 +sy*(c10 -c00 ), c1 =c01 +sy*(c11 -c01 );
    float f  =c0  +sz*(c1  -c0  );
    raw_e_acc += curl_e_only(f, 1000.0f) + penalty;
    float omy=1.0f-sy, omz=1.0f-sz;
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

__device__ __forceinline__ float eval_vina_pair_lut_prod(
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

template<int MAX_A, int MAX_T, int MAX_R, int MAX_P, int LBFGS_M>
__global__ void fast_vina_mc_prod_kernel(
    const VinaGridDesc gd,
    const LigandDesc* __restrict__ lig_descs,
    const float* __restrict__ all_local_xyz, const uint8_t* __restrict__ all_xs,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis, const IntraPair* __restrict__ all_pairs,
    int n_ligands, int chains_per_lig, int search_depth,
    int bfgs_explore_steps, int bfgs_polish_steps, int ls_trials,
    float v_grid_exp, float polish_raw_margin, unsigned long long base_seed,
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
    __shared__ int s_next_chain;

    int per_blk = (chains_per_lig + gridDim.y - 1) / gridDim.y;
    int c_start = blockIdx.y * per_blk;
    int c_end = min(c_start + per_blk, chains_per_lig);

    if (tid == 0) { s_desc = lig_descs[lig_idx]; s_next_chain = c_start + blockDim.x; }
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
    const int n_exp = (bfgs_explore_steps > 0) ? bfgs_explore_steps : ((25 + na) / 3);
    const int n_pol = (bfgs_polish_steps > 0) ? bfgs_polish_steps : ((25 + na) / 3);
    const float gr = fmaxf(s_desc.gyration_r, 0.5f);
    const size_t seed_lig = (size_t)s_desc.seed_id;

    float coords[MAX_A][3], r_orig[MAX_R][3], r_axis[MAX_R][3], r_quat[MAX_R][4];
    float cur_conf[7+MAX_T], best_conf[7+MAX_T], x[7+MAX_T], x_orig[7+MAX_T], x_eval[7+MAX_T];
    float g[6+MAX_T], g_eval[6+MAX_T], p_dir[6+MAX_T];
    float l_s[LBFGS_M][6+MAX_T], l_y[LBFGS_M][6+MAX_T], l_rho[LBFGS_M];
    int l_cnt = 0, l_head = 0;
    float l_gamma = 1.0f;
    curandStatePhilox4_32_10_t rng;

    auto conf_inc = [&](const float base[7+MAX_T], const float dir[6+MAX_T], float a, float dst[7+MAX_T]) {
        dst[0]=base[0]+a*dir[0]; dst[1]=base[1]+a*dir[1]; dst[2]=base[2]+a*dir[2];
        float dq[4]; rotvec_to_quat(a*dir[3], a*dir[4], a*dir[5], dq);
        quat_mul(dq, &base[3], &dst[3]); quat_norm(&dst[3]);
        for (int t = 0; t < nt; ++t) dst[7+t] = norm_angle(base[7+t] + a*dir[6+t]);
    };
    auto mutate_into_x = [&]() {
        for (int i = 0; i < 7 + nt; ++i) x[i] = cur_conf[i];
        int which = curand(&rng) % (2 + nt);
        float sx, sy, sz, sw;
        while (true) {
            float4 r4 = curand_uniform4(&rng);
            sx=(r4.x-0.5f)*2.0f; sy=(r4.y-0.5f)*2.0f; sz=(r4.z-0.5f)*2.0f; sw=r4.w;
            if (sx*sx + sy*sy + sz*sz < 1.0f) break;
        }
        if (which == 0) { x[0]+=2.0f*sx; x[1]+=2.0f*sy; x[2]+=2.0f*sz; }
        else if (which == 1) {
            float fac = 2.0f / gr, dq[4]; rotvec_to_quat(fac*sx, fac*sy, fac*sz, dq);
            float qold[4] = {x[3], x[4], x[5], x[6]};
            quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
        } else x[7 + (which - 2)] = (sw - 0.5f) * 2.0f * M_PI_F;
    };

    int chain_local = c_start + tid;
    int state = (chain_local < c_end) ? 0 : 2;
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
        mutate_into_x();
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
                            float f[3]; eval_e += eval_grid_pt_prod(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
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
                    r_axis[r][0]=R_par[0]*rax+R_par[1]*ray+R_par[2]*raz;
                    r_axis[r][1]=R_par[3]*rax+R_par[4]*ray+R_par[5]*raz;
                    r_axis[r][2]=R_par[6]*rax+R_par[7]*ray+R_par[8]*raz;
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
                            float f[3]; eval_e += eval_grid_pt_prod(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
                            px+=f[0]; py+=f[1]; pz+=f[2]; ox+=dy*f[2]-dz*f[1]; oy+=dz*f[0]-dx*f[2]; oz+=dx*f[1]-dy*f[0];
                        }
                    }
                    p_node[r][0]=px; p_node[r][1]=py; p_node[r][2]=pz; o_node[r][0]=ox; o_node[r][1]=oy; o_node[r][2]=oz;
                }
                if (np > 0) {
                    int cur_ra=-1, cur_rb=-1, cur_ai=-1;
                    float ax=0,ay=0,az=0, roa_x=0,roa_y=0,roa_z=0, rob_x=0,rob_y=0,rob_z=0;
                    float pra_x=0,pra_y=0,pra_z=0, ora_x=0,ora_y=0,ora_z=0;
                    float prb_x=0,prb_y=0,prb_z=0, orb_x=0,orb_y=0,orb_z=0;
                    for (int p = 0; p < np; ++p) {
                        IntraPair ip = s_pairs[p];
                        int ai=(int)ip.a, bi=(int)ip.b;
                        int ra=(int)s_atom_rigid[ai], rb=(int)s_atom_rigid[bi];
                        if (ra != cur_ra || rb != cur_rb) {
                            if (cur_ra >= 0) {
                                p_node[cur_ra][0]-=pra_x; p_node[cur_ra][1]-=pra_y; p_node[cur_ra][2]-=pra_z;
                                o_node[cur_ra][0]-=ora_x; o_node[cur_ra][1]-=ora_y; o_node[cur_ra][2]-=ora_z;
                                p_node[cur_rb][0]+=prb_x; p_node[cur_rb][1]+=prb_y; p_node[cur_rb][2]+=prb_z;
                                o_node[cur_rb][0]+=orb_x; o_node[cur_rb][1]+=orb_y; o_node[cur_rb][2]+=orb_z;
                            }
                            cur_ra=ra; cur_rb=rb;
                            roa_x=r_orig[ra][0]; roa_y=r_orig[ra][1]; roa_z=r_orig[ra][2];
                            rob_x=r_orig[rb][0]; rob_y=r_orig[rb][1]; rob_z=r_orig[rb][2];
                            pra_x=pra_y=pra_z=ora_x=ora_y=ora_z=0.0f;
                            prb_x=prb_y=prb_z=orb_x=orb_y=orb_z=0.0f;
                        }
                        if (ai != cur_ai) { cur_ai=ai; ax=coords[ai][0]; ay=coords[ai][1]; az=coords[ai][2]; }
                        float bx=coords[bi][0], by=coords[bi][1], bz=coords[bi][2];
                        float rx=bx-ax, ry=by-ay, rz=bz-az;
                        float r2=rx*rx+ry*ry+rz*rz;
                        if (r2 < VINA_CUTOFF_SQ) {
                            float fp[3];
                            eval_e += eval_vina_pair_lut_prod(r2, ip.r_opt, ip.flags, v_intra, rx, ry, rz, s_dlut, fp, eval_raw_e);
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
                    if (gg < 1e-8f || (bfgs_step >= 5 && df >= 0.0f && df < 2e-3f) || (bfgs_step + 1 >= bfgs_max_it)) {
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
                            l_cnt=0; l_head=0; l_gamma=1.0f; pg=0.0f;
                            for (int i = 0; i < D; ++i) { p_dir[i] = -g[i]; pg -= g[i]*g[i]; }
                        }
                        bfgs_step++; ls_tr=0; alpha=1.0f; conf_inc(x, p_dir, alpha, x_eval);
                    }
                }
            }

            if (bfgs_finished) {
                if (!(f0 <= f_orig)) {
                    f0 = f_orig; f0_raw = f_orig_raw;
                    for (int i = 0; i < 7 + nt; ++i) x[i] = x_orig[i];
                }
                if (phase == 0) {
                    bool accepted = (mc_step == 0) || (f0 < cur_e) ||
                                    (curand_uniform(&rng) < __expf((cur_e - f0) / 1.2f));
                    bool trig_pol = false;
                    if (accepted) {
                        cur_e = f0;
                        for (int i = 0; i < 7 + nt; ++i) cur_conf[i] = x[i];
                        if (cur_e < best_e && (polish_raw_margin <= 0.0f || mc_step == 0 || f0_raw < best_e + polish_raw_margin))
                            trig_pol = true;
                    }
                    if (trig_pol) {
                        phase=1; v_intra=1000.0f; v_grid=1000.0f; bfgs_max_it=n_pol;
                        for (int i = 0; i < 7 + nt; ++i) { x[i]=cur_conf[i]; x_eval[i]=cur_conf[i]; }
                        state=0;
                    } else {
                        mc_step++;
                        if (mc_step < search_depth) {
                            v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp; mutate_into_x();
                            for (int i = 0; i < 7 + nt; ++i) x_eval[i] = x[i];
                            state=0;
                        } else state=2;
                    }
                } else {
                    cur_e = f0;
                    for (int i = 0; i < 7 + nt; ++i) cur_conf[i] = x[i];
                    if (f0 < best_e) { best_e = f0; for (int i = 0; i < 7 + nt; ++i) best_conf[i] = x[i]; }
                    phase=0; mc_step++;
                    if (mc_step < search_depth) {
                        v_intra=10.0f; v_grid=v_grid_exp; bfgs_max_it=n_exp; mutate_into_x();
                        for (int i = 0; i < 7 + nt; ++i) x_eval[i] = x[i];
                        state=0;
                    } else state=2;
                }

                if (state == 2) {
                    size_t gchain = (size_t)lig_idx * (size_t)chains_per_lig + (size_t)chain_local;
                    out_energies[gchain] = best_e;
                    float* dst = out_confs + gchain * (7 + MAX_T);
                    for (int i = 0; i < 7 + nt; ++i) dst[i] = best_conf[i];
                    int next_c = atomicAdd(&s_next_chain, 1);
                    if (next_c < c_end) { chain_local = next_c; init_new_chain(chain_local); }
                }
            }
        }
    }
}

template<int MAX_A, int MAX_T, int MAX_R, int MAX_CAND>
__global__ void cluster_and_expand_prod_kernel(
    const LigandDesc* __restrict__ lig_descs, const float* __restrict__ all_local_xyz,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis, const int* __restrict__ all_heavy_idx,
    const float* __restrict__ cand_energies, const float* __restrict__ cand_confs,
    int n_ligands, int n_seed_groups, int cands_per_group, int max_modes, float min_rmsd_sq, float energy_range,
    int* __restrict__ out_group_counts, float* __restrict__ out_vina, float* __restrict__ out_centers,
    float* __restrict__ out_heavy_xyz, int* __restrict__ out_cand_idx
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
        for (int i = 0; i < nv; ++i) { if (s_e[s_ord[i]] <= min_e + energy_range) nv2++; else break; }
        s_n_valid = nv2;
    }
    __syncthreads();
    int nv = s_n_valid;
    if (nv == 0) { if (tid == 0) out_group_counts[grp_id] = 0; return; }
    if (tid == 0) {
        float coords[MAX_A][3], r_orig[MAX_R][3], r_axis[MAX_R][3], r_quat[MAX_R][4], R_cur[9], R_par[9];
        size_t out_base = (size_t)grp_id * (size_t)max_modes;
        int n_kept = 0;
        for (int ci = 0; ci < nv && n_kept < max_modes; ++ci) {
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
            bool too_close = false;
            for (int k = 0; k < n_kept; ++k) {
                const float* prev = out_heavy_xyz + (out_base + k) * (size_t)MAX_A * 3;
                float sum_d2 = 0.0f;
                for (int h = 0; h < nh; ++h) {
                    int a = s_hidx[h];
                    float dx=coords[a][0]-prev[3*h+0], dy=coords[a][1]-prev[3*h+1], dz=coords[a][2]-prev[3*h+2];
                    sum_d2 += dx*dx + dy*dy + dz*dz;
                }
                if (sum_d2 < min_rmsd_sq * (float)nh) { too_close = true; break; }
            }
            if (too_close) continue;
            size_t slot = out_base + n_kept;
            out_vina[slot] = s_e[idx];
            if (out_cand_idx) out_cand_idx[slot] = (int)(cand_base + idx);
            float cx=0.0f, cy=0.0f, cz=0.0f;
            for (int a = 0; a < na; ++a) { cx+=coords[a][0]; cy+=coords[a][1]; cz+=coords[a][2]; }
            out_centers[3*slot+0]=cx/(float)na; out_centers[3*slot+1]=cy/(float)na; out_centers[3*slot+2]=cz/(float)na;
            float* dst = out_heavy_xyz + slot * (size_t)MAX_A * 3;
            for (int h = 0; h < nh; ++h) {
                int a = s_hidx[h]; dst[3*h+0]=coords[a][0]; dst[3*h+1]=coords[a][1]; dst[3*h+2]=coords[a][2];
            }
            n_kept++;
        }
        out_group_counts[grp_id] = n_kept;
    }
}

extern "C" {

void launch_build_vina_grids_prod(
    const float* rec_xyz, const uint8_t* rec_xs, int n_rec,
    float* lut_buf, float* grids_fp32,
    int ni, int nj, int nk, float init_x, float init_y, float init_z, float spacing
) {
    build_vina_lut_prod_kernel<<<NUM_XS_TYPES * NUM_XS_TYPES, 256>>>(lut_buf);
    int n_pts = ni * nj * nk;
    build_vina_grids_prod_kernel<<<(n_pts + 255) / 256, 256>>>(
        rec_xyz, rec_xs, n_rec, lut_buf, grids_fp32, ni, nj, nk, init_x, init_y, init_z, spacing);
}

void launch_vox_pool24_cl3d_fp16_prod(
    int bucket_id, int B, int pool_mode,
    const float* rec_xyz, const int* rec_ch, const float* rec_rad,
    const int* cell_start, const int* cell_end,
    float cmin_x, float cmin_y, float cmin_z, float inv_cs, int ncx, int ncy, int ncz,
    const float* heavy_xyz, const int* pose_slots, const int* pose_ligs,
    const int* lig_nh, const int* lig_hch, const float* lig_hrad,
    const float* centers, void* out_cl3d_24
) {
    dim3 grid(1728, B);
    #define LAUNCH_VOX(PM, MA) vox_pool24_cl3d_fp16_prod_kernel<PM, MA><<<grid, 64>>>( \
        rec_xyz, rec_ch, rec_rad, cell_start, cell_end, \
        cmin_x, cmin_y, cmin_z, inv_cs, ncx, ncy, ncz, \
        heavy_xyz, pose_slots, pose_ligs, lig_nh, lig_hch, lig_hrad, \
        centers, (__half*)out_cl3d_24)
    if (bucket_id == 0) {
        if (pool_mode == 0) LAUNCH_VOX(0, 40); else LAUNCH_VOX(1, 40);
    } else if (bucket_id == 1) {
        if (pool_mode == 0) LAUNCH_VOX(0, 72); else LAUNCH_VOX(1, 72);
    } else {
        if (pool_mode == 0) LAUNCH_VOX(0, 128); else LAUNCH_VOX(1, 128);
    }
    #undef LAUNCH_VOX
}

void launch_fast_vina_mc_prod(
    int bucket_id,
    const float* grid_fp32, int ni, int nj, int nk,
    float init_x, float init_y, float init_z, float spacing, float slope,
    const LigandDesc* lig_descs, const float* all_local_xyz, const uint8_t* all_xs,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis, const IntraPair* all_pairs,
    int n_ligands, int chains_per_lig, int search_depth,
    int bfgs_explore_steps, int bfgs_polish_steps, int ls_trials,
    float v_grid_exp, float polish_raw_margin, int force_bpl, unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    float* out_energies, float* out_confs
) {
    VinaGridDesc gd{grid_fp32, ni, nj, nk, nj * nk, (size_t)ni * (size_t)nj * (size_t)nk,
        init_x, init_y, init_z,
        1.0f/spacing, 1.0f/spacing, 1.0f/spacing, spacing, spacing, spacing,
        (float)(ni-1), (float)(nj-1), (float)(nk-1), slope};
    int max_b = max(1, chains_per_lig / 128);
    int default_b = max(2, (648 + n_ligands - 1) / n_ligands);
    int want_b = (force_bpl > 0) ? force_bpl : default_b;
    int blocks_per_lig = min(want_b, max_b);
    dim3 grid(n_ligands, blocks_per_lig);
    #define LAUNCH_MC(MA, MT, MR, MP) fast_vina_mc_prod_kernel<MA, MT, MR, MP, 3><<<grid, 64>>>( \
        gd, lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, \
        all_rel_origin, all_rel_axis, all_pairs, n_ligands, chains_per_lig, search_depth, \
        bfgs_explore_steps, bfgs_polish_steps, ls_trials, v_grid_exp, polish_raw_margin, base_seed, \
        box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, out_energies, out_confs)
    if (bucket_id == 0) {
        LAUNCH_MC(40, 8, 9, 400);
    } else if (bucket_id == 1) {
        LAUNCH_MC(72, 18, 19, 1600);
    } else {
        LAUNCH_MC(128, 32, 33, 4096);
    }
    #undef LAUNCH_MC
}

void launch_cluster_and_expand_prod(
    int bucket_id,
    const LigandDesc* lig_descs, const float* all_local_xyz,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis, const int* all_heavy_idx,
    const float* cand_energies, const float* cand_confs,
    int n_ligands, int n_seed_groups, int cands_per_group, int max_modes, float min_rmsd, float energy_range,
    int* out_group_counts, float* out_vina, float* out_centers, float* out_heavy_xyz, int* out_cand_idx
) {
    int n_blks = n_ligands * n_seed_groups;
    float r2 = min_rmsd * min_rmsd;
    #define LAUNCH_CL(MA, MT, MR) cluster_and_expand_prod_kernel<MA, MT, MR, 768><<<n_blks, 64>>>( \
        lig_descs, all_local_xyz, all_rigid_parent, all_atom_begin, all_atom_end, \
        all_rel_origin, all_rel_axis, all_heavy_idx, cand_energies, cand_confs, \
        n_ligands, n_seed_groups, cands_per_group, max_modes, r2, energy_range, \
        out_group_counts, out_vina, out_centers, out_heavy_xyz, out_cand_idx)
    if (bucket_id == 0) {
        LAUNCH_CL(40, 8, 9);
    } else if (bucket_id == 1) {
        LAUNCH_CL(72, 18, 19);
    } else {
        LAUNCH_CL(128, 32, 33);
    }
    #undef LAUNCH_CL
}
}
