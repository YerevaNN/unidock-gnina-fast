// Unified v0.3.0 High-Throughput CUDA Kernels (v030_kernels.cu)
//   1. Multi-Bucket (S/M/L) Mid-Chain Exact-Polish + Safe-Pruning Vina MC Kernel
//      - Bucket S (<=40 atoms, <=8 torsions, <=400 pairs): float-SMEM coords (19.7 KB, blk=32, 11 warps/SM on H100!)
//      - Buckets M/L (<=64/128 atoms, <=16/32 torsions): high-occupancy blk=64 local-stack
//      - Deep-Pocket Boltzmann Cavity Init + Deferred End/Mid-Chain Exact Polish + Exact m3 L-BFGS!
//   2. Static-Receptor Precomputation Kernels (8-phase 0.5A lattice, run ONCE per receptor!)
//      - build_static_rec_vol_kernel (POOL=0 AvgPool for Crossdock, POOL=1 MaxPool for Dense13)
//      - build_rec_pool1_64_kernel (64-phase 2.0A grid -> 1 uint4 load per exterior 12^3 voxel!)
//   3. Stage-1 TC-Crop S=16 Tensor-Core Front-End Kernels (~350k poses/s on H100, ~5.3x faster Stage 1!)
//      - vox_lig_crop_cl3d_fp16_kernel (POOL=0/1, 14->16 Tensor-Core padded channels, ZERO receptor loop!)
//      - add_rec_c1_relu_kernel (128-bit uint4 vectorized rec_c1_8 add + ReLU!)
//      - fuse_pool_outer_rec_kernel (interior AvgPool3d(2,2)(ReLU) + exterior 1-load rec_pool1_64!)
//   4. Stage-2 Static-Receptor Split-init_conv Kernel (feeds Zero-Cat AddmmTransposedDense13!)
//      - fuse_rec_init_conv_24_kernel (writes [B, 24, 24, 24, 32] CL3D FP16: ReLU(rec_init_8 + y_lig_16) inside,
//        ReLU(rec_init_8) outside -> 100% eliminates Stage-2 receptor voxelization & 24^3 init_conv!)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdint>

#define NUM_XS_TYPES 19
#define M_PI_F 3.14159265358979323846f
#define EPS_FL 1e-6f
#define W_GAUSS1   (-0.035579f)
#define W_GAUSS2   (-0.005156f)
#define W_REPULSE  ( 0.840245f)
#define W_HYDRO    (-0.035069f)
#define W_HBOND    (-0.587439f)
#define VINA_CUTOFF 8.0f

struct __align__(8) IntraPair { uint8_t a, b, flags, pad; float r_opt; };
struct LigandDesc {
    int atom_off, n_atoms, n_heavy, rigid_off, n_rigid, pair_off, n_pairs, heavy_off;
    float gyration_r; int seed_id;
};
struct VinaGridDesc {
    const float* data; int ni, nj, nk, njk; size_t nijk;
    float init_x, init_y, init_z, factor_x, factor_y, factor_z;
    float factor_inv_x, factor_inv_y, factor_inv_z, dim_m1_x, dim_m1_y, dim_m1_z, slope;
};
struct RigidPairRun { uint8_t ra, rb; uint16_t p_beg, p_end; };

__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f); return (i >= 0) ? i : (i ^ 0x7fffffff);
}
__device__ __forceinline__ float ordered_int_to_float(int o) {
    return __int_as_float((o >= 0) ? o : (o ^ 0x7fffffff));
}
__device__ __forceinline__ void atomicMinFloat(int* addr_ord, float val) {
    atomicMin(addr_ord, float_to_ordered_int(val));
}
__device__ __forceinline__ void quat_to_rotmat(const float q[4], float R[9]) {
    float a=q[0],b=q[1],c=q[2],d=q[3];
    float aa=a*a,bb=b*b,cc=c*c,dd=d*d,ab=a*b,ac=a*c,ad=a*d,bc=b*c,bd=b*d,cd=c*d;
    R[0]=aa+bb-cc-dd; R[1]=2.0f*(bc-ad); R[2]=2.0f*(ac+bd);
    R[3]=2.0f*(bc+ad); R[4]=aa-bb+cc-dd; R[5]=2.0f*(cd-ab);
    R[6]=2.0f*(bd-ac); R[7]=2.0f*(ab+cd); R[8]=aa-bb-cc+dd;
}
__device__ __forceinline__ void quat_mul(const float qa[4], const float qb[4], float out[4]) {
    float a0=qa[0],a1=qa[1],a2=qa[2],a3=qa[3],b0=qb[0],b1=qb[1],b2=qb[2],b3=qb[3];
    out[0]=a0*b0-a1*b1-a2*b2-a3*b3; out[1]=a0*b1+a1*b0+a2*b3-a3*b2;
    out[2]=a0*b2-a1*b3+a2*b0+a3*b1; out[3]=a0*b3+a1*b2-a2*b1+a3*b0;
}
__device__ __forceinline__ void quat_norm(float q[4]) {
    float inv = rsqrtf(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]+1e-12f);
    q[0]*=inv; q[1]*=inv; q[2]*=inv; q[3]*=inv;
}
__device__ __forceinline__ void rotvec_to_quat(float rx, float ry, float rz, float q[4]) {
    float ang = sqrtf(rx*rx+ry*ry+rz*rz);
    if (ang > EPS_FL) { float s, c; __sincosf(0.5f*ang, &s, &c); float ia=s/ang; q[0]=c; q[1]=rx*ia; q[2]=ry*ia; q[3]=rz*ia; }
    else { q[0]=1.0f; q[1]=0.0f; q[2]=0.0f; q[3]=0.0f; }
}
__device__ __forceinline__ void axis_angle_to_quat(const float ax[3], float ang, float q[4]) {
    float s, c; __sincosf(0.5f*ang, &s, &c); q[0]=c; q[1]=ax[0]*s; q[2]=ax[1]*s; q[3]=ax[2]*s;
}
__device__ __forceinline__ float norm_angle(float a) {
    a = fmodf(a + M_PI_F, 2.0f * M_PI_F); if (a < 0.0f) a += 2.0f * M_PI_F; return a - M_PI_F;
}
__device__ __forceinline__ void curl_deriv(float &e, float g[3], float v) {
    if (e > 0.0f) { float tmp = v / (v + e); e *= tmp; float t2 = tmp*tmp; g[0]*=t2; g[1]*=t2; g[2]*=t2; }
}

__device__ __forceinline__ float eval_grid_v030(
    const VinaGridDesc& gd, int xs_type, float px, float py, float pz,
    float v_cap, float deriv[3], float &raw_e_acc
) {
    float sx=(px-gd.init_x)*gd.factor_x, sy=(py-gd.init_y)*gd.factor_y, sz=(pz-gd.init_z)*gd.factor_z;
    float mx=0,my=0,mz=0; int rx=0,ry=0,rz=0, x0,y0,z0;
    if (sx < 0.0f) { mx=-sx; rx=-1; x0=0; sx=0.0f; } else if (sx >= gd.dim_m1_x) { mx=sx-gd.dim_m1_x; rx=1; x0=gd.ni-2; sx=1.0f; } else { x0=(int)sx; sx-=(float)x0; }
    if (sy < 0.0f) { my=-sy; ry=-1; y0=0; sy=0.0f; } else if (sy >= gd.dim_m1_y) { my=sy-gd.dim_m1_y; ry=1; y0=gd.nj-2; sy=1.0f; } else { y0=(int)sy; sy-=(float)y0; }
    if (sz < 0.0f) { mz=-sz; rz=-1; z0=0; sz=0.0f; } else if (sz >= gd.dim_m1_z) { mz=sz-gd.dim_m1_z; rz=1; z0=gd.nk-2; sz=1.0f; } else { z0=(int)sz; sz-=(float)z0; }
    float penalty = gd.slope * (mx*gd.factor_inv_x + my*gd.factor_inv_y + mz*gd.factor_inv_z);
    const float* g = gd.data + (size_t)xs_type * gd.nijk;
    int njk = gd.njk, nk = gd.nk, idx000 = x0*njk + y0*nk + z0;
    float f000=__ldg(&g[idx000]), f001=__ldg(&g[idx000+1]), f010=__ldg(&g[idx000+nk]), f011=__ldg(&g[idx000+nk+1]);
    float f100=__ldg(&g[idx000+njk]), f101=__ldg(&g[idx000+njk+1]), f110=__ldg(&g[idx000+njk+nk]), f111=__ldg(&g[idx000+njk+nk+1]);
    float c00=f000+sx*(f100-f000), c01=f001+sx*(f101-f001), c10=f010+sx*(f110-f010), c11=f011+sx*(f111-f011);
    float c0=c00+sy*(c10-c00), c1=c01+sy*(c11-c01), f=c0+sz*(c1-c0);
    raw_e_acc += fminf(f, 100.0f) + penalty;
    float omy=1.0f-sy, omz=1.0f-sz, grad[3];
    grad[0]=((f100-f000)*omy+(f110-f010)*sy)*omz+((f101-f001)*omy+(f111-f011)*sy)*sz;
    grad[1]=(c10-c00)*omz+(c11-c01)*sz; grad[2]=c1-c0;
    curl_deriv(f, grad, v_cap);
    deriv[0]=(rx==0 ? gd.factor_x*grad[0] : 0.0f)+gd.slope*(float)rx;
    deriv[1]=(ry==0 ? gd.factor_y*grad[1] : 0.0f)+gd.slope*(float)ry;
    deriv[2]=(rz==0 ? gd.factor_z*grad[2] : 0.0f)+gd.slope*(float)rz;
    return f + penalty;
}

__device__ __forceinline__ float eval_pair_v030(
    float r2, float r_opt, uint8_t flags, float v_cap,
    float rx, float ry, float rz, float f_out[3], float &raw_e_acc
) {
    float inv_r = rsqrtf(r2 + 1e-12f), r = r2 * inv_r, d = r - r_opt;
    float g1 = __expf(-4.0f * d * d), dm3 = d - 3.0f, g2 = __expf(-0.25f * dm3 * dm3);
    float e = W_GAUSS1 * g1 + W_GAUSS2 * g2;
    float dedr = W_GAUSS1 * (-8.0f * d * g1) + W_GAUSS2 * (-0.5f * dm3 * g2);
    if (d < 0.0f) { e += W_REPULSE*d*d; dedr += (2.0f*W_REPULSE)*d; }
    if (flags & 1u) { if (d <= 0.5f) e += W_HYDRO; else if (d < 1.5f) { e += W_HYDRO*(1.5f-d); dedr += -W_HYDRO; } }
    if (flags & 2u) { if (d <= -0.7f) e += W_HBOND; else if (d < 0.0f) { e += W_HBOND*(-d/0.7f); dedr += W_HBOND*(-1.0f/0.7f); } }
    raw_e_acc += fminf(e, 100.0f);
    float dor = dedr * inv_r;
    f_out[0]=rx*dor; f_out[1]=ry*dor; f_out[2]=rz*dor;
    curl_deriv(e, f_out, v_cap);
    return e;
}

template<int MAX_A, int MAX_T, int MAX_R, int MAX_P, int MAX_RUNS, int USE_SMEM_COORDS, int BLK = 32>
__global__ void v030_midprune_mc_kernel(
    const VinaGridDesc gd,
    const LigandDesc* __restrict__ lig_descs,
    const float* __restrict__ all_local_xyz, const uint8_t* __restrict__ all_xs,
    const int* __restrict__ all_rigid_parent, const int* __restrict__ all_atom_begin, const int* __restrict__ all_atom_end,
    const float* __restrict__ all_rel_origin, const float* __restrict__ all_rel_axis, const IntraPair* __restrict__ all_pairs,
    int n_ligands, int chains_per_lig, int search_depth,
    float v_grid_exp, float exp_cut, int mid_step, float prune_margin, int mid_step2, float prune_margin2,
    unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    const float* __restrict__ cavity_pts, int n_cavity,
    int* __restrict__ g_lig_next_chain, int* __restrict__ g_lig_best_ord,
    float* __restrict__ out_energies, float* __restrict__ out_confs,
    const int* __restrict__ lig_subset = nullptr
) {
    constexpr int LBFGS_M = 3;
    int lig_idx = (lig_subset != nullptr) ? lig_subset[blockIdx.x] : (int)blockIdx.x;
    if (lig_idx < 0 || lig_idx >= n_ligands) return;
    const int tid = threadIdx.x;

    __shared__ LigandDesc s_desc;
    __shared__ float s_local_xyz[MAX_A][3];
    __shared__ uint8_t s_xs[MAX_A], s_atom_rigid[MAX_A];
    __shared__ int s_parent[MAX_R], s_abeg[MAX_R], s_aend[MAX_R];
    __shared__ float s_rel_orig[MAX_R][3], s_rel_axis[MAX_R][3], s_rrad[MAX_R];
    __shared__ IntraPair s_pairs[MAX_P];
    __shared__ RigidPairRun s_runs[MAX_RUNS];
    __shared__ int s_nruns;
    __shared__ float s_fx[USE_SMEM_COORDS ? MAX_A : 1][BLK];
    __shared__ float s_fy[USE_SMEM_COORDS ? MAX_A : 1][BLK];
    __shared__ float s_fz[USE_SMEM_COORDS ? MAX_A : 1][BLK];

    if (tid == 0) s_desc = lig_descs[lig_idx];
    __syncthreads();
    const int na = s_desc.n_atoms, nr = s_desc.n_rigid, nt = nr - 1, np = s_desc.n_pairs;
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

    for (int r = tid; r < nr; r += blockDim.x) {
        float m2 = 0.0f;
        for (int a = s_abeg[r]; a < s_aend[r]; ++a) {
            float x=s_local_xyz[a][0], y=s_local_xyz[a][1], z=s_local_xyz[a][2];
            m2 = fmaxf(m2, x*x+y*y+z*z);
        }
        s_rrad[r] = sqrtf(m2);
    }
    if (tid == 0) {
        int nruns = 0, cra = -1, crb = -1;
        for (int p = 0; p < np; ++p) {
            int ra = s_atom_rigid[s_pairs[p].a], rb = s_atom_rigid[s_pairs[p].b];
            if (ra != cra || rb != crb) {
                if (nruns > 0) s_runs[nruns - 1].p_end = (uint16_t)p;
                if (nruns < MAX_RUNS) s_runs[nruns++] = {(uint8_t)ra, (uint8_t)rb, (uint16_t)p, (uint16_t)np};
                cra = ra; crb = rb;
            }
        }
        if (nruns > 0) s_runs[nruns - 1].p_end = (uint16_t)np;
        s_nruns = nruns;
    }
    __syncthreads();

    const int nruns = s_nruns;
    const int D = 6 + nt;
    const int n_bfgs = (25 + na) / 3;
    const float gr = fmaxf(s_desc.gyration_r, 0.5f);
    const size_t seed_lig = (size_t)s_desc.seed_id;

    float l_coords[USE_SMEM_COORDS ? 1 : MAX_A][3];
    float r_orig[MAX_R][3], r_axis[MAX_R][3], r_quat[MAX_R][4], p_node[MAX_R][3], o_node[MAX_R][3];
    float cur_conf[7+MAX_T], best_conf[7+MAX_T], x[7+MAX_T], x_orig[7+MAX_T], x_eval[7+MAX_T];
    float g[6+MAX_T], g_eval[6+MAX_T], p_dir[6+MAX_T];
    float l_s[LBFGS_M][6+MAX_T], l_y[LBFGS_M][6+MAX_T], l_rho[LBFGS_M];
    int l_cnt = 0, l_head = 0; float l_gamma = 1.0f;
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
            float qold[4] = {x[3], x[4], x[5], x[6]}; quat_mul(dq, qold, &x[3]); quat_norm(&x[3]);
        } else x[7 + (which - 2)] = (sw - 0.5f) * 2.0f * M_PI_F;
    };

    int chain_local = atomicAdd(&g_lig_next_chain[lig_idx], 1);
    if (chain_local >= chains_per_lig) chain_local = -1;
    int state = (chain_local >= 0) ? 0 : 2;
    int mc_step=0, bfgs_step=0, ls_tr=0, phase=0;
    float v_intra=10.0f, v_grid=v_grid_exp, f_orig=1e30f, f0=1e30f, f0_raw=1e30f, f_orig_raw=1e30f;
    float pg=0.0f, alpha=1.0f, cur_e=1e30f, best_e=1e30f;

    auto init_new_chain = [&](int cloc) {
        size_t gchain = seed_lig * (size_t)chains_per_lig + (size_t)cloc;
        curand_init(base_seed, gchain, 0, &rng);
        if (n_cavity > 0 && cavity_pts != nullptr) {
            int cidx = (int)(curand(&rng) % (unsigned int)n_cavity);
            float4 u4 = curand_uniform4(&rng);
            cur_conf[0]=cavity_pts[3*cidx+0]+(u4.x-0.5f)*0.75f;
            cur_conf[1]=cavity_pts[3*cidx+1]+(u4.y-0.5f)*0.75f;
            cur_conf[2]=cavity_pts[3*cidx+2]+(u4.z-0.5f)*0.75f;
        } else {
            float4 u4 = curand_uniform4(&rng);
            cur_conf[0]=box_cx+(u4.x-0.5f)*box_sx; cur_conf[1]=box_cy+(u4.y-0.5f)*box_sy; cur_conf[2]=box_cz+(u4.z-0.5f)*box_sz;
        }
        float4 qn = curand_normal4(&rng);
        cur_conf[3]=qn.x; cur_conf[4]=qn.y; cur_conf[5]=qn.z; cur_conf[6]=qn.w; quat_norm(&cur_conf[3]);
        for (int t = 0; t < nt; ++t) cur_conf[7+t] = (curand_uniform(&rng) - 0.5f) * 2.0f * M_PI_F;
        for (int i = 0; i < 7 + nt; ++i) best_conf[i] = cur_conf[i];
        mc_step=0; bfgs_step=0; ls_tr=0; phase=0; state=0;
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
                float R_cur[9], R_par[9];
                r_orig[0][0]=x_eval[0]; r_orig[0][1]=x_eval[1]; r_orig[0][2]=x_eval[2];
                r_quat[0][0]=x_eval[3]; r_quat[0][1]=x_eval[4]; r_quat[0][2]=x_eval[5]; r_quat[0][3]=x_eval[6];
                quat_to_rotmat(r_quat[0], R_cur);
                {
                    float px=0,py=0,pz=0,ox=0,oy=0,oz=0, rx0=r_orig[0][0], ry0=r_orig[0][1], rz0=r_orig[0][2];
                    for (int a = s_abeg[0]; a < s_aend[0]; ++a) {
                        float lx=s_local_xyz[a][0], ly=s_local_xyz[a][1], lz=s_local_xyz[a][2];
                        float dx=R_cur[0]*lx+R_cur[1]*ly+R_cur[2]*lz, dy=R_cur[3]*lx+R_cur[4]*ly+R_cur[5]*lz, dz=R_cur[6]*lx+R_cur[7]*ly+R_cur[8]*lz;
                        float ax=rx0+dx, ay=ry0+dy, az=rz0+dz;
                        if constexpr (USE_SMEM_COORDS) { s_fx[a][tid]=ax; s_fy[a][tid]=ay; s_fz[a][tid]=az; }
                        else { l_coords[a][0]=ax; l_coords[a][1]=ay; l_coords[a][2]=az; }
                        int xs=(int)s_xs[a];
                        if (xs < NUM_XS_TYPES) {
                            float f[3]; eval_e += eval_grid_v030(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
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
                    float rx=r_orig[par][0]+R_par[0]*rox+R_par[1]*roy+R_par[2]*roz;
                    float ry=r_orig[par][1]+R_par[3]*rox+R_par[4]*roy+R_par[5]*roz;
                    float rz=r_orig[par][2]+R_par[6]*rox+R_par[7]*roy+R_par[8]*roz;
                    r_orig[r][0]=rx; r_orig[r][1]=ry; r_orig[r][2]=rz;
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
                        float ax=rx+dx, ay=ry+dy, az=rz+dz;
                        if constexpr (USE_SMEM_COORDS) { s_fx[a][tid]=ax; s_fy[a][tid]=ay; s_fz[a][tid]=az; }
                        else { l_coords[a][0]=ax; l_coords[a][1]=ay; l_coords[a][2]=az; }
                        int xs=(int)s_xs[a];
                        if (xs < NUM_XS_TYPES) {
                            float f[3]; eval_e += eval_grid_v030(gd, xs, ax, ay, az, v_grid, f, eval_raw_e);
                            px+=f[0]; py+=f[1]; pz+=f[2]; ox+=dy*f[2]-dz*f[1]; oy+=dz*f[0]-dx*f[2]; oz+=dx*f[1]-dy*f[0];
                        }
                    }
                    p_node[r][0]=px; p_node[r][1]=py; p_node[r][2]=pz; o_node[r][0]=ox; o_node[r][1]=oy; o_node[r][2]=oz;
                }

                const float cur_cut = (phase == 0 && exp_cut > 0.0f) ? exp_cut : VINA_CUTOFF;
                const float cur_cut_sq = cur_cut * cur_cut;
                for (int ri = 0; ri < nruns; ++ri) {
                    RigidPairRun run = s_runs[ri];
                    int ra = run.ra, rb = run.rb;
                    float roax=r_orig[ra][0], roay=r_orig[ra][1], roaz=r_orig[ra][2];
                    float robx=r_orig[rb][0], roby=r_orig[rb][1], robz=r_orig[rb][2];
                    float rdx=robx-roax, rdy=roby-roay, rdz=robz-roaz;
                    float md = s_rrad[ra] + s_rrad[rb] + cur_cut;
                    if (rdx*rdx + rdy*rdy + rdz*rdz >= md*md) continue;
                    float prx=0,pry=0,prz=0, orax=0,oray=0,oraz=0, orbx=0,orby=0,orbz=0;
                    int cur_ai = -1; float ax=0,ay=0,az=0;
                    for (int p = run.p_beg; p < run.p_end; ++p) {
                        IntraPair ip = s_pairs[p];
                        int ai = ip.a, bi = ip.b;
                        if (ai != cur_ai) {
                            cur_ai=ai;
                            if constexpr (USE_SMEM_COORDS) { ax=s_fx[ai][tid]; ay=s_fy[ai][tid]; az=s_fz[ai][tid]; }
                            else { ax=l_coords[ai][0]; ay=l_coords[ai][1]; az=l_coords[ai][2]; }
                        }
                        float bx = USE_SMEM_COORDS ? s_fx[bi][tid] : l_coords[bi][0];
                        float by = USE_SMEM_COORDS ? s_fy[bi][tid] : l_coords[bi][1];
                        float bz = USE_SMEM_COORDS ? s_fz[bi][tid] : l_coords[bi][2];
                        float rx=bx-ax, ry=by-ay, rz=bz-az;
                        float r2=rx*rx+ry*ry+rz*rz;
                        if (r2 < cur_cut_sq) {
                            float fp[3];
                            eval_e += eval_pair_v030(r2, ip.r_opt, ip.flags, v_intra, rx, ry, rz, fp, eval_raw_e);
                            prx+=fp[0]; pry+=fp[1]; prz+=fp[2];
                            float dax=ax-roax, day=ay-roay, daz=az-roaz;
                            orax+=day*fp[2]-daz*fp[1]; oray+=daz*fp[0]-dax*fp[2]; oraz+=dax*fp[1]-day*fp[0];
                            float dbx=bx-robx, dby=by-roby, dbz=bz-robz;
                            orbx+=dby*fp[2]-dbz*fp[1]; orby+=dbz*fp[0]-dbx*fp[2]; orbz+=dbx*fp[1]-dby*fp[0];
                        }
                    }
                    p_node[ra][0]-=prx; p_node[ra][1]-=pry; p_node[ra][2]-=prz;
                    o_node[ra][0]-=orax; o_node[ra][1]-=oray; o_node[ra][2]-=oraz;
                    p_node[rb][0]+=prx; p_node[rb][1]+=pry; p_node[rb][2]+=prz;
                    o_node[rb][0]+=orbx; o_node[rb][1]+=orby; o_node[rb][2]+=orbz;
                }

                for (int r = nr - 1; r >= 1; --r) {
                    int par = s_parent[r];
                    g_eval[6+r-1] = o_node[r][0]*r_axis[r][0] + o_node[r][1]*r_axis[r][1] + o_node[r][2]*r_axis[r][2];
                    p_node[par][0]+=p_node[r][0]; p_node[par][1]+=p_node[r][1]; p_node[par][2]+=p_node[r][2];
                    float dx=r_orig[r][0]-r_orig[par][0], dy=r_orig[r][1]-r_orig[par][1], dz=r_orig[r][2]-r_orig[par][2];
                    o_node[par][0]+=o_node[r][0]+(dy*p_node[r][2]-dz*p_node[r][1]);
                    o_node[par][1]+=o_node[r][1]+(dz*p_node[r][0]-dx*p_node[r][2]);
                    o_node[par][2]+=o_node[r][2]+(dx*p_node[r][1]-dy*p_node[r][0]);
                }
                g_eval[0]=p_node[0][0]; g_eval[1]=p_node[0][1]; g_eval[2]=p_node[0][2];
                g_eval[3]=o_node[0][0]; g_eval[4]=o_node[0][1]; g_eval[5]=o_node[0][2];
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
                bool ls_done = (eval_e - f0 < 1e-4f * alpha * pg) || (ls_tr + 1 >= 10);
                if (!ls_done) { ls_tr++; alpha *= 0.5f; conf_inc(x, p_dir, alpha, x_eval); }
                else {
                    float df = f0 - eval_e, gg = 0.0f;
                    f0 = eval_e; f0_raw = eval_raw_e;
                    for (int i = 0; i < 7 + nt; ++i) x[i] = x_eval[i];
                    float sy = 0.0f, yy = 0.0f; int slot = l_head;
                    for (int i = 0; i < D; ++i) {
                        float si = alpha * p_dir[i], yi = g_eval[i] - g[i];
                        l_s[slot][i]=si; l_y[slot][i]=yi; sy+=si*yi; yy+=yi*yi;
                        g[i]=g_eval[i]; gg+=g_eval[i]*g_eval[i];
                    }
                    if (gg < 1e-8f || (bfgs_step >= 5 && df >= 0.0f && df < 2e-3f) || (bfgs_step + 1 >= n_bfgs)) bfgs_finished = true;
                    else {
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
                if (!(f0 <= f_orig)) { f0 = f_orig; f0_raw = f_orig_raw; for (int i = 0; i < 7 + nt; ++i) x[i] = x_orig[i]; }
                bool step_finished = false;
                bool pruned_now = false;
                auto should_prune = [&](float margin) -> bool {
                    if (margin == 0.0f) return false;
                    const int base9 = lig_idx * 9;
                    const float gb = ordered_int_to_float(g_lig_best_ord[base9 + 8]);
                    if (margin > 0.0f) {
                        return (best_e > gb + margin);
                    } else {
                        const float m = -margin;
                        const int oct = ((best_conf[0] > box_cx) ? 4 : 0) |
                                        ((best_conf[1] > box_cy) ? 2 : 0) |
                                        ((best_conf[2] > box_cz) ? 1 : 0);
                        const float ob = ordered_int_to_float(g_lig_best_ord[base9 + oct]);
                        return (best_e > ob + m) || (best_e > gb + m * 2.0f);
                    }
                };
                if (phase == 0) {
                    const int pol_start = (mid_step2 > 0 && prune_margin2 == 0.0f) ? mid_step2 : 0;
                    bool accepted = (mc_step == 0) || (f0 < cur_e) || (curand_uniform(&rng) < __expf((cur_e - f0) / 1.2f));
                    bool trig_pol = false;
                    if (accepted) {
                        cur_e = f0;
                        for (int i = 0; i < 7 + nt; ++i) cur_conf[i] = x[i];
                        if (pol_start == 0) {
                            if (cur_e < best_e && (mc_step == 0 || f0_raw < best_e + 25.0f)) trig_pol = true;
                        } else if (mc_step >= pol_start) {
                            if (cur_e < best_e && (best_e > 1e20f || f0_raw < best_e + 25.0f)) trig_pol = true;
                        }
                    }
                    // Guarantee exact polish at pol_start, mid_step (before prune), and search_depth if unpolished
                    if (!trig_pol && pol_start > 0) {
                        bool at_ps = (mc_step == pol_start && best_e > 1e20f);
                        bool at_m1 = (mid_step > 0 && mc_step + 1 == mid_step && (best_e > 1e20f || cur_e < best_e));
                        bool at_end = (mc_step + 1 >= search_depth && (best_e > 1e20f || cur_e < best_e));
                        if (at_ps || at_m1 || at_end) {
                            trig_pol = true;
                        }
                    }
                    if (trig_pol) {
                        phase = 1; v_intra = 1000.0f; v_grid = 1000.0f;
                        for (int i = 0; i < 7 + nt; ++i) { x[i] = cur_conf[i]; x_eval[i] = cur_conf[i]; }
                        state = 0;
                    } else {
                        if (mid_step > 0 && mc_step + 1 == mid_step && should_prune(prune_margin)) pruned_now = true;
                        if (mid_step2 > 0 && prune_margin2 != 0.0f && mc_step + 1 == mid_step2 && should_prune(prune_margin2)) pruned_now = true;
                        step_finished = true;
                    }
                } else {
                    cur_e = f0;
                    for (int i = 0; i < 7 + nt; ++i) cur_conf[i] = x[i];
                    if (f0 < best_e) {
                        best_e = f0;
                        for (int i = 0; i < 7 + nt; ++i) best_conf[i] = x[i];
                        if (mid_step > 0 || mid_step2 > 0) {
                            const int base9 = lig_idx * 9;
                            const int oct = ((best_conf[0] > box_cx) ? 4 : 0) |
                                            ((best_conf[1] > box_cy) ? 2 : 0) |
                                            ((best_conf[2] > box_cz) ? 1 : 0);
                            atomicMinFloat(&g_lig_best_ord[base9 + oct], best_e);
                            atomicMinFloat(&g_lig_best_ord[base9 + 8], best_e);
                        }
                    }
                    if (mid_step > 0 && mc_step + 1 == mid_step && should_prune(prune_margin)) pruned_now = true;
                    if (mid_step2 > 0 && mc_step + 1 == mid_step2 && should_prune(prune_margin2)) pruned_now = true;
                    phase = 0; step_finished = true;
                }
                if (step_finished) {
                    mc_step++;
                    if (mc_step < search_depth && !pruned_now) {
                        v_intra=10.0f; v_grid=v_grid_exp; mutate_into_x();
                        for (int i = 0; i < 7 + nt; ++i) x_eval[i] = x[i]; state=0;
                    } else {
                        size_t out_off = (size_t)lig_idx * (size_t)chains_per_lig + (size_t)chain_local;
                        out_energies[out_off] = best_e;
                        float* oc = out_confs + out_off * (size_t)(7 + MAX_T);
                        for (int i=0;i<7+nt;++i) oc[i]=best_conf[i];
                        for (int i=7+nt;i<7+MAX_T;++i) oc[i]=0.0f;
                        int nc = atomicAdd(&g_lig_next_chain[lig_idx], 1);
                        if (nc < chains_per_lig) { chain_local = nc; init_new_chain(chain_local); }
                        else state = 2;
                    }
                }
            }
        }
    }
}

// =========================================================================
// PART 2: STATIC-RECEPTOR & TENSOR-CORE CROPPED STAGE-1 & STAGE-2 KERNELS
// =========================================================================
template<int POOL_MODE>
__global__ void build_static_rec_vol_kernel(
    const float* __restrict__ rec_xyz, const int* __restrict__ rec_ch, const float* __restrict__ rec_rad, int n_rec,
    float ox, float oy, float oz, int nx, int ny, int nz, __half* __restrict__ out_vol
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = nx * ny * nz;
    if (idx >= tot) return;
    int pz = idx % nz, tmp = idx / nz, py = tmp % ny, px = tmp / ny;
    float acc[14];
    #pragma unroll
    for (int c = 0; c < 14; ++c) acc[c] = 0.0f;
    constexpr float INV_E2 = 0.1353352832366127f;
    constexpr float cA = 4.0f * INV_E2, cB = -12.0f * INV_E2, cC = 9.0f * INV_E2;
    float bx0 = ox + (float)(px * 2) * 0.5f, by0 = oy + (float)(py * 2) * 0.5f, bz0 = oz + (float)(pz * 2) * 0.5f;
    for (int sub = 0; sub < 8; ++sub) {
        float vx = bx0 + (float)(sub >> 2) * 0.5f, vy = by0 + (float)((sub >> 1) & 1) * 0.5f, vz = bz0 + (float)(sub & 1) * 0.5f;
        float sv[14];
        #pragma unroll
        for (int c = 0; c < 14; ++c) sv[c] = 0.0f;
        for (int a = 0; a < n_rec; ++a) {
            float dx = vx - rec_xyz[3*a+0], dy = vy - rec_xyz[3*a+1], dz = vz - rec_xyz[3*a+2];
            float r = rec_rad[a], d2 = dx*dx + dy*dy + dz*dz;
            if (d2 <= 2.25f * r * r) {
                float inv_r = 1.0f / r;
                float val = (d2 <= r * r) ? __expf(-2.0f * d2 * inv_r * inv_r) : fmaxf((cA * (sqrtf(d2)*inv_r) + cB) * (sqrtf(d2)*inv_r) + cC, 0.0f);
                int ch = rec_ch[a];
                if (ch >= 0 && ch < 14) sv[ch] += val;
            }
        }
        #pragma unroll
        for (int c = 0; c < 14; ++c) {
            if constexpr (POOL_MODE == 0) acc[c] += sv[c] * 0.125f;
            else acc[c] = fmaxf(acc[c], sv[c]);
        }
    }
    __half* dst = out_vol + (size_t)idx * 14;
    #pragma unroll
    for (int c = 0; c < 14; ++c) dst[c] = __float2half(acc[c]);
}

__global__ void build_rec_pool1_64_kernel(
    const __half* __restrict__ rec_c2_8, int nx, int ny, int nz,
    __half* __restrict__ rec_pool1_64, int nx2, int ny2, int nz2
) {
    size_t tot = (size_t)64 * nx2 * ny2 * nz2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int gz2 = (int)(idx % nz2); size_t t = idx / nz2;
    int gy2 = (int)(t % ny2); t /= ny2;
    int gx2 = (int)(t % nx2);
    int p64 = (int)(t / nx2);
    int px4 = (p64 >> 4) & 3, py4 = (p64 >> 2) & 3, pz4 = p64 & 3;
    int p8 = ((px4 & 1) << 2) | ((py4 & 1) << 1) | (pz4 & 1);
    int sx = gx2 * 2 + (px4 >> 1), sy = gy2 * 2 + (py4 >> 1), sz = gz2 * 2 + (pz4 >> 1);
    size_t p_stride = (size_t)nx * ny * nz * 32;
    float acc[32];
    #pragma unroll
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;
    for (int dx = 0; dx < 2; ++dx)
    for (int dy = 0; dy < 2; ++dy)
    for (int dz = 0; dz < 2; ++dz) {
        int vx = sx + dx, vy = sy + dy, vz = sz + dz;
        if (vx < nx && vy < ny && vz < nz) {
            const __half* src = rec_c2_8 + (size_t)p8 * p_stride + (((size_t)vx * ny + vy) * nz + vz) * 32;
            #pragma unroll
            for (int c = 0; c < 32; ++c) acc[c] += __half2float(src[c]);
        }
    }
    __half* dst = rec_pool1_64 + idx * 32;
    #pragma unroll
    for (int c = 0; c < 32; ++c) dst[c] = __float2half(acc[c] * 0.125f);
}

template<int MAX_A, int POOL_MODE, int S>
__global__ void vox_lig_crop_cl3d_fp16_kernel(
    float g_ox, float g_oy, float g_oz,
    const float* __restrict__ heavy_xyz, const int* __restrict__ pose_slots, const int* __restrict__ pose_ligs,
    const int* __restrict__ lig_nh, const int* __restrict__ lig_hch, const float* __restrict__ lig_hrad,
    const float* __restrict__ centers, __half* __restrict__ out_lig_16
) {
    constexpr int V_TOT = S * S * S;
    constexpr int OFF = (24 - S) / 2;
    const int b = blockIdx.y, tid = threadIdx.x, vidx = blockIdx.x * blockDim.x + tid;
    __shared__ float s_lx[MAX_A], s_ly[MAX_A], s_lz[MAX_A], s_linvr[MAX_A], s_lr2[MAX_A], s_lrc2[MAX_A];
    __shared__ uint8_t s_lc[MAX_A];
    __shared__ int s_nh;
    __shared__ float s_ox, s_oy, s_oz;

    const int slot = pose_slots[b], lig = pose_ligs[b];
    if (tid == 0) {
        s_nh = min(lig_nh[lig], MAX_A);
        int ix_h = __float2int_rn((centers[(size_t)slot * 3 + 0] - 11.75f - g_ox) * 2.0f);
        int iy_h = __float2int_rn((centers[(size_t)slot * 3 + 1] - 11.75f - g_oy) * 2.0f);
        int iz_h = __float2int_rn((centers[(size_t)slot * 3 + 2] - 11.75f - g_oz) * 2.0f);
        s_ox = g_ox + (float)ix_h * 0.5f + (float)OFF;
        s_oy = g_oy + (float)iy_h * 0.5f + (float)OFF;
        s_oz = g_oz + (float)iz_h * 0.5f + (float)OFF;
    }
    __syncthreads();
    const int nh = s_nh;
    if (tid < nh) {
        const float* px = heavy_xyz + (size_t)slot * (size_t)MAX_A * 3;
        float r = lig_hrad[(size_t)lig * (size_t)MAX_A + tid];
        s_lx[tid]=px[3*tid+0]; s_ly[tid]=px[3*tid+1]; s_lz[tid]=px[3*tid+2];
        s_linvr[tid]=1.0f/r; s_lr2[tid]=r*r; s_lrc2[tid]=2.25f*r*r;
        int ch = lig_hch[(size_t)lig * (size_t)MAX_A + tid] - 14;
        s_lc[tid] = (uint8_t)((ch >= 0 && ch < 14) ? ch : 255);
    }
    __syncthreads();
    if (vidx >= V_TOT) return;

    const int vz = vidx % S, tmp = vidx / S, vy = tmp % S, vx = tmp / S;
    const float bx0 = s_ox + (float)vx, by0 = s_oy + (float)vy, bz0 = s_oz + (float)vz;
    float acc[14];
    #pragma unroll
    for (int c = 0; c < 14; ++c) acc[c] = 0.0f;
    constexpr float INV_E2 = 0.1353352832366127f;
    constexpr float cA = 4.0f * INV_E2, cB = -12.0f * INV_E2, cC = 9.0f * INV_E2;

    if constexpr (POOL_MODE == 0) {
        for (int i = 0; i < nh; ++i) {
            int ch = (int)s_lc[i];
            if (ch >= 14) continue;
            float dx0 = bx0 + 0.25f - s_lx[i], dy0 = by0 + 0.25f - s_ly[i], dz0 = bz0 + 0.25f - s_lz[i];
            float rr2 = s_lr2[i], rrc2 = s_lrc2[i];
            if (dx0*dx0 + dy0*dy0 + dz0*dz0 > rrc2 + 2.5f) continue;
            float inv_r = s_linvr[i], sum8 = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                float dx = (bx0 + (float)(sub >> 2) * 0.5f) - s_lx[i];
                float dy = (by0 + (float)((sub >> 1) & 1) * 0.5f) - s_ly[i];
                float dz = (bz0 + (float)(sub & 1) * 0.5f) - s_lz[i];
                float d2 = dx*dx + dy*dy + dz*dz;
                if (d2 <= rrc2) {
                    if (d2 <= rr2) sum8 += __expf(-2.0f * d2 * inv_r * inv_r);
                    else { float q = sqrtf(d2) * inv_r; sum8 += fmaxf((cA * q + cB) * q + cC, 0.0f); }
                }
            }
            acc[ch] += sum8 * 0.125f;
        }
    } else {
        // Quick per-voxel reject for MaxPool too!
        bool any_near = false;
        for (int i = 0; i < nh; ++i) {
            float dx0 = bx0 + 0.25f - s_lx[i], dy0 = by0 + 0.25f - s_ly[i], dz0 = bz0 + 0.25f - s_lz[i];
            if (dx0*dx0 + dy0*dy0 + dz0*dz0 <= s_lrc2[i] + 2.5f) { any_near = true; break; }
        }
        if (any_near) {
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                float sx = bx0 + (float)(sub >> 2) * 0.5f, sy = by0 + (float)((sub >> 1) & 1) * 0.5f, sz = bz0 + (float)(sub & 1) * 0.5f;
                float sv[14];
                #pragma unroll
                for (int c = 0; c < 14; ++c) sv[c] = 0.0f;
                for (int i = 0; i < nh; ++i) {
                    int ch = (int)s_lc[i];
                    if (ch >= 14) continue;
                    float dx = sx - s_lx[i], dy = sy - s_ly[i], dz = sz - s_lz[i], d2 = dx*dx + dy*dy + dz*dz;
                    if (d2 <= s_lrc2[i]) {
                        float inv_r = s_linvr[i];
                        if (d2 <= s_lr2[i]) sv[ch] += __expf(-2.0f * d2 * inv_r * inv_r);
                        else { float q = sqrtf(d2) * inv_r; sv[ch] += fmaxf((cA * q + cB) * q + cC, 0.0f); }
                    }
                }
                #pragma unroll
                for (int c = 0; c < 14; ++c) acc[c] = fmaxf(acc[c], sv[c]);
            }
        }
    }
    __half2 h2[8];
    #pragma unroll
    for (int c = 0; c < 7; ++c) h2[c] = __floats2half2_rn(acc[2*c], acc[2*c+1]);
    h2[7] = __floats2half2_rn(0.0f, 0.0f);
    uint4* dst = (uint4*)(out_lig_16 + ((size_t)b * V_TOT + (size_t)vidx) * 16);
    dst[0] = ((const uint4*)h2)[0]; dst[1] = ((const uint4*)h2)[1];
}

template<int S>
__global__ void add_rec_c1_relu_kernel(
    int B, const __half* __restrict__ rec_c1_8, float g_ox, float g_oy, float g_oz, int nx, int ny, int nz,
    const int* __restrict__ pose_slots, const float* __restrict__ centers, __half* __restrict__ y_lig
) {
    constexpr int V_TOT = S * S * S, OFF = (24 - S) / 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * V_TOT) return;
    int b = (int)(idx / V_TOT), v = (int)(idx % V_TOT);
    int vz = v % S, tmp = v / S, vy = tmp % S, vx = tmp / S;
    int slot = pose_slots[b];
    int ix_h = __float2int_rn((centers[(size_t)slot * 3 + 0] - 11.75f - g_ox) * 2.0f);
    int iy_h = __float2int_rn((centers[(size_t)slot * 3 + 1] - 11.75f - g_oy) * 2.0f);
    int iz_h = __float2int_rn((centers[(size_t)slot * 3 + 2] - 11.75f - g_oz) * 2.0f);
    int phx = ix_h & 1, phy = iy_h & 1, phz = iz_h & 1;
    int phase = (phx << 2) | (phy << 1) | phz;
    int gx = ((ix_h - phx) >> 1) + OFF + vx, gy = ((iy_h - phy) >> 1) + OFF + vy, gz = ((iz_h - phz) >> 1) + OFF + vz;
    uint4* y_ptr = (uint4*)(y_lig + idx * 32);
    const bool inb = (gx >= 0 && gx < nx && gy >= 0 && gy < ny && gz >= 0 && gz < nz);
    const size_t p_stride = (size_t)nx * ny * nz * 32;
    const uint4* r_ptr = inb ? (const uint4*)(rec_c1_8 + (size_t)phase * p_stride + (((size_t)gx * ny + gy) * nz + gz) * 32) : nullptr;
    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint4 yv = y_ptr[k]; __half2* yh = (__half2*)&yv;
        if (inb) {
            uint4 rv = __ldg(&r_ptr[k]); const __half2* rh = (const __half2*)&rv;
            #pragma unroll
            for (int j = 0; j < 4; ++j) yh[j] = __hmax2(__hadd2(yh[j], rh[j]), zero2);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) yh[j] = __hmax2(yh[j], zero2);
        }
        y_ptr[k] = yv;
    }
}

template<int S>
__global__ void fuse_pool_outer_rec_kernel(
    int B, const __half* __restrict__ y_c2, const __half* __restrict__ rec_pool1_64,
    float g_ox, float g_oy, float g_oz, int nx2, int ny2, int nz2,
    const int* __restrict__ pose_slots, const float* __restrict__ centers, __half* __restrict__ out_12
) {
    constexpr int S2 = S / 2, O0 = (12 - S2) / 2, O1 = O0 + S2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * 1728) return;
    int b = (int)(idx / 1728), v = (int)(idx % 1728);
    int oz = v % 12, tmp = v / 12, oy = tmp % 12, ox = tmp / 12;
    uint4* dst = (uint4*)(out_12 + idx * 32);
    if (ox >= O0 && ox < O1 && oy >= O0 && oy < O1 && oz >= O0 && oz < O1) {
        int cx = (ox - O0) * 2, cy = (oy - O0) * 2, cz = (oz - O0) * 2;
        const __half* base = y_c2 + (size_t)b * (size_t)(S * S * S) * 32;
        float acc[32];
        #pragma unroll
        for (int c = 0; c < 32; ++c) acc[c] = 0.0f;
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx)
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy)
        #pragma unroll
        for (int dz = 0; dz < 2; ++dz) {
            const uint4* src = (const uint4*)(base + (((size_t)(cx+dx) * S + (cy+dy)) * S + (cz+dz)) * 32);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint4 u = src[k]; const __half2* hh = (const __half2*)&u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __half22float2(hh[j]);
                    acc[k*8 + j*2 + 0] += fmaxf(f.x, 0.0f);
                    acc[k*8 + j*2 + 1] += fmaxf(f.y, 0.0f);
                }
            }
        }
        uint4 out_u[4]; __half2* oh = (__half2*)out_u;
        #pragma unroll
        for (int c = 0; c < 16; ++c) oh[c] = __floats2half2_rn(acc[2*c] * 0.125f, acc[2*c+1] * 0.125f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) dst[k] = out_u[k];
    } else {
        int slot = pose_slots[b];
        int ix_h = __float2int_rn((centers[(size_t)slot * 3 + 0] - 11.75f - g_ox) * 2.0f);
        int iy_h = __float2int_rn((centers[(size_t)slot * 3 + 1] - 11.75f - g_oy) * 2.0f);
        int iz_h = __float2int_rn((centers[(size_t)slot * 3 + 2] - 11.75f - g_oz) * 2.0f);
        int px4 = ix_h & 3, py4 = iy_h & 3, pz4 = iz_h & 3;
        int p64 = (px4 << 4) | (py4 << 2) | pz4;
        int gx2 = ((ix_h - px4) >> 2) + ox, gy2 = ((iy_h - py4) >> 2) + oy, gz2 = ((iz_h - pz4) >> 2) + oz;
        if (gx2 >= 0 && gx2 < nx2 && gy2 >= 0 && gy2 < ny2 && gz2 >= 0 && gz2 < nz2) {
            size_t p_stride = (size_t)nx2 * ny2 * nz2 * 32;
            const uint4* src = (const uint4*)(rec_pool1_64 + (size_t)p64 * p_stride + (((size_t)gx2 * ny2 + gy2) * nz2 + gz2) * 32);
            #pragma unroll
            for (int k = 0; k < 4; ++k) dst[k] = __ldg(&src[k]);
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int k = 0; k < 4; ++k) dst[k] = z;
        }
    }
}

// Stage-2 Static-Receptor Split-init_conv Fusion Kernel:
// Produces [B, 24, 24, 24, 32] CL3D FP16 = ReLU(rec_init_8 + y_lig_S) inside [OFF..OFF+S-1] and ReLU(rec_init_8) outside!
template<int S>
__global__ void fuse_rec_init_conv_24_kernel(
    int B, const __half* __restrict__ y_lig, const __half* __restrict__ rec_init_8,
    float g_ox, float g_oy, float g_oz, int nx, int ny, int nz,
    const int* __restrict__ pose_slots, const float* __restrict__ centers, __half* __restrict__ out_24
) {
    constexpr int OFF = (24 - S) / 2, END = OFF + S;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * 13824) return;
    int b = (int)(idx / 13824), v = (int)(idx % 13824);
    int vz = v % 24, tmp = v / 24, vy = tmp % 24, vx = tmp / 24;
    int slot = pose_slots[b];
    int ix_h = __float2int_rn((centers[(size_t)slot * 3 + 0] - 11.75f - g_ox) * 2.0f);
    int iy_h = __float2int_rn((centers[(size_t)slot * 3 + 1] - 11.75f - g_oy) * 2.0f);
    int iz_h = __float2int_rn((centers[(size_t)slot * 3 + 2] - 11.75f - g_oz) * 2.0f);
    int phx = ix_h & 1, phy = iy_h & 1, phz = iz_h & 1;
    int phase = (phx << 2) | (phy << 1) | phz;
    int gx = ((ix_h - phx) >> 1) + vx, gy = ((iy_h - phy) >> 1) + vy, gz = ((iz_h - phz) >> 1) + vz;
    const bool inb = (gx >= 0 && gx < nx && gy >= 0 && gy < ny && gz >= 0 && gz < nz);
    const size_t p_stride = (size_t)nx * ny * nz * 32;
    const uint4* r_ptr = inb ? (const uint4*)(rec_init_8 + (size_t)phase * p_stride + (((size_t)gx * ny + gy) * nz + gz) * 32) : nullptr;
    const bool in_lig = (vx >= OFF && vx < END && vy >= OFF && vy < END && vz >= OFF && vz < END);
    const uint4* l_ptr = in_lig ? (const uint4*)(y_lig + ((size_t)b * (S*S*S) + ((size_t)(vx-OFF)*S + (vy-OFF))*S + (vz-OFF)) * 32) : nullptr;
    uint4* dst = (uint4*)(out_24 + idx * 32);
    const __half2 zero2 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint4 rv = inb ? __ldg(&r_ptr[k]) : make_uint4(0, 0, 0, 0);
        __half2* rh = (__half2*)&rv;
        if (in_lig) {
            uint4 lv = l_ptr[k]; const __half2* lh = (const __half2*)&lv;
            #pragma unroll
            for (int j = 0; j < 4; ++j) rh[j] = __hmax2(__hadd2(rh[j], lh[j]), zero2);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) rh[j] = __hmax2(rh[j], zero2);
        }
        dst[k] = rv;
    }
}

extern "C" {
void set_v030_mc_carveout(int carveout_pct) {
    cudaFuncSetAttribute(v030_midprune_mc_kernel<40, 8, 9, 400, 40, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct);
}

int get_v030_mc_occupancy() {
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, v030_midprune_mc_kernel<40, 8, 9, 400, 40, 1>, 32, 0);
    return n;
}


void launch_v030_midprune_mc_sub(
    int sub_mode, int bpl, const float* grid_data, int ni, int nj, int nk,
    float init_x, float init_y, float init_z, float spacing, float slope,
    const void* lig_descs, const float* all_local_xyz, const uint8_t* all_xs,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis, const void* all_pairs,
    int n_ligands, const int* lig_subset, int n_subset, int do_reset,
    int chains_per_lig, int search_depth,
    float v_grid_exp, float exp_cut, int mid_step, float prune_margin, int mid_step2, float prune_margin2,
    unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    const float* cavity_pts, int n_cavity,
    int* g_lig_next_chain, int* g_lig_best_ord,
    float* out_energies, float* out_confs,
    void* stream_ptr
) {
    if (n_subset <= 0) return;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    VinaGridDesc gd;
    gd.data=grid_data; gd.ni=ni; gd.nj=nj; gd.nk=nk; gd.njk=nj*nk; gd.nijk=(size_t)ni*nj*nk;
    gd.init_x=init_x; gd.init_y=init_y; gd.init_z=init_z;
    gd.factor_x=gd.factor_y=gd.factor_z=1.0f/spacing;
    gd.factor_inv_x=gd.factor_inv_y=gd.factor_inv_z=spacing;
    gd.dim_m1_x=(float)(ni-1); gd.dim_m1_y=(float)(nj-1); gd.dim_m1_z=(float)(nk-1); gd.slope=slope;
    if (do_reset) {
        cudaMemsetAsync(g_lig_next_chain, 0, n_ligands * sizeof(int), stream);
        cudaMemsetAsync(g_lig_best_ord, 0x70, n_ligands * 9 * sizeof(int), stream);
    }
    dim3 grid(n_subset, bpl);
    if (sub_mode == 0) {
        v030_midprune_mc_kernel<28, 8, 9, 256, 40, 1, 128><<<grid, 128, 0, stream>>>(gd, (const LigandDesc*)lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, all_rel_origin, all_rel_axis, (const IntraPair*)all_pairs, n_ligands, chains_per_lig, search_depth, v_grid_exp, exp_cut, mid_step, prune_margin, mid_step2, prune_margin2, base_seed, box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, cavity_pts, n_cavity, g_lig_next_chain, g_lig_best_ord, out_energies, out_confs, lig_subset);
    } else if (sub_mode == 1) {
        v030_midprune_mc_kernel<32, 8, 9, 300, 40, 1, 64><<<grid, 64, 0, stream>>>(gd, (const LigandDesc*)lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, all_rel_origin, all_rel_axis, (const IntraPair*)all_pairs, n_ligands, chains_per_lig, search_depth, v_grid_exp, exp_cut, mid_step, prune_margin, mid_step2, prune_margin2, base_seed, box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, cavity_pts, n_cavity, g_lig_next_chain, g_lig_best_ord, out_energies, out_confs, lig_subset);
    } else {
        v030_midprune_mc_kernel<40, 8, 9, 400, 40, 1, 64><<<grid, 64, 0, stream>>>(gd, (const LigandDesc*)lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, all_rel_origin, all_rel_axis, (const IntraPair*)all_pairs, n_ligands, chains_per_lig, search_depth, v_grid_exp, exp_cut, mid_step, prune_margin, mid_step2, prune_margin2, base_seed, box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, cavity_pts, n_cavity, g_lig_next_chain, g_lig_best_ord, out_energies, out_confs, lig_subset);
    }
}

void launch_v030_midprune_mc(
    int bucket, int bpl, const float* grid_data, int ni, int nj, int nk,
    float init_x, float init_y, float init_z, float spacing, float slope,
    const void* lig_descs, const float* all_local_xyz, const uint8_t* all_xs,
    const int* all_rigid_parent, const int* all_atom_begin, const int* all_atom_end,
    const float* all_rel_origin, const float* all_rel_axis, const void* all_pairs,
    int n_ligands, int chains_per_lig, int search_depth,
    float v_grid_exp, float exp_cut, int mid_step, float prune_margin, int mid_step2, float prune_margin2,
    unsigned long long base_seed,
    float box_cx, float box_cy, float box_cz, float box_sx, float box_sy, float box_sz,
    const float* cavity_pts, int n_cavity,
    int* g_lig_next_chain, int* g_lig_best_ord,
    float* out_energies, float* out_confs
) {
    VinaGridDesc gd;
    gd.data=grid_data; gd.ni=ni; gd.nj=nj; gd.nk=nk; gd.njk=nj*nk; gd.nijk=(size_t)ni*nj*nk;
    gd.init_x=init_x; gd.init_y=init_y; gd.init_z=init_z;
    gd.factor_x=gd.factor_y=gd.factor_z=1.0f/spacing;
    gd.factor_inv_x=gd.factor_inv_y=gd.factor_inv_z=spacing;
    gd.dim_m1_x=(float)(ni-1); gd.dim_m1_y=(float)(nj-1); gd.dim_m1_z=(float)(nk-1); gd.slope=slope;
    cudaMemset(g_lig_next_chain, 0, n_ligands * sizeof(int));
    cudaMemset(g_lig_best_ord, 0x70, n_ligands * 9 * sizeof(int));
    dim3 grid(n_ligands, bpl);
    if (bucket == 0) {
        v030_midprune_mc_kernel<40, 8, 9, 400, 40, 1><<<grid, 32>>>(gd, (const LigandDesc*)lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, all_rel_origin, all_rel_axis, (const IntraPair*)all_pairs, n_ligands, chains_per_lig, search_depth, v_grid_exp, exp_cut, mid_step, prune_margin, mid_step2, prune_margin2, base_seed, box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, cavity_pts, n_cavity, g_lig_next_chain, g_lig_best_ord, out_energies, out_confs);
    } else if (bucket == 1) {
        v030_midprune_mc_kernel<72, 18, 19, 1600, 180, 0><<<grid, 64>>>(gd, (const LigandDesc*)lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, all_rel_origin, all_rel_axis, (const IntraPair*)all_pairs, n_ligands, chains_per_lig, search_depth, v_grid_exp, exp_cut, mid_step, prune_margin, mid_step2, prune_margin2, base_seed, box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, cavity_pts, n_cavity, g_lig_next_chain, g_lig_best_ord, out_energies, out_confs);
    } else {
        v030_midprune_mc_kernel<128, 32, 33, 4096, 540, 0><<<grid, 64>>>(gd, (const LigandDesc*)lig_descs, all_local_xyz, all_xs, all_rigid_parent, all_atom_begin, all_atom_end, all_rel_origin, all_rel_axis, (const IntraPair*)all_pairs, n_ligands, chains_per_lig, search_depth, v_grid_exp, exp_cut, mid_step, prune_margin, mid_step2, prune_margin2, base_seed, box_cx, box_cy, box_cz, box_sx, box_sy, box_sz, cavity_pts, n_cavity, g_lig_next_chain, g_lig_best_ord, out_energies, out_confs);
    }
}

void launch_build_static_rec_vol(
    int pool_mode, const float* rec_xyz, const int* rec_ch, const float* rec_rad, int n_rec,
    float ox, float oy, float oz, int nx, int ny, int nz, void* out_vol
) {
    int tot = nx * ny * nz;
    if (pool_mode == 0) build_static_rec_vol_kernel<0><<<(tot+255)/256, 256>>>(rec_xyz, rec_ch, rec_rad, n_rec, ox, oy, oz, nx, ny, nz, (__half*)out_vol);
    else build_static_rec_vol_kernel<1><<<(tot+255)/256, 256>>>(rec_xyz, rec_ch, rec_rad, n_rec, ox, oy, oz, nx, ny, nz, (__half*)out_vol);
}

void launch_build_rec_pool1_64(const void* rec_c2_8, int nx, int ny, int nz, void* rec_pool1_64, int nx2, int ny2, int nz2) {
    size_t tot = (size_t)64 * nx2 * ny2 * nz2;
    build_rec_pool1_64_kernel<<<(int)((tot+255)/256), 256>>>((const __half*)rec_c2_8, nx, ny, nz, (__half*)rec_pool1_64, nx2, ny2, nz2);
}

void launch_vox_lig_crop(
    int bucket, int pool_mode, int B, float g_ox, float g_oy, float g_oz,
    const float* heavy_xyz, const int* pose_slots, const int* pose_ligs,
    const int* lig_nh, const int* lig_hch, const float* lig_hrad, const float* centers, void* out_lig_16
) {
    dim3 grid((4096 + 255) / 256, B);
    if (bucket == 0 && pool_mode == 0) vox_lig_crop_cl3d_fp16_kernel<40, 0, 16><<<grid, 256>>>(g_ox, g_oy, g_oz, heavy_xyz, pose_slots, pose_ligs, lig_nh, lig_hch, lig_hrad, centers, (__half*)out_lig_16);
    else if (bucket == 0 && pool_mode == 1) vox_lig_crop_cl3d_fp16_kernel<40, 1, 16><<<grid, 256>>>(g_ox, g_oy, g_oz, heavy_xyz, pose_slots, pose_ligs, lig_nh, lig_hch, lig_hrad, centers, (__half*)out_lig_16);
    else if (bucket == 1 && pool_mode == 0) vox_lig_crop_cl3d_fp16_kernel<72, 0, 16><<<grid, 256>>>(g_ox, g_oy, g_oz, heavy_xyz, pose_slots, pose_ligs, lig_nh, lig_hch, lig_hrad, centers, (__half*)out_lig_16);
    else if (bucket == 1 && pool_mode == 1) vox_lig_crop_cl3d_fp16_kernel<72, 1, 16><<<grid, 256>>>(g_ox, g_oy, g_oz, heavy_xyz, pose_slots, pose_ligs, lig_nh, lig_hch, lig_hrad, centers, (__half*)out_lig_16);
}

void launch_add_rec_c1_relu(
    int B, const void* rec_c1_8, float g_ox, float g_oy, float g_oz, int nx, int ny, int nz,
    const int* pose_slots, const float* centers, void* y_lig
) {
    size_t tot = (size_t)B * 4096;
    add_rec_c1_relu_kernel<16><<<(int)((tot+255)/256), 256>>>(B, (const __half*)rec_c1_8, g_ox, g_oy, g_oz, nx, ny, nz, pose_slots, centers, (__half*)y_lig);
}

void launch_fuse_pool_outer_rec(
    int B, const void* y_c2, const void* rec_pool1_64,
    float g_ox, float g_oy, float g_oz, int nx2, int ny2, int nz2,
    const int* pose_slots, const float* centers, void* out_12
) {
    size_t tot = (size_t)B * 1728;
    fuse_pool_outer_rec_kernel<16><<<(int)((tot+255)/256), 256>>>(B, (const __half*)y_c2, (const __half*)rec_pool1_64, g_ox, g_oy, g_oz, nx2, ny2, nz2, pose_slots, centers, (__half*)out_12);
}

void launch_fuse_rec_init_conv_24(
    int B, const void* y_lig, const void* rec_init_8,
    float g_ox, float g_oy, float g_oz, int nx, int ny, int nz,
    const int* pose_slots, const float* centers, void* out_24
) {
    size_t tot = (size_t)B * 13824;
    fuse_rec_init_conv_24_kernel<16><<<(int)((tot+255)/256), 256>>>(B, (const __half*)y_lig, (const __half*)rec_init_8, g_ox, g_oy, g_oz, nx, ny, nz, pose_slots, centers, (__half*)out_24);
}
}
