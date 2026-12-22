#ifndef TMBLAS_VOXELS_PDE_GPU_H
#define TMBLAS_VOXELS_PDE_GPU_H

/* ============================================================================
 * tmblas_voxels / src/tmv_pde_gpu.h
 * Thin `tmblas_voxels` WebGPU PDE Bank layered directly on `carp-pde/pde_wgpu_async.h`:
 *   1. `TmvAcousticPde` -> `CpdeAsyncSession` (`64^3`, `:f16`, `SSP-RK2`)
 *   2. `TmvSolidPde`    -> `6 x CpdeAsyncSession` (`32^3`, `:f16`, `SSP-RK3` + `CpdeGatherPipeline`)
 *   3. `TmvAtmosPde`    -> `8 x CpdeAsyncSession` (`32^3`, `:f32`) + game-specific `@binding(8)`
 *                          `cs_atmos_arc_decay`, `cs_atmos_post` (6-DOF body wrench), & `cs_atmos_pack`!
 * ============================================================================ */

#include "wgpu_render_helpers.h"
#include "../../carp-pde/pde_wgpu_async.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TMV_PDE_MAX_ATMOS_SLOTS 8
#define TMV_PDE_MAX_SOLID_SLOTS 6

#ifndef CPDE_FOLD_TAG_MASK
#define CPDE_FOLD_TAG_MASK  0x3FFF0000u
#endif
#ifndef CPDE_SOLID_FOLD_TAG
#define CPDE_SOLID_FOLD_TAG 0x3FFF0000u
#endif
#ifndef CPDE_STATE_FOLD_TAG
#define CPDE_STATE_FOLD_TAG 0x3FFE0000u
#endif

#define TMV_ACOU_BDIM           16u
#define TMV_ACOU_PCAP           1024u

#define TMV_ATMOS_BDIM          8u
#define TMV_ATMOS_NDIR          512u
#define TMV_ATMOS_PCAP          512u
#define TMV_ATMOS_NCH           12u
#define TMV_ATMOS_STRIDE_F32    (TMV_ATMOS_NCH * 64u)
#define TMV_ATMOS_FIELD_F32     (TMV_ATMOS_PCAP * TMV_ATMOS_STRIDE_F32)
#define TMV_ATMOS_POST_U32      (384u + TMV_ATMOS_NDIR * 4u)

#define TMV_SOLID_BDIM          8u
#define TMV_SOLID_PCAP          1024u

#define TMV_PDE_MAX_NESTED_PAIRS 4
#define TMV_SEAM_MAX_RVOL        16384u

typedef struct TmvAtmosGpuSess {
    CpdeAsyncSession core;
    WGPUBuffer       b_dyn_own;      /* 8192 u32 = 32768 u8 dyn_owner */
    WGPUBuffer       b_arc;          /* 32768 f32 arc_glow */
    WGPUBuffer       b_rpids;        /* 512 u32 RingPool brick IDs for unified phase=2 BlasVoxel packing */
    WGPUBuffer       b_post_uni;     /* 32 B uniform for cs_atmos_post */
    WGPUBuffer       b_post_out;     /* 384 atomic<i32> + 512*4 u32 brick stats */
    WGPUBuffer       b_compact;      /* Compact active-brick f32 gather buffer */
    WGPUBuffer       b_arc_uni;      /* 16 B uniform for cs_atmos_arc_decay */
    WGPUBuffer       b_pack_uni;     /* 16 B uniform for cs_atmos_pack */
    WGPUBindGroup    bg_post_a;
    WGPUBindGroup    bg_post_b;
    WGPUBindGroup    bg_arc;
    WGPUBindGroup    bg_pack_a;
    WGPUBindGroup    bg_pack_b;
    CpdeAsyncStage   stg;
    uint32_t         last_rpids[512];
    int              queued_pack;
    int              queued_clear;
    int              queued_arc_decay;
    int              is_nested_child;
    float            queued_scale_pa;
    float            queued_cs;
} TmvAtmosGpuSess;

typedef struct TmvNestedGpuPair {
    int           bound_c;
    int           bound_f;
    int           queued;
    int           c_slot;
    int           f_slot;
    int           k_macro;
    uint32_t      r_vol;
    WGPUBuffer    b_ncfg_prolong;
    WGPUBuffer    b_ncfg_probe0;
    WGPUBuffer    b_ncfg_probe1;
    WGPUBuffer    b_ncfg_restrict;
    WGPUBuffer    b_ncfg_prep;
    WGPUBuffer    b_ncfg_reflux;
    WGPUBuffer    b_accum_clr;
    WGPUBuffer    b_accum_add;
    WGPUBuffer    b_mc0;
    WGPUBuffer    b_rdf;
    WGPUBindGroup bg_prolong[2][2];
    WGPUBindGroup bg_probe0_mc0[2][2];
    WGPUBindGroup bg_probe0_mc1[2][2];
    WGPUBindGroup bg_probe1_base[2][2];
    WGPUBindGroup bg_probe1_cur[2][2];
    WGPUBindGroup bg_restrict[2][2];
    WGPUBindGroup bg_prep_reflux;
    WGPUBindGroup bg_reflux[2];
    WGPUBindGroup bg_accum_clr;
    WGPUBindGroup bg_accum_add;
} TmvNestedGpuPair;

typedef struct TmvPdeGpuBank {
    int                 ready;
    WGPUComputePipeline p_acou;
    WGPUComputePipeline p_atmos;
    WGPUComputePipeline p_solid;
    WGPUComputePipeline p_solid_copy;
    CpdeGatherPipeline  gather;

    WGPUBindGroupLayout bgl_post;
    WGPUPipelineLayout  pl_post;
    WGPUComputePipeline p_atmos_post;

    WGPUBindGroupLayout bgl_arc;
    WGPUPipelineLayout  pl_arc;
    WGPUComputePipeline p_atmos_arc;

    WGPUBindGroupLayout bgl_pack;
    WGPUPipelineLayout  pl_pack;
    WGPUComputePipeline p_atmos_pack;

    /* `carp-pde` VRAM 2-Way Berger-Colella Nested Seam Pipelines (`0` CPU readback stalls!) */
    WGPUBindGroupLayout bgl_nested5;
    WGPUPipelineLayout  pl_nested5;
    WGPUComputePipeline p_nested_prolong;
    WGPUComputePipeline p_nested_restrict;

    WGPUBindGroupLayout bgl_nested6;
    WGPUPipelineLayout  pl_nested6;
    WGPUComputePipeline p_nested_probe;
    WGPUComputePipeline p_nested_prep;

    WGPUBindGroupLayout bgl_nested_accum;
    WGPUPipelineLayout  pl_nested_accum;
    WGPUComputePipeline p_nested_accum;

    WGPUBindGroupLayout bgl_nested4;
    WGPUPipelineLayout  pl_nested4;
    WGPUComputePipeline p_nested_reflux;
    WGPUComputePipeline p_red_brick_f32;
    WGPUComputePipeline p_red_brick_f16;

    WGPUBindGroupLayout bgl_red_final;
    WGPUPipelineLayout  pl_red_final;
    WGPUComputePipeline p_red_final;

    WGPUBuffer          b_seam_mc1;
    WGPUBuffer          b_seam_rbase;
    WGPUBuffer          b_seam_rcur;
    WGPUBuffer          b_seam_du;
    TmvNestedGpuPair    nested_pairs[TMV_PDE_MAX_NESTED_PAIRS];
    int                 n_queued_nested;

    /* `carp-pde` 24-Byte VRAM Parallel Channel Observable Reduction Buffers (Async + Sync Query) */
    WGPUBuffer          b_acou_red_cfg;
    WGPUBuffer          b_acou_red_meta;
    WGPUBindGroup       bg_acou_red_a;
    WGPUBindGroup       bg_acou_red_b;
    WGPUBindGroup       bg_acou_red_fin;
    CpdeAsyncStage      acou_red_stg;
    double              last_acou_obs[6];

    WGPUBuffer          b_red_cfg;
    WGPUBuffer          b_red_meta;
    WGPUBuffer          b_red_stg;
    WGPUBindGroup       bg_red_fin;

    CpdeAsyncSession    acou;
    TmvAtmosGpuSess     atmos[TMV_PDE_MAX_ATMOS_SLOTS];
    CpdeAsyncSession    solid[TMV_PDE_MAX_SOLID_SLOTS];
    int                 last_frame_dispatches;
} TmvPdeGpuBank;

/* ============================================================================
 * `tmblas_voxels`-Specific `@binding(8)` Volumetric Atmos Coupler Shaders
 * ============================================================================ */

static const char* k_tmv_atmos_arc_decay_wgsl =
"struct ArcCfg { decay_mul: f32, pad0: f32, pad1: f32, pad2: f32 };\n"
"@group(0) @binding(0) var<uniform> acfg: ArcCfg;\n"
"@group(0) @binding(1) var<storage, read_write> arc_buf: array<f32>;\n"
"@compute @workgroup_size(64, 1, 1)\n"
"fn cs_atmos_arc_decay(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"    let id = gid.x;\n"
"    if (id < 32768u) {\n"
"        let v = arc_buf[id] * acfg.decay_mul;\n"
"        arc_buf[id] = select(0.0, v, v > 1.0e-4);\n"
"    }\n"
"}\n";

static const char* k_tmv_atmos_post_wgsl =
CBLAS_WGSL_FOLD_CONSTS
"const CPDE_SOLID_FOLD_TAG: u32 = 0x3FFF0000u;\n"
"const R_GAS: f32          = 8.3144626;\n"
"struct PostCfg {\n"
"    n_active: u32,\n"
"    pool_cap: u32,\n"
"    vrim_mode: u32,\n"
"    pad0: u32,\n"
"    inv_scale_pa: f32,\n"
"    pad1: f32,\n"
"    pad2: f32,\n"
"    pad3: f32,\n"
"};\n"
"@group(0) @binding(0) var<uniform> pcfg: PostCfg;\n"
"@group(0) @binding(1) var<storage, read> cpde_nav: array<u32>;\n"
"@group(0) @binding(2) var<storage, read> dyn_own_u32: array<u32>;\n"
"@group(0) @binding(3) var<storage, read_write> pde_field: array<f32>;\n"
"@group(0) @binding(4) var<storage, read_write> post_out: array<atomic<i32>>;\n"
"@group(0) @binding(5) var<storage, read_write> compact_out: array<f32>;\n"
"@group(0) @binding(6) var<storage, read_write> pde_peer: array<f32>;\n"
"var<workgroup> sm_pkpa: array<f32, 64>;\n"
"var<workgroup> sm_ptk:  array<f32, 64>;\n"
"var<workgroup> sm_pspd: array<f32, 64>;\n"
"var<workgroup> sm_flg:  array<u32, 64>;\n"
"fn read_dyn_own(id: u32) -> u32 {\n"
"    let w = dyn_own_u32[id >> 2u];\n"
"    return (w >> ((id & 3u) * 8u)) & 0xFFu;\n"
"}\n"
"fn read_sdf_q8(sdf_off: u32, pid: u32, bit: u32) -> u32 {\n"
"    let idx = pid * 64u + bit;\n"
"    let w   = cpde_nav[sdf_off + (idx >> 2u)];\n"
"    return (w >> ((idx & 3u) * 8u)) & 0xFFu;\n"
"}\n"
"fn decode_sdf_vox(q: u32, is_sol: bool) -> f32 {\n"
"    if (q == 0u) { return select(1.0, -1.0, is_sol); }\n"
"    return (f32(q) - 128.0) * 0.015625;\n"
"}\n"
"fn cut_vol(is_sol: bool, d: f32) -> f32 {\n"
"    if (is_sol) { return 0.0; }\n"
"    return clamp(0.5 + d, 0.15, 1.0);\n"
"}\n"
"fn cut_ap(sa: bool, da: f32, sb: bool, db: f32) -> f32 {\n"
"    if (sa || sb) { return 0.0; }\n"
"    let a_sdf = clamp(0.5 + 0.5 * (da + db), 0.0, 1.0);\n"
"    let b_min = min(cut_vol(false, da), cut_vol(false, db));\n"
"    return min(a_sdf, 2.0 * b_min);\n"
"}\n"
"fn sample_sol_sdf(vx: i32, vy: i32, vz: i32, sdf_off: u32) -> vec2<f32> {\n"
"    if (vx < 0 || vx > 31 || vy < 0 || vy > 31 || vz < 0 || vz > 31) { return vec2<f32>(0.0, 1.0); }\n"
"    let bi  = u32(((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2));\n"
"    let sl  = cpde_nav[bi];\n"
"    if (sl == 0u) { return vec2<f32>(0.0, 1.0); }\n"
"    if ((sl & CBLAS_FOLD_BIT) != 0u) {\n"
"        let pay = sl & CBLAS_PAYLOAD30;\n"
"        if ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) { return vec2<f32>(1.0, -1.5); }\n"
"        return vec2<f32>(0.0, 1.5);\n"
"    }\n"
"    let pid = sl & CBLAS_PAYLOAD30;\n"
"    let bit = (u32(vz & 3) << 4u) | (u32(vy & 3) << 2u) | u32(vx & 3);\n"
"    let sw  = cpde_nav[512u + pid * 8u + 2u + (bit >> 5u)];\n"
"    let sol = ((sw >> (bit & 31u)) & 1u) != 0u;\n"
"    let sq  = read_sdf_q8(sdf_off, pid, bit);\n"
"    return vec2<f32>(select(0.0, 1.0, sol), decode_sdf_vox(sq, sol));\n"
"}\n"
"fn san_f32(v: f32, lo: f32, hi: f32) -> f32 {\n"
"    if (!(v >= lo) && !(v <= hi)) { return 0.0; }\n"
"    return clamp(v, lo, hi);\n"
"}\n"
"@compute @workgroup_size(4, 4, 4)\n"
"fn cs_atmos_post(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {\n"
"    let tid = (lid.z << 4u) | (lid.y << 2u) | lid.x;\n"
"    let hdr_off = 512u;\n"
"    let sdf_off = 512u + pcfg.pool_cap * 24u;\n"
"    let act_off = 512u + pcfg.pool_cap * 40u;\n"
"    var my_pkpa: f32 = 0.0;\n"
"    var my_ptk:  f32 = 0.0;\n"
"    var my_pspd: f32 = 0.0;\n"
"    var my_flg:  u32 = 0u;\n"
"    if (wid.x < pcfg.n_active) {\n"
"        let bi = cpde_nav[act_off + wid.x];\n"
"        let sl = cpde_nav[bi];\n"
"        let cbase = wid.x * 768u + tid;\n"
"        if (sl != 0u && (sl & CBLAS_FOLD_BIT) == 0u) {\n"
"            let pid = sl & CBLAS_PAYLOAD30;\n"
"            let sw  = cpde_nav[hdr_off + pid * 8u + 2u + (tid >> 5u)];\n"
"            let is_sol = ((sw >> (tid & 31u)) & 1u) != 0u;\n"
"            let sbase = pid * 768u + tid;\n"
"            let bz = bi >> 6u; let by = (bi >> 3u) & 7u; let bx = bi & 7u;\n"
"            let vx = i32(bx * 4u + lid.x);\n"
"            let vy = i32(by * 4u + lid.y);\n"
"            let vz = i32(bz * 4u + lid.z);\n"
"            var rho:   f32 = 0.0; var co2:  f32 = 0.0; var cst: f32 = 0.0; var cpl: f32 = 0.0;\n"
"            var tk:    f32 = 0.0; var ux:   f32 = 0.0; var uy:  f32 = 0.0; var uz:  f32 = 0.0;\n"
"            var csoot: f32 = 0.0; var cco2: f32 = 0.0; var ctr: f32 = 0.0; var cfrz: f32 = 0.0;\n"
"            if (!is_sol) {\n"
"                rho   = san_f32(pde_field[sbase + 0u  * 64u], 0.0, 5000.0);\n"
"                co2   = san_f32(pde_field[sbase + 1u  * 64u], 0.0, 5000.0);\n"
"                cst   = san_f32(pde_field[sbase + 2u  * 64u], 0.0, 5000.0);\n"
"                cpl   = san_f32(pde_field[sbase + 3u  * 64u], 0.0, 5000.0);\n"
"                tk    = san_f32(pde_field[sbase + 4u  * 64u], 0.0, 5200.0);\n"
"                ux    = san_f32(pde_field[sbase + 5u  * 64u], -355.0, 355.0);\n"
"                uy    = san_f32(pde_field[sbase + 6u  * 64u], -355.0, 355.0);\n"
"                uz    = san_f32(pde_field[sbase + 7u  * 64u], -355.0, 355.0);\n"
"                csoot = san_f32(pde_field[sbase + 8u  * 64u], 0.0, 5000.0);\n"
"                cco2  = san_f32(pde_field[sbase + 9u  * 64u], 0.0, 5000.0);\n"
"                ctr   = san_f32(pde_field[sbase + 10u * 64u], 0.0, 5000.0);\n"
"                cfrz  = san_f32(pde_field[sbase + 11u * 64u], 0.0, 5000.0);\n"
"                if (pcfg.vrim_mode != 0u) {\n"
"                    let v2 = pcfg.vrim_mode == 2u;\n"
"                    if (vx == 0 || vx == 31 || vy == 0 || vy == 31 || vz == 0 || vz == 31) {\n"
"                        let rk = select(0.45, 0.34, v2);\n"
"                        rho = rho * rk; co2 = co2 * rk; cst = cst * rk; cpl = cpl * rk;\n"
"                        csoot = csoot * rk; cco2 = cco2 * rk; ctr = ctr * rk; cfrz = cfrz * rk;\n"
"                    } else {\n"
"                        let rx = (f32(vx) + 0.5) - 16.0;\n"
"                        let ry = (f32(vy) + 0.5) - 16.0;\n"
"                        let rz = (f32(vz) + 0.5) - 16.0;\n"
"                        let r2c = rx * rx + ry * ry + rz * rz;\n"
"                        let r_thr = select(13.0, 11.8, v2);\n"
"                        if (r2c > r_thr * r_thr) {\n"
"                            let rdot = rx * ux + ry * uy + rz * uz;\n"
"                            if (rdot > 0.0) {\n"
"                                let sp = max(select(0.56, 0.42, v2), 1.0 - 0.16 * (sqrt(r2c) - r_thr));\n"
"                                rho = rho * sp; co2 = co2 * sp; cst = cst * sp; cpl = cpl * sp;\n"
"                                csoot = csoot * sp; cco2 = cco2 * sp; ctr = ctr * sp; cfrz = cfrz * sp;\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                    if (v2) {\n"
"                        let p_open = rho * R_GAS * max(2.7, tk);\n"
"                        if (p_open < 24000.0) {\n"
"                            let vd = select(0.986, 0.968, p_open < 4000.0);\n"
"                            rho = rho * vd; co2 = co2 * vd; cst = cst * vd; cpl = cpl * vd;\n"
"                            csoot = csoot * vd; cco2 = cco2 * vd; ctr = ctr * vd; cfrz = cfrz * vd;\n"
"                            if (tk > 295.0) { tk = 295.0 + (tk - 295.0) * 0.992; }\n"
"                        }\n"
"                    }\n"
"                }\n"
"                if (rho <= 8.0e-3) {\n"
"                    rho = 0.0; co2 = 0.0; cst = 0.0; cpl = 0.0; tk = 0.0; ux = 0.0; uy = 0.0; uz = 0.0;\n"
"                    csoot = 0.0; cco2 = 0.0; ctr = 0.0; cfrz = 0.0;\n"
"                } else {\n"
"                    if (tk < 65.0) { tk = 250.0; }\n"
"                    co2   = min(co2,   rho);\n"
"                    cst   = min(cst,   rho);\n"
"                    cpl   = min(cpl,   rho);\n"
"                    csoot = min(csoot, 5000.0);\n"
"                    cco2  = min(cco2,  rho);\n"
"                    ctr   = min(ctr,   rho);\n"
"                    cfrz  = min(cfrz,  rho);\n"
"                    let p_pa  = rho * R_GAS * tk;\n"
"                    let p_kpa = 0.001 * p_pa;\n"
"                    let spd   = sqrt(ux * ux + uy * uy + uz * uz);\n"
"                    my_pkpa = p_kpa; my_ptk = tk; my_pspd = spd;\n"
"                    if (p_pa > 5.0) { my_flg = my_flg | 5u; }\n"
"                    if ((tk > 535.0 && cpl > 0.02 && co2 > 0.02) || (tk > 1080.0 && ctr > 0.01 && co2 > 0.01) || (tk > 82.0 && cfrz > 0.02 && (rho - cpl - ctr - cfrz) > 0.02)) { my_flg = my_flg | 2u; }\n"
"                    if (p_pa > 10.0 && vx >= 1 && vx <= 30 && vy >= 1 && vy <= 30 && vz >= 1 && vz <= 30) {\n"
"                        let id_me  = u32((vz * 32 + vy) * 32 + vx);\n"
"                        let own_me = read_dyn_own(id_me);\n"
"                        let sq_me  = read_sdf_q8(sdf_off, pid, tid);\n"
"                        let d_me   = decode_sdf_vox(sq_me, false);\n"
"                        let p_norm = clamp(p_pa * pcfg.inv_scale_pa, 0.0, 16.0) * 65536.0;\n"
"                        var dx6 = array<i32, 6>(-1, 1, 0, 0, 0, 0);\n"
"                        var dy6 = array<i32, 6>(0, 0, -1, 1, 0, 0);\n"
"                        var dz6 = array<i32, 6>(0, 0, 0, 0, -1, 1);\n"
"                        for (var k: u32 = 0u; k < 6u; k = k + 1u) {\n"
"                            let nvx = vx + dx6[k]; let nvy = vy + dy6[k]; let nvz = vz + dz6[k];\n"
"                            let nid = u32((nvz * 32 + nvy) * 32 + nvx);\n"
"                            let nss = sample_sol_sdf(nvx, nvy, nvz, sdf_off);\n"
"                            let n_sol = nss.x > 0.5;\n"
"                            let n_dv  = nss.y;\n"
"                            let blocked = 1.0 - cut_ap(false, d_me, n_sol, n_dv);\n"
"                            if (blocked > 1.0e-5) {\n"
"                                let own_n = read_dyn_own(nid);\n"
"                                var own: u32 = 0u;\n"
"                                if (n_sol) { own = own_n; }\n"
"                                else if (own_n > 0u) { own = own_n; }\n"
"                                else if (n_dv >= 0.49) { own = own_me; }\n"
"                                if (own > 0u && own <= 64u) {\n"
"                                    let di   = (own - 1u) * 6u;\n"
"                                    let fmag = p_norm * blocked;\n"
"                                    let fx   = fmag * f32(dx6[k]);\n"
"                                    let fy   = fmag * f32(dy6[k]);\n"
"                                    let fz   = fmag * f32(dz6[k]);\n"
"                                    let rx_g = f32(vx) + 0.5 + 0.5 * f32(dx6[k]) - 16.0;\n"
"                                    let ry_g = f32(vy) + 0.5 + 0.5 * f32(dy6[k]) - 16.0;\n"
"                                    let rz_g = f32(vz) + 0.5 + 0.5 * f32(dz6[k]) - 16.0;\n"
"                                    let tx   = ry_g * fz - rz_g * fy;\n"
"                                    let ty   = rz_g * fx - rx_g * fz;\n"
"                                    let tz   = rx_g * fy - ry_g * fx;\n"
"                                    atomicAdd(&post_out[di + 0u], i32(round(fx)));\n"
"                                    atomicAdd(&post_out[di + 1u], i32(round(fy)));\n"
"                                    atomicAdd(&post_out[di + 2u], i32(round(fz)));\n"
"                                    atomicAdd(&post_out[di + 3u], i32(round(tx)));\n"
"                                    atomicAdd(&post_out[di + 4u], i32(round(ty)));\n"
"                                    atomicAdd(&post_out[di + 5u], i32(round(tz)));\n"
"                                }\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                }\n"
"            }\n"
"            pde_field[sbase + 0u  * 64u] = rho;   pde_peer[sbase + 0u  * 64u] = rho;   compact_out[cbase + 0u  * 64u] = rho;\n"
"            pde_field[sbase + 1u  * 64u] = co2;   pde_peer[sbase + 1u  * 64u] = co2;   compact_out[cbase + 1u  * 64u] = co2;\n"
"            pde_field[sbase + 2u  * 64u] = cst;   pde_peer[sbase + 2u  * 64u] = cst;   compact_out[cbase + 2u  * 64u] = cst;\n"
"            pde_field[sbase + 3u  * 64u] = cpl;   pde_peer[sbase + 3u  * 64u] = cpl;   compact_out[cbase + 3u  * 64u] = cpl;\n"
"            pde_field[sbase + 4u  * 64u] = tk;    pde_peer[sbase + 4u  * 64u] = tk;    compact_out[cbase + 4u  * 64u] = tk;\n"
"            pde_field[sbase + 5u  * 64u] = ux;    pde_peer[sbase + 5u  * 64u] = ux;    compact_out[cbase + 5u  * 64u] = ux;\n"
"            pde_field[sbase + 6u  * 64u] = uy;    pde_peer[sbase + 6u  * 64u] = uy;    compact_out[cbase + 6u  * 64u] = uy;\n"
"            pde_field[sbase + 7u  * 64u] = uz;    pde_peer[sbase + 7u  * 64u] = uz;    compact_out[cbase + 7u  * 64u] = uz;\n"
"            pde_field[sbase + 8u  * 64u] = csoot; pde_peer[sbase + 8u  * 64u] = csoot; compact_out[cbase + 8u  * 64u] = csoot;\n"
"            pde_field[sbase + 9u  * 64u] = cco2;  pde_peer[sbase + 9u  * 64u] = cco2;  compact_out[cbase + 9u  * 64u] = cco2;\n"
"            pde_field[sbase + 10u * 64u] = ctr;   pde_peer[sbase + 10u * 64u] = ctr;   compact_out[cbase + 10u * 64u] = ctr;\n"
"            pde_field[sbase + 11u * 64u] = cfrz;  pde_peer[sbase + 11u * 64u] = cfrz;  compact_out[cbase + 11u * 64u] = cfrz;\n"
"        } else {\n"
"            for (var c: u32 = 0u; c < 12u; c = c + 1u) { compact_out[cbase + c * 64u] = 0.0; }\n"
"        }\n"
"    }\n"
"    sm_pkpa[tid] = my_pkpa; sm_ptk[tid] = my_ptk; sm_pspd[tid] = my_pspd; sm_flg[tid] = my_flg;\n"
"    workgroupBarrier();\n"
"    if (tid < 32u) { sm_pkpa[tid] = max(sm_pkpa[tid], sm_pkpa[tid+32u]); sm_ptk[tid] = max(sm_ptk[tid], sm_ptk[tid+32u]); sm_pspd[tid] = max(sm_pspd[tid], sm_pspd[tid+32u]); sm_flg[tid] = sm_flg[tid] | sm_flg[tid+32u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 16u) { sm_pkpa[tid] = max(sm_pkpa[tid], sm_pkpa[tid+16u]); sm_ptk[tid] = max(sm_ptk[tid], sm_ptk[tid+16u]); sm_pspd[tid] = max(sm_pspd[tid], sm_pspd[tid+16u]); sm_flg[tid] = sm_flg[tid] | sm_flg[tid+16u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 8u)  { sm_pkpa[tid] = max(sm_pkpa[tid], sm_pkpa[tid+8u]);  sm_ptk[tid] = max(sm_ptk[tid], sm_ptk[tid+8u]);  sm_pspd[tid] = max(sm_pspd[tid], sm_pspd[tid+8u]);  sm_flg[tid] = sm_flg[tid] | sm_flg[tid+8u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 4u)  { sm_pkpa[tid] = max(sm_pkpa[tid], sm_pkpa[tid+4u]);  sm_ptk[tid] = max(sm_ptk[tid], sm_ptk[tid+4u]);  sm_pspd[tid] = max(sm_pspd[tid], sm_pspd[tid+4u]);  sm_flg[tid] = sm_flg[tid] | sm_flg[tid+4u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 2u)  { sm_pkpa[tid] = max(sm_pkpa[tid], sm_pkpa[tid+2u]);  sm_ptk[tid] = max(sm_ptk[tid], sm_ptk[tid+2u]);  sm_pspd[tid] = max(sm_pspd[tid], sm_pspd[tid+2u]);  sm_flg[tid] = sm_flg[tid] | sm_flg[tid+2u]; }\n"
"    workgroupBarrier();\n"
"    if (tid == 0u && wid.x < pcfg.n_active) {\n"
"        let ob = 384u + wid.x * 4u;\n"
"        atomicStore(&post_out[ob + 0u], bitcast<i32>(max(sm_pkpa[0], sm_pkpa[1])));\n"
"        atomicStore(&post_out[ob + 1u], bitcast<i32>(max(sm_ptk[0],  sm_ptk[1])));\n"
"        atomicStore(&post_out[ob + 2u], bitcast<i32>(max(sm_pspd[0], sm_pspd[1])));\n"
"        atomicStore(&post_out[ob + 3u], i32(sm_flg[0] | sm_flg[1]));\n"
"    }\n"
"}\n";

static const char* k_tmv_atmos_pack_wgsl =
CBLAS_WGSL_FOLD_CONSTS
"const CPDE_SOLID_FOLD_TAG: u32 = 0x3FFF0000u;\n"
"const CPDE_STATE_FOLD_TAG: u32 = 0x3FFE0000u;\n"
"const R_GAS: f32               = 8.3144626;\n"
"struct PackCfg {\n"
"    slot_idx: u32,\n"
"    has_arc: u32,\n"
"    clear_only: u32,\n"
"    pad0: u32,\n"
"};\n"
"struct OpenEval {\n"
"    is_sol: bool,\n"
"    w_gas: u32,\n"
"    pkpa: f32,\n"
"    tkel: f32,\n"
"    soot: f32,\n"
"    vap: f32,\n"
"    arc: f32,\n"
"    cpl: f32,\n"
"    o2f: f32,\n"
"    co2f: f32,\n"
"    ctr: f32,\n"
"    cfrz: f32,\n"
"};\n"
"@group(0) @binding(0) var<uniform> kcfg: PackCfg;\n"
"@group(0) @binding(1) var<storage, read> cpde_nav: array<u32>;\n"
"@group(0) @binding(2) var<storage, read> pde_field: array<f32>;\n"
"@group(0) @binding(3) var<storage, read> arc_buf: array<f32>;\n"
"@group(0) @binding(4) var<storage, read> brick_rpids: array<u32>;\n"
"@group(0) @binding(5) var<storage, read_write> pool_hdr_out: array<u32>;\n"
"@group(0) @binding(6) var<storage, read_write> pool_cell_out: array<u32>;\n"
"@group(0) @binding(7) var<storage, read> cpde_cfg: array<f32>;\n"
"var<workgroup> wg_occ: array<atomic<u32>, 2>;\n"
"fn san_f32(v: f32, lo: f32, hi: f32) -> f32 {\n"
"    if (!(v >= lo) && !(v <= hi)) { return 0.0; }\n"
"    return clamp(v, lo, hi);\n"
"}\n"
"fn encode_pkpa_q8(p_kpa: f32) -> u32 {\n"
"    let p = san_f32(p_kpa, 0.0, 1600.0);\n"
"    return u32(clamp(round(sqrt(p * (1.0 / 1600.0)) * 255.0), 0.0, 255.0));\n"
"}\n"
"fn encode_temp_q7(t_kel: f32) -> u32 {\n"
"    let t = san_f32(t_kel, 0.0, 65000.0);\n"
"    if (t <= 315.0) { return 0u; }\n"
"    return u32(clamp(round((t - 300.0) * 0.05), 1.0, 127.0));\n"
"}\n"
"fn pack_gas_voxel(p_kpa: f32, t_kel: f32, soot_v: f32, vap_v: f32, arc_v: f32, c_pl: f32, o2_f: f32, co2_f: f32, c_tr: f32, c_frz: f32, has_rho: bool) -> u32 {\n"
"    let pk   = san_f32(p_kpa,  0.0, 65000.0);\n"
"    let tk   = san_f32(t_kel,  0.0, 65000.0);\n"
"    let sv   = san_f32(soot_v, 0.0, 3.0);\n"
"    let vv   = san_f32(vap_v,  0.0, 3.0);\n"
"    let av   = san_f32(arc_v,  0.0, 4.0);\n"
"    let pl   = san_f32(c_pl,   0.0, 5000.0);\n"
"    let o2   = san_f32(o2_f,   0.0, 1.0);\n"
"    let co2f = san_f32(co2_f,  0.0, 1.0);\n"
"    let tr   = san_f32(c_tr,   0.0, 5000.0);\n"
"    let frz  = san_f32(c_frz,  0.0, 5000.0);\n"
"    if (!has_rho && av <= 0.012) { return 0u; }\n"
"    let tq = encode_temp_q7(tk);\n"
"    let ph = 2u << 28u;\n"
"    if (av > 0.012) {\n"
"        let fq = u32(clamp(round(min(1.0, av * (1.0 / 3.1)) * 31.0), 1.0, 31.0));\n"
"        let s4 = u32(clamp(round(min(1.0, sv * (1.0 / 2.4)) * 15.0), 0.0, 15.0));\n"
"        let p4 = u32(clamp(round(sqrt(min(1600.0, pk) * (1.0 / 1600.0)) * 15.0), 0.0, 15.0));\n"
"        let q8 = s4 | (p4 << 4u);\n"
"        return 15u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (tr > 0.03 && tr * 0.45 >= sv && tr * 0.45 >= vv && tr >= pl * 0.55 && tr >= frz * 0.55) {\n"
"        let fq = u32(clamp(round(min(1.0, tr * (1.0 / 4.5)) * 31.0), 1.0, 31.0));\n"
"        let q8 = encode_pkpa_q8(pk);\n"
"        return 18u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (pl > 0.03 && pl * 0.35 >= sv && pl * 0.35 >= vv && pl >= frz * 0.55) {\n"
"        let fq = u32(clamp(round(min(1.0, pl * (1.0 / 4.5)) * 31.0), 1.0, 31.0));\n"
"        let q8 = encode_pkpa_q8(pk);\n"
"        return 13u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (frz > 0.025 && frz * 0.55 >= sv) {\n"
"        let f_str = min(1.0, frz * (1.0 / 3.8) + vv * 0.45);\n"
"        let fq = u32(clamp(round(f_str * 31.0), 1.0, 31.0));\n"
"        let q8 = encode_pkpa_q8(pk);\n"
"        return 23u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (sv > 0.025 && vv > 0.025) {\n"
"        let sq = u32(clamp(round(min(1.0, sv * (1.0 / 2.55)) * 5.0), 0.0, 5.0));\n"
"        let vq = u32(clamp(round(min(1.0, vv * (1.0 / 2.55)) * 4.0), 0.0, 4.0));\n"
"        let fq = 1u + sq * 5u + vq;\n"
"        let q8 = encode_pkpa_q8(pk);\n"
"        return 16u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (sv > 0.006 && sv >= vv) {\n"
"        let fq = u32(clamp(round(min(1.0, sv * (1.0 / 2.55)) * 31.0), 1.0, 31.0));\n"
"        let q8 = encode_pkpa_q8(pk);\n"
"        return 14u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (vv > 0.006) {\n"
"        let fq = u32(clamp(round(min(1.0, vv * (1.0 / 2.55)) * 31.0), 1.0, 31.0));\n"
"        let q8 = encode_pkpa_q8(pk);\n"
"        return 11u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (has_rho && pk >= 0.08 && co2f > 0.22 && co2f > o2) {\n"
"        let fq = u32(clamp(round(min(1.0, co2f) * 31.0), 1.0, 31.0));\n"
"        let q8 = max(1u, encode_pkpa_q8(pk));\n"
"        return 17u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    if (has_rho && pk >= 0.08) {\n"
"        let fq = 1u + u32(clamp(round(min(1.0, o2 * (1.0 / 0.30)) * 30.0), 0.0, 30.0));\n"
"        let q8 = max(1u, encode_pkpa_q8(pk));\n"
"        return 12u | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph;\n"
"    }\n"
"    return 0u;\n"
"}\n"
"fn eval_cell(vx: i32, vy: i32, vz: i32) -> OpenEval {\n"
"    var r: OpenEval;\n"
"    r.is_sol = false; r.w_gas = 0u; r.pkpa = 0.0; r.tkel = 0.0;\n"
"    r.soot = 0.0; r.vap = 0.0; r.arc = 0.0; r.cpl = 0.0; r.o2f = 0.0; r.co2f = 0.0; r.ctr = 0.0; r.cfrz = 0.0;\n"
"    if (vx < 0 || vx > 31 || vy < 0 || vy > 31 || vz < 0 || vz > 31) { return r; }\n"
"    let id = u32((vz * 32 + vy) * 32 + vx);\n"
"    let arc_v = select(0.0, san_f32(arc_buf[id], 0.0, 4.0), kcfg.has_arc != 0u);\n"
"    let bi = u32(((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2));\n"
"    let bit = (u32(vz & 3) << 4u) | (u32(vy & 3) << 2u) | u32(vx & 3);\n"
"    let sl = cpde_nav[bi];\n"
"    if (sl == 0u) {\n"
"        if (arc_v > 0.012) {\n"
"            r.tkel = 3200.0; r.arc = arc_v;\n"
"            r.w_gas = pack_gas_voxel(0.0, 3200.0, 0.0, 0.0, arc_v, 0.0, 0.0, 0.0, 0.0, 0.0, false);\n"
"        }\n"
"        return r;\n"
"    }\n"
"    if ((sl & CBLAS_FOLD_BIT) != 0u) {\n"
"        let pay = sl & CBLAS_PAYLOAD30;\n"
"        if ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) {\n"
"            r.is_sol = true;\n"
"            if (arc_v > 0.012) {\n"
"                r.tkel = 3200.0; r.arc = arc_v;\n"
"                r.w_gas = pack_gas_voxel(0.0, 3200.0, 0.0, 0.0, arc_v, 0.0, 0.0, 0.0, 0.0, 0.0, false);\n"
"            }\n"
"            return r;\n"
"        }\n"
"        if ((pay & 0x3FFF0000u) == CPDE_STATE_FOLD_TAG) {\n"
"            let fb    = 1140u + (pay & 0x3Fu) * 12u;\n"
"            let rho   = san_f32(cpde_cfg[fb + 0u], 0.0, 5000.0);\n"
"            let t_kel = san_f32(cpde_cfg[fb + 4u], 0.0, 65000.0);\n"
"            let p_pa  = rho * R_GAS * t_kel;\n"
"            let has_r = (rho > 1.0e-5 && p_pa > 5.0);\n"
"            if (has_r) {\n"
"                let p_kpa  = san_f32(0.001 * p_pa, 0.0, 65000.0);\n"
"                let c_o2   = san_f32(cpde_cfg[fb + 1u],  0.0, 5000.0);\n"
"                let vap_c  = san_f32(cpde_cfg[fb + 2u],  0.0, 5000.0);\n"
"                let c_pl   = san_f32(cpde_cfg[fb + 3u],  0.0, 5000.0);\n"
"                let soot_c = san_f32(cpde_cfg[fb + 8u],  0.0, 5000.0);\n"
"                let c_co2  = san_f32(cpde_cfg[fb + 9u],  0.0, 5000.0);\n"
"                let c_tr   = san_f32(cpde_cfg[fb + 10u], 0.0, 5000.0);\n"
"                let c_frz  = san_f32(cpde_cfg[fb + 11u], 0.0, 5000.0);\n"
"                let o2_f   = clamp(c_o2  / (rho + 1.0e-9), 0.0, 1.0);\n"
"                let co2_f  = clamp(c_co2 / (rho + 1.0e-9), 0.0, 1.0);\n"
"                let soot_v = select(0.0, 0.042 * soot_c + 0.34 * sqrt(max(0.0, soot_c)), soot_c > 0.004);\n"
"                let vap_v  = select(0.0, 0.032 * vap_c  + 0.28 * sqrt(max(0.0, vap_c)),  vap_c  > 0.004);\n"
"                r.pkpa = p_kpa; r.tkel = t_kel; r.soot = soot_v; r.vap = vap_v; r.arc = arc_v; r.cpl = c_pl; r.o2f = o2_f; r.co2f = co2_f; r.ctr = c_tr; r.cfrz = c_frz;\n"
"                r.w_gas = pack_gas_voxel(p_kpa, t_kel, soot_v, vap_v, arc_v, c_pl, o2_f, co2_f, c_tr, c_frz, true);\n"
"                return r;\n"
"            }\n"
"        }\n"
"        if (arc_v > 0.012) {\n"
"            r.tkel = 3200.0; r.arc = arc_v;\n"
"            r.w_gas = pack_gas_voxel(0.0, 3200.0, 0.0, 0.0, arc_v, 0.0, 0.0, 0.0, 0.0, 0.0, false);\n"
"        }\n"
"        return r;\n"
"    }\n"
"    let pid = sl & CBLAS_PAYLOAD30;\n"
"    let sw  = cpde_nav[512u + pid * 8u + 2u + (bit >> 5u)];\n"
"    if (((sw >> (bit & 31u)) & 1u) != 0u) {\n"
"        r.is_sol = true;\n"
"        if (arc_v > 0.012) {\n"
"            r.tkel = 3200.0; r.arc = arc_v;\n"
"            r.w_gas = pack_gas_voxel(0.0, 3200.0, 0.0, 0.0, arc_v, 0.0, 0.0, 0.0, 0.0, 0.0, false);\n"
"        }\n"
"        return r;\n"
"    }\n"
"    let sb    = pid * 768u + bit;\n"
"    let rho   = san_f32(pde_field[sb + 0u * 64u], 0.0, 5000.0);\n"
"    var t_kel = san_f32(pde_field[sb + 4u * 64u], 0.0, 65000.0);\n"
"    let p_pa  = rho * R_GAS * t_kel;\n"
"    let has_rho = (rho > 1.0e-5 && p_pa > 5.0);\n"
"    if (!has_rho && arc_v <= 0.012) { return r; }\n"
"    if (!has_rho) {\n"
"        r.tkel = 3200.0; r.arc = arc_v;\n"
"        r.w_gas = pack_gas_voxel(0.0, 3200.0, 0.0, 0.0, arc_v, 0.0, 0.0, 0.0, 0.0, 0.0, false);\n"
"        return r;\n"
"    }\n"
"    let p_kpa  = san_f32(0.001 * p_pa, 0.0, 65000.0);\n"
"    if (arc_v > 0.012 && t_kel < 295.0) { t_kel = 295.0; }\n"
"    let c_o2   = san_f32(pde_field[sb + 1u  * 64u], 0.0, 5000.0);\n"
"    let vap_c  = san_f32(pde_field[sb + 2u  * 64u], 0.0, 5000.0);\n"
"    let c_pl   = san_f32(pde_field[sb + 3u  * 64u], 0.0, 5000.0);\n"
"    let soot_c = san_f32(pde_field[sb + 8u  * 64u], 0.0, 5000.0);\n"
"    let c_co2  = san_f32(pde_field[sb + 9u  * 64u], 0.0, 5000.0);\n"
"    let c_tr   = san_f32(pde_field[sb + 10u * 64u], 0.0, 5000.0);\n"
"    let c_frz  = san_f32(pde_field[sb + 11u * 64u], 0.0, 5000.0);\n"
"    let o2_f   = clamp(c_o2  / (rho + 1.0e-9), 0.0, 1.0);\n"
"    let co2_f  = clamp(c_co2 / (rho + 1.0e-9), 0.0, 1.0);\n"
"    let soot_v = select(0.0, 0.042 * soot_c + 0.34 * sqrt(max(0.0, soot_c)), soot_c > 0.004);\n"
"    var vap_v  = select(0.0, 0.032 * vap_c  + 0.28 * sqrt(max(0.0, vap_c)),  vap_c  > 0.004);\n"
"    if (soot_c <= 0.01 * rho && c_co2 <= 0.22 * rho && c_tr <= 0.03 && c_pl <= 0.03 && c_frz <= 0.025 && t_kel < 318.0) {\n"
"        let ux = san_f32(pde_field[sb + 5u * 64u], -355.0, 355.0);\n"
"        let uy = san_f32(pde_field[sb + 6u * 64u], -355.0, 355.0);\n"
"        let uz = san_f32(pde_field[sb + 7u * 64u], -355.0, 355.0);\n"
"        let spd = sqrt(ux * ux + uy * uy + uz * uz);\n"
"        if (spd > 38.0 && p_kpa > 1.0) {\n"
"            let p2 = p_kpa * p_kpa;\n"
"            let p_nucl = p2 / (900.0 + p2);\n"
"            let v_fac  = (spd - 38.0) / (140.0 + 0.65 * (spd - 38.0));\n"
"            vap_v = vap_v + 1.35 * v_fac * p_nucl;\n"
"        }\n"
"    }\n"
"    r.pkpa = p_kpa; r.tkel = t_kel; r.soot = soot_v; r.vap = vap_v; r.arc = arc_v; r.cpl = c_pl; r.o2f = o2_f; r.co2f = co2_f; r.ctr = c_tr; r.cfrz = c_frz;\n"
"    r.w_gas = pack_gas_voxel(p_kpa, t_kel, soot_v, vap_v, arc_v, c_pl, o2_f, co2_f, c_tr, c_frz, true);\n"
"    return r;\n"
"}\n"
"@compute @workgroup_size(4, 4, 4)\n"
"fn cs_atmos_pack(\n"
"    @builtin(local_invocation_id)    lid: vec3<u32>,\n"
"    @builtin(workgroup_id)           wid: vec3<u32>,\n"
"    @builtin(local_invocation_index) tid: u32\n"
") {\n"
"    if (tid < 2u) {\n"
"        atomicStore(&wg_occ[tid], 0u);\n"
"    }\n"
"    workgroupBarrier();\n"
"    let bi    = wid.x;\n"
"    let r_pid = select(0u, brick_rpids[bi], bi < 512u);\n"
"    var packed: u32 = 0u;\n"
"    if (r_pid > 0u && kcfg.clear_only == 0u) {\n"
"        let bz = bi >> 6u; let by = (bi >> 3u) & 7u; let bx = bi & 7u;\n"
"        let vx = i32(bx * 4u + lid.x);\n"
"        let vy = i32(by * 4u + lid.y);\n"
"        let vz = i32(bz * 4u + lid.z);\n"
"        let me = eval_cell(vx, vy, vz);\n"
"        if (!me.is_sol || me.w_gas != 0u) {\n"
"            packed = me.w_gas;\n"
"        } else {\n"
"            var dx6 = array<i32, 6>(-1, 1, 0, 0, 0, 0);\n"
"            var dy6 = array<i32, 6>(0, 0, -1, 1, 0, 0);\n"
"            var dz6 = array<i32, 6>(0, 0, 0, 0, -1, 1);\n"
"            var sum_p: f32 = 0.0; var sum_t: f32 = 0.0;\n"
"            var sum_s: f32 = 0.0; var sum_v: f32 = 0.0; var sum_a: f32 = 0.0;\n"
"            var max_pl: f32 = 0.0; var sum_o2: f32 = 0.0; var sum_co2: f32 = 0.0; var max_tr: f32 = 0.0; var max_frz: f32 = 0.0; var cnt: u32 = 0u;\n"
"            for (var d: u32 = 0u; d < 6u; d = d + 1u) {\n"
"                let nb = eval_cell(vx + dx6[d], vy + dy6[d], vz + dz6[d]);\n"
"                if (!nb.is_sol && nb.w_gas != 0u) {\n"
"                    sum_p   = sum_p + nb.pkpa;\n"
"                    sum_t   = sum_t + select(295.0, nb.tkel, nb.tkel > 10.0);\n"
"                    sum_s   = sum_s + nb.soot;\n"
"                    sum_v   = sum_v + nb.vap;\n"
"                    sum_a   = sum_a + nb.arc;\n"
"                    max_pl  = max(max_pl, nb.cpl);\n"
"                    sum_o2  = sum_o2 + nb.o2f;\n"
"                    sum_co2 = sum_co2 + nb.co2f;\n"
"                    max_tr  = max(max_tr, nb.ctr);\n"
"                    max_frz = max(max_frz, nb.cfrz);\n"
"                    cnt     = cnt + 1u;\n"
"                }\n"
"            }\n"
"            if (cnt > 0u) {\n"
"                let inv = 1.0 / f32(cnt);\n"
"                let mp  = sum_p * inv;\n"
"                packed  = pack_gas_voxel(mp, sum_t * inv, sum_s * inv * 0.94, sum_v * inv * 0.94, sum_a * inv * 0.94, max_pl, sum_o2 * inv, sum_co2 * inv, max_tr, max_frz, mp > 0.005);\n"
"            }\n"
"        }\n"
"    }\n"
"    let bit = lid.x | (lid.y << 2u) | (lid.z << 4u);\n"
"    if (r_pid > 0u) {\n"
"        pool_cell_out[r_pid * 64u + bit] = packed;\n"
"        if (packed != 0u) {\n"
"            let widx = select(0u, 1u, bit >= 32u);\n"
"            atomicOr(&wg_occ[widx], 1u << (bit & 31u));\n"
"        }\n"
"    }\n"
"    workgroupBarrier();\n"
"    if (r_pid > 0u && tid == 0u) {\n"
"        let hb = r_pid * 8u;\n"
"        pool_hdr_out[hb + 0u] = atomicLoad(&wg_occ[0]);\n"
"        pool_hdr_out[hb + 1u] = atomicLoad(&wg_occ[1]);\n"
"        pool_hdr_out[hb + 2u] = 0u;\n"
"        pool_hdr_out[hb + 3u] = 0u;\n"
"        pool_hdr_out[hb + 4u] = 0u;\n"
"        pool_hdr_out[hb + 5u] = 0u;\n"
"        pool_hdr_out[hb + 6u] = 0u;\n"
"        pool_hdr_out[hb + 7u] = 0u;\n"
"    }\n"
"}\n";

static const char* k_tmv_nested_accum_rdf_wgsl =
"struct AccumCfg { n_words: u32, clear_first: u32, pad0: u32, pad1: u32 };\n"
"@group(0) @binding(0) var<uniform> acfg: AccumCfg;\n"
"@group(0) @binding(1) var<storage, read> rbase: array<f32>;\n"
"@group(0) @binding(2) var<storage, read> rcur: array<f32>;\n"
"@group(0) @binding(3) var<storage, read_write> rdf: array<f32>;\n"
"@compute @workgroup_size(64, 1, 1)\n"
"fn cs_nested_accum_rdf(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"    let i = gid.x;\n"
"    if (i < acfg.n_words) {\n"
"        let prev = select(rdf[i], 0.0, acfg.clear_first != 0u);\n"
"        rdf[i] = prev + (rcur[i] - rbase[i]);\n"
"    }\n"
"}\n";

/* Single-Encoder VRAM Berger-Colella Seam Reflux Increment Builder (`12` workgroups of `64` threads: `wid.x = c in 0..11`)!
 * Consumes `mc0`, `mc1`, and accumulated `rdf` directly in VRAM and writes `seam_du` (`[has_flag, du_0..du_11]` per ring cell)
 * for `carp-pde`'s `nested-reflux-wgsl-ex` with `0` CPU readbacks! */
static const char* k_tmv_nested_prep_reflux_wgsl =
CBLAS_WGSL_FOLD_CONSTS
"@group(0) @binding(0) var<storage, read> ncfg: array<f32>;\n"
"@group(0) @binding(1) var<storage, read> nav_c: array<u32>;\n"
"@group(0) @binding(2) var<storage, read> mc0: array<f32>;\n"
"@group(0) @binding(3) var<storage, read> mc1: array<f32>;\n"
"@group(0) @binding(4) var<storage, read> rdf: array<f32>;\n"
"@group(0) @binding(5) var<storage, read_write> seam_du: array<f32>;\n"
"var<workgroup> sm_a: array<f32, 64>;\n"
"var<workgroup> sm_b: array<f32, 64>;\n"
"fn prep_beta_ring(r: u32, rx_dim: i32, ry_dim: i32, rxy: u32, cx0: i32, cx1: i32, cy0: i32, cy1: i32, cz0: i32, cz1: i32, bdim_c: u32, pcap_c: u32) -> f32 {\n"
"    let riz = i32(r / rxy);\n"
"    let rem = r - u32(riz) * rxy;\n"
"    let riy = i32(rem / u32(rx_dim));\n"
"    let rix = i32(rem - u32(riy) * u32(rx_dim));\n"
"    let cx  = (cx0 - 1) + rix;\n"
"    let cy  = (cy0 - 1) + riy;\n"
"    let cz  = (cz0 - 1) + riz;\n"
"    if (cx >= cx0 && cx < cx1 && cy >= cy0 && cy < cy1 && cz >= cz0 && cz < cz1) { return -1.0; }\n"
"    let cdim = i32(bdim_c * 4u);\n"
"    if (cx < 0 || cx >= cdim || cy < 0 || cy >= cdim || cz < 0 || cz >= cdim) { return -1.0; }\n"
"    let csl = nav_c[(u32(cz >> 2) * bdim_c + u32(cy >> 2)) * bdim_c + u32(cx >> 2)];\n"
"    if (csl == 0u || (csl & CBLAS_FOLD_BIT) != 0u) { return -1.0; }\n"
"    let cpid = csl & CBLAS_PAYLOAD30;\n"
"    if (cpid >= pcap_c) { return -1.0; }\n"
"    let cbit = (u32(cz & 3) << 4u) | (u32(cy & 3) << 2u) | u32(cx & 3);\n"
"    let chdr_off = bdim_c * bdim_c * bdim_c;\n"
"    let csw = nav_c[chdr_off + cpid * 8u + 2u + (cbit >> 5u)];\n"
"    if (((csw >> (cbit & 31u)) & 1u) != 0u) { return -1.0; }\n"
"    let csdf_off = chdr_off + pcap_c * 24u;\n"
"    let csqw = nav_c[csdf_off + cpid * 16u + (cbit >> 2u)];\n"
"    let csq  = (csqw >> ((cbit & 3u) * 8u)) & 0xFFu;\n"
"    let dv   = select(f32(i32(csq) - 128) * (1.0 / 64.0), 1.0, csq == 0u);\n"
"    return clamp(0.5 + dv, 0.15, 1.0);\n"
"}\n"
"@compute @workgroup_size(64, 1, 1)\n"
"fn cs_nested_prep_reflux(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {\n"
"    let bdim_c = u32(ncfg[0] + 0.5);\n"
"    let n_ch   = u32(ncfg[2] + 0.5);\n"
"    let pcap_c = u32(ncfg[3] + 0.5);\n"
"    let rmask  = u32(ncfg[5] + 0.5);\n"
"    let cx0    = i32(ncfg[7]);\n"
"    let cx1    = i32(ncfg[8]);\n"
"    let cy0    = i32(ncfg[9]);\n"
"    let cy1    = i32(ncfg[10]);\n"
"    let cz0    = i32(ncfg[11]);\n"
"    let cz1    = i32(ncfg[12]);\n"
"    let h_c    = ncfg[16];\n"
"    let rx_dim = cx1 - cx0 + 2;\n"
"    let ry_dim = cy1 - cy0 + 2;\n"
"    let rz_dim = cz1 - cz0 + 2;\n"
"    let rxy    = u32(rx_dim * ry_dim);\n"
"    let r_vol  = u32(rx_dim * ry_dim * rz_dim);\n"
"    let stride = n_ch + 1u;\n"
"    let c      = wid.x;\n"
"    let tid    = lid.x;\n"
"    let has_ch = (c < n_ch) && (((rmask >> c) & 1u) != 0u);\n"
"    var my_dphi: f32 = 0.0;\n"
"    for (var r: u32 = tid; r < r_vol; r = r + 64u) {\n"
"        if (c < n_ch) {\n"
"            let k = r * n_ch + c;\n"
"            my_dphi = my_dphi + (rdf[k] - (mc0[k] - mc1[k]));\n"
"            seam_du[r * stride + 1u + c] = 0.0;\n"
"        }\n"
"        if (c == 0u) {\n"
"            let bc = prep_beta_ring(r, rx_dim, ry_dim, rxy, cx0, cx1, cy0, cy1, cz0, cz1, bdim_c, pcap_c);\n"
"            seam_du[r * stride + 0u] = select(0.0, 1.0, bc > 0.0);\n"
"        }\n"
"    }\n"
"    sm_a[tid] = my_dphi;\n"
"    workgroupBarrier();\n"
"    if (tid < 32u) { sm_a[tid] = sm_a[tid] + sm_a[tid + 32u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 16u) { sm_a[tid] = sm_a[tid] + sm_a[tid + 16u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 8u)  { sm_a[tid] = sm_a[tid] + sm_a[tid + 8u];  }\n"
"    workgroupBarrier();\n"
"    if (tid < 4u)  { sm_a[tid] = sm_a[tid] + sm_a[tid + 4u];  }\n"
"    workgroupBarrier();\n"
"    if (tid < 2u)  { sm_a[tid] = sm_a[tid] + sm_a[tid + 2u];  }\n"
"    workgroupBarrier();\n"
"    let dphi   = select(0.0, sm_a[0] + sm_a[1], has_ch);\n"
"    let act_ch = abs(dphi) > 1.0e-11;\n"
"    let sgn    = select(-1.0, 1.0, dphi >= 0.0);\n"
"    var my_beta: f32 = 0.0;\n"
"    var my_act:  f32 = 0.0;\n"
"    if (act_ch) {\n"
"        for (var r: u32 = tid; r < r_vol; r = r + 64u) {\n"
"            let bc = prep_beta_ring(r, rx_dim, ry_dim, rxy, cx0, cx1, cy0, cy1, cz0, cz1, bdim_c, pcap_c);\n"
"            if (bc > 0.0) {\n"
"                my_beta = my_beta + bc;\n"
"                let df = sgn * rdf[r * n_ch + c];\n"
"                if (df > 0.0) { my_act = my_act + df; }\n"
"            }\n"
"        }\n"
"    }\n"
"    sm_a[tid] = my_beta;\n"
"    sm_b[tid] = my_act;\n"
"    workgroupBarrier();\n"
"    if (tid < 32u) { sm_a[tid] = sm_a[tid] + sm_a[tid + 32u]; sm_b[tid] = sm_b[tid] + sm_b[tid + 32u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 16u) { sm_a[tid] = sm_a[tid] + sm_a[tid + 16u]; sm_b[tid] = sm_b[tid] + sm_b[tid + 16u]; }\n"
"    workgroupBarrier();\n"
"    if (tid < 8u)  { sm_a[tid] = sm_a[tid] + sm_a[tid + 8u];  sm_b[tid] = sm_b[tid] + sm_b[tid + 8u];  }\n"
"    workgroupBarrier();\n"
"    if (tid < 4u)  { sm_a[tid] = sm_a[tid] + sm_a[tid + 4u];  sm_b[tid] = sm_b[tid] + sm_b[tid + 4u];  }\n"
"    workgroupBarrier();\n"
"    if (tid < 2u)  { sm_a[tid] = sm_a[tid] + sm_a[tid + 2u];  sm_b[tid] = sm_b[tid] + sm_b[tid + 2u];  }\n"
"    workgroupBarrier();\n"
"    let beta_sum = sm_a[0] + sm_a[1];\n"
"    let act_sum  = sm_b[0] + sm_b[1];\n"
"    if (act_ch && beta_sum > 1.0e-9) {\n"
"        let use_act  = act_sum > 1.0e-11;\n"
"        let norm_inv = 1.0 / select(beta_sum, act_sum, use_act);\n"
"        let vol_c    = max(1.0e-18, h_c * h_c * h_c);\n"
"        for (var r: u32 = tid; r < r_vol; r = r + 64u) {\n"
"            let bc = prep_beta_ring(r, rx_dim, ry_dim, rxy, cx0, cx1, cy0, cy1, cz0, cz1, bdim_c, pcap_c);\n"
"            if (bc > 0.0) {\n"
"                let w = select(bc, max(0.0, sgn * rdf[r * n_ch + c]), use_act);\n"
"                if (w > 0.0) {\n"
"                    seam_du[r * stride + 1u + c] = (dphi * (w * norm_inv)) / (vol_c * max(1.0e-7, bc));\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

/* ============================================================================
 * Lifecycle & Single-Encoder Dispatch Layered on `CpdeAsyncSession`
 * ============================================================================ */

static void tmv_pde_release_nested_pair_bgs(TmvNestedGpuPair* np) {
    if (!np) return;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            if (np->bg_prolong[a][b])     { wgpuBindGroupRelease(np->bg_prolong[a][b]);     np->bg_prolong[a][b] = NULL; }
            if (np->bg_probe0_mc0[a][b])  { wgpuBindGroupRelease(np->bg_probe0_mc0[a][b]);  np->bg_probe0_mc0[a][b] = NULL; }
            if (np->bg_probe0_mc1[a][b])  { wgpuBindGroupRelease(np->bg_probe0_mc1[a][b]);  np->bg_probe0_mc1[a][b] = NULL; }
            if (np->bg_probe1_base[a][b]) { wgpuBindGroupRelease(np->bg_probe1_base[a][b]); np->bg_probe1_base[a][b] = NULL; }
            if (np->bg_probe1_cur[a][b])  { wgpuBindGroupRelease(np->bg_probe1_cur[a][b]);  np->bg_probe1_cur[a][b] = NULL; }
            if (np->bg_restrict[a][b])    { wgpuBindGroupRelease(np->bg_restrict[a][b]);    np->bg_restrict[a][b] = NULL; }
        }
        if (np->bg_reflux[a]) { wgpuBindGroupRelease(np->bg_reflux[a]); np->bg_reflux[a] = NULL; }
    }
    if (np->bg_prep_reflux) { wgpuBindGroupRelease(np->bg_prep_reflux); np->bg_prep_reflux = NULL; }
    if (np->bg_accum_clr)   { wgpuBindGroupRelease(np->bg_accum_clr);   np->bg_accum_clr = NULL; }
    if (np->bg_accum_add)   { wgpuBindGroupRelease(np->bg_accum_add);   np->bg_accum_add = NULL; }
    np->bound_c = -1;
    np->bound_f = -1;
}

static WGPUBindGroup tmv_pde_mk_bg_bufs(WGPUDevice dev, WGPUBindGroupLayout bgl, WGPUBuffer* bufs, uint64_t* sizes, uint32_t n) {
    WGPUBindGroupEntry e[8];
    memset(e, 0, sizeof(e));
    for (uint32_t i = 0u; i < n; i++) {
        e[i] = (WGPUBindGroupEntry){ .binding = i, .buffer = bufs[i], .offset = 0ull, .size = sizes ? sizes[i] : WGPU_WHOLE_SIZE };
    }
    WGPUBindGroupDescriptor bgd = { .layout = bgl, .entryCount = n, .entries = e };
    return wgpuDeviceCreateBindGroup(dev, &bgd);
}

static int tmv_pde_ensure_nested_pair_bgs(WGPUDevice dev, TmvPdeGpuBank* bk, int p_idx, int c_slot, int f_slot) {
    if (!dev || !bk || p_idx < 0 || p_idx >= TMV_PDE_MAX_NESTED_PAIRS ||
        c_slot < 0 || c_slot >= TMV_PDE_MAX_ATMOS_SLOTS ||
        f_slot < 0 || f_slot >= TMV_PDE_MAX_ATMOS_SLOTS || c_slot == f_slot) return 0;
    TmvNestedGpuPair* np = &bk->nested_pairs[p_idx];
    if (np->bound_c == c_slot && np->bound_f == f_slot && np->bg_prolong[0][0]) return 1;

    tmv_pde_release_nested_pair_bgs(np);
    TmvAtmosGpuSess* ac = &bk->atmos[c_slot];
    TmvAtmosGpuSess* af = &bk->atmos[f_slot];
    WGPUBuffer cbufs[2] = { ac->core.b_pa, ac->core.b_pb };
    WGPUBuffer fbufs[2] = { af->core.b_pa, af->core.b_pb };

    for (int pc = 0; pc < 2; pc++) {
        for (int pf = 0; pf < 2; pf++) {
            WGPUBuffer b_pro[5] = { np->b_ncfg_prolong, ac->core.b_nav, cbufs[pc], af->core.b_nav, fbufs[pf] };
            np->bg_prolong[pc][pf] = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested5, b_pro, NULL, 5u);

            WGPUBuffer b_res[5] = { np->b_ncfg_restrict, af->core.b_nav, fbufs[pf], ac->core.b_nav, cbufs[pc] };
            np->bg_restrict[pf][pc] = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested5, b_res, NULL, 5u);

            WGPUBuffer b_mc0[6] = { np->b_ncfg_probe0, ac->core.b_nav, cbufs[pc], af->core.b_nav, fbufs[pf], np->b_mc0 };
            np->bg_probe0_mc0[pc][pf] = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested6, b_mc0, NULL, 6u);

            WGPUBuffer b_mc1[6] = { np->b_ncfg_probe0, ac->core.b_nav, cbufs[pc], af->core.b_nav, fbufs[pf], bk->b_seam_mc1 };
            np->bg_probe0_mc1[pc][pf] = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested6, b_mc1, NULL, 6u);

            WGPUBuffer b_rb[6] = { np->b_ncfg_probe1, ac->core.b_nav, cbufs[pc], af->core.b_nav, fbufs[pf], bk->b_seam_rbase };
            np->bg_probe1_base[pc][pf] = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested6, b_rb, NULL, 6u);

            WGPUBuffer b_rc[6] = { np->b_ncfg_probe1, ac->core.b_nav, cbufs[pc], af->core.b_nav, fbufs[pf], bk->b_seam_rcur };
            np->bg_probe1_cur[pc][pf] = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested6, b_rc, NULL, 6u);

            if (!np->bg_prolong[pc][pf] || !np->bg_restrict[pf][pc] ||
                !np->bg_probe0_mc0[pc][pf] || !np->bg_probe0_mc1[pc][pf] ||
                !np->bg_probe1_base[pc][pf] || !np->bg_probe1_cur[pc][pf]) {
                tmv_pde_release_nested_pair_bgs(np);
                return 0;
            }
        }
        WGPUBuffer b_ref[4] = { np->b_ncfg_reflux, ac->core.b_nav, bk->b_seam_du, cbufs[pc] };
        np->bg_reflux[pc] = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested4, b_ref, NULL, 4u);
        if (!np->bg_reflux[pc]) { tmv_pde_release_nested_pair_bgs(np); return 0; }
    }

    WGPUBuffer b_prp[6] = { np->b_ncfg_prep, ac->core.b_nav, np->b_mc0, bk->b_seam_mc1, np->b_rdf, bk->b_seam_du };
    np->bg_prep_reflux = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested6, b_prp, NULL, 6u);

    uint64_t acc_sz[4] = { 16ull, WGPU_WHOLE_SIZE, WGPU_WHOLE_SIZE, WGPU_WHOLE_SIZE };
    WGPUBuffer b_ac0[4] = { np->b_accum_clr, bk->b_seam_rbase, bk->b_seam_rcur, np->b_rdf };
    WGPUBuffer b_ac1[4] = { np->b_accum_add, bk->b_seam_rbase, bk->b_seam_rcur, np->b_rdf };
    np->bg_accum_clr = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested_accum, b_ac0, acc_sz, 4u);
    np->bg_accum_add = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested_accum, b_ac1, acc_sz, 4u);

    if (!np->bg_prep_reflux || !np->bg_accum_clr || !np->bg_accum_add) {
        tmv_pde_release_nested_pair_bgs(np);
        return 0;
    }
    np->bound_c = c_slot;
    np->bound_f = f_slot;
    return 1;
}

static void tmv_pde_destroy_bank_impl(WGPUContext* ctx, TmvPdeGpuBank* bk) {
    if (!bk) return;
    cpde_async_stage_destroy(ctx, &bk->acou_red_stg);
    if (bk->bg_acou_red_fin) wgpuBindGroupRelease(bk->bg_acou_red_fin);
    if (bk->bg_acou_red_b)   wgpuBindGroupRelease(bk->bg_acou_red_b);
    if (bk->bg_acou_red_a)   wgpuBindGroupRelease(bk->bg_acou_red_a);
    if (bk->b_acou_red_meta) wgpuBufferRelease(bk->b_acou_red_meta);
    if (bk->b_acou_red_cfg)  wgpuBufferRelease(bk->b_acou_red_cfg);

    if (bk->bg_red_fin) wgpuBindGroupRelease(bk->bg_red_fin);
    if (bk->b_red_stg)  wgpuBufferRelease(bk->b_red_stg);
    if (bk->b_red_meta) wgpuBufferRelease(bk->b_red_meta);
    if (bk->b_red_cfg)  wgpuBufferRelease(bk->b_red_cfg);

    for (int p = 0; p < TMV_PDE_MAX_NESTED_PAIRS; p++) {
        TmvNestedGpuPair* np = &bk->nested_pairs[p];
        tmv_pde_release_nested_pair_bgs(np);
        if (np->b_ncfg_prolong)  wgpuBufferRelease(np->b_ncfg_prolong);
        if (np->b_ncfg_probe0)   wgpuBufferRelease(np->b_ncfg_probe0);
        if (np->b_ncfg_probe1)   wgpuBufferRelease(np->b_ncfg_probe1);
        if (np->b_ncfg_restrict) wgpuBufferRelease(np->b_ncfg_restrict);
        if (np->b_ncfg_prep)     wgpuBufferRelease(np->b_ncfg_prep);
        if (np->b_ncfg_reflux)   wgpuBufferRelease(np->b_ncfg_reflux);
        if (np->b_accum_clr)     wgpuBufferRelease(np->b_accum_clr);
        if (np->b_accum_add)     wgpuBufferRelease(np->b_accum_add);
        if (np->b_mc0)           wgpuBufferRelease(np->b_mc0);
        if (np->b_rdf)           wgpuBufferRelease(np->b_rdf);
    }
    if (bk->b_seam_du)    wgpuBufferRelease(bk->b_seam_du);
    if (bk->b_seam_rcur)  wgpuBufferRelease(bk->b_seam_rcur);
    if (bk->b_seam_rbase) wgpuBufferRelease(bk->b_seam_rbase);
    if (bk->b_seam_mc1)   wgpuBufferRelease(bk->b_seam_mc1);

    cpde_async_session_destroy(ctx, &bk->acou);

    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if (as->bg_post_a)  wgpuBindGroupRelease(as->bg_post_a);
        if (as->bg_post_b)  wgpuBindGroupRelease(as->bg_post_b);
        if (as->bg_arc)     wgpuBindGroupRelease(as->bg_arc);
        if (as->bg_pack_a)  wgpuBindGroupRelease(as->bg_pack_a);
        if (as->bg_pack_b)  wgpuBindGroupRelease(as->bg_pack_b);
        if (as->b_dyn_own)  wgpuBufferRelease(as->b_dyn_own);
        if (as->b_arc)      wgpuBufferRelease(as->b_arc);
        if (as->b_rpids)    wgpuBufferRelease(as->b_rpids);
        if (as->b_post_uni) wgpuBufferRelease(as->b_post_uni);
        if (as->b_post_out) wgpuBufferRelease(as->b_post_out);
        if (as->b_compact)  wgpuBufferRelease(as->b_compact);
        if (as->b_arc_uni)  wgpuBufferRelease(as->b_arc_uni);
        if (as->b_pack_uni) wgpuBufferRelease(as->b_pack_uni);
        cpde_async_stage_destroy(ctx, &as->stg);
        cpde_async_session_destroy(ctx, &as->core);
    }

    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
        cpde_async_session_destroy(ctx, &bk->solid[i]);
    }

    cpde_gather_pipeline_destroy(&bk->gather);
    if (bk->p_red_final)       wgpuComputePipelineRelease(bk->p_red_final);
    if (bk->pl_red_final)      wgpuPipelineLayoutRelease(bk->pl_red_final);
    if (bk->bgl_red_final)     wgpuBindGroupLayoutRelease(bk->bgl_red_final);
    if (bk->p_red_brick_f16)   wgpuComputePipelineRelease(bk->p_red_brick_f16);
    if (bk->p_red_brick_f32)   wgpuComputePipelineRelease(bk->p_red_brick_f32);
    if (bk->p_nested_reflux)   wgpuComputePipelineRelease(bk->p_nested_reflux);
    if (bk->pl_nested4)        wgpuPipelineLayoutRelease(bk->pl_nested4);
    if (bk->bgl_nested4)       wgpuBindGroupLayoutRelease(bk->bgl_nested4);
    if (bk->p_nested_accum)    wgpuComputePipelineRelease(bk->p_nested_accum);
    if (bk->pl_nested_accum)   wgpuPipelineLayoutRelease(bk->pl_nested_accum);
    if (bk->bgl_nested_accum)  wgpuBindGroupLayoutRelease(bk->bgl_nested_accum);
    if (bk->p_nested_prep)     wgpuComputePipelineRelease(bk->p_nested_prep);
    if (bk->p_nested_probe)    wgpuComputePipelineRelease(bk->p_nested_probe);
    if (bk->pl_nested6)        wgpuPipelineLayoutRelease(bk->pl_nested6);
    if (bk->bgl_nested6)       wgpuBindGroupLayoutRelease(bk->bgl_nested6);
    if (bk->p_nested_restrict) wgpuComputePipelineRelease(bk->p_nested_restrict);
    if (bk->p_nested_prolong)  wgpuComputePipelineRelease(bk->p_nested_prolong);
    if (bk->pl_nested5)        wgpuPipelineLayoutRelease(bk->pl_nested5);
    if (bk->bgl_nested5)       wgpuBindGroupLayoutRelease(bk->bgl_nested5);

    if (bk->p_atmos_pack) wgpuComputePipelineRelease(bk->p_atmos_pack);
    if (bk->pl_pack)      wgpuPipelineLayoutRelease(bk->pl_pack);
    if (bk->bgl_pack)     wgpuBindGroupLayoutRelease(bk->bgl_pack);
    if (bk->p_atmos_arc)  wgpuComputePipelineRelease(bk->p_atmos_arc);
    if (bk->pl_arc)       wgpuPipelineLayoutRelease(bk->pl_arc);
    if (bk->bgl_arc)      wgpuBindGroupLayoutRelease(bk->bgl_arc);
    if (bk->p_atmos_post) wgpuComputePipelineRelease(bk->p_atmos_post);
    if (bk->pl_post)      wgpuPipelineLayoutRelease(bk->pl_post);
    if (bk->bgl_post)     wgpuBindGroupLayoutRelease(bk->bgl_post);
    if (bk->p_solid_copy) wgpuComputePipelineRelease(bk->p_solid_copy);
    if (bk->p_solid)      wgpuComputePipelineRelease(bk->p_solid);
    if (bk->p_atmos)      wgpuComputePipelineRelease(bk->p_atmos);
    if (bk->p_acou)       wgpuComputePipelineRelease(bk->p_acou);
    memset(bk, 0, sizeof(*bk));
}

static int tmv_pde_init_bank_impl(
    WGPUContext* ctx, WGPUBuffer pool_hdr_buf, WGPUBuffer pool_cell_buf, TmvPdeGpuBank* bk,
    const char* acou_wgsl, const char* atmos_wgsl, const char* solid_wgsl, const char* solid_copy_wgsl,
    const char* nested_prolong_wgsl, const char* nested_restrict_wgsl,
    const char* nested_probe_wgsl, const char* nested_reflux_wgsl,
    const char* red_brick_f32_wgsl, const char* red_brick_f16_wgsl, const char* red_final_wgsl
) {
    if (!ctx || !ctx->device || !pool_hdr_buf || !pool_cell_buf || !bk ||
        !nested_prolong_wgsl || !nested_restrict_wgsl || !nested_probe_wgsl || !nested_reflux_wgsl ||
        !red_brick_f32_wgsl || !red_brick_f16_wgsl || !red_final_wgsl) return 0;
    memset(bk, 0, sizeof(*bk));
    for (int p = 0; p < TMV_PDE_MAX_NESTED_PAIRS; p++) {
        bk->nested_pairs[p].bound_c = -1;
        bk->nested_pairs[p].bound_f = -1;
    }
    WGPUDevice dev = ctx->device;

    bk->p_acou       = wgpu_create_compute_pipeline(ctx, acou_wgsl,       "cs_main");
    bk->p_atmos      = wgpu_create_compute_pipeline(ctx, atmos_wgsl,      "cs_main");
    bk->p_solid      = wgpu_create_compute_pipeline(ctx, solid_wgsl,      "cs_main");
    bk->p_solid_copy = wgpu_create_compute_pipeline(ctx, solid_copy_wgsl, "cs_main");
    if (!bk->p_acou || !bk->p_atmos || !bk->p_solid || !bk->p_solid_copy) {
        tmv_pde_destroy_bank_impl(ctx, bk);
        return 0;
    }
    if (!cpde_gather_pipeline_init(&bk->gather, dev)) {
        tmv_pde_destroy_bank_impl(ctx, bk);
        return 0;
    }

    /* 1. Explicit layout for `cs_atmos_post` (1 Uniform + 2 ReadOnlyStorage + 4 Storage = 6 <= 8 storage buffers!) */
    {
        WGPUBindGroupLayoutEntry e[7];
        memset(e, 0, sizeof(e));
        e[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 32 } };
        e[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        e[4] = (WGPUBindGroupLayoutEntry){ .binding = 4, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        e[5] = (WGPUBindGroupLayoutEntry){ .binding = 5, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        e[6] = (WGPUBindGroupLayoutEntry){ .binding = 6, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 7, .entries = e };
        bk->bgl_post = wgpuDeviceCreateBindGroupLayout(dev, &bgld);
        WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &bk->bgl_post };
        bk->pl_post = wgpuDeviceCreatePipelineLayout(dev, &pld);
        bk->p_atmos_post = cpde_compile_pipe(dev, bk->pl_post, k_tmv_atmos_post_wgsl, "cs_atmos_post");
        if (!bk->p_atmos_post) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }

    /* 2. Explicit layout for `cs_atmos_arc_decay` (1 Uniform + 1 Storage) */
    {
        WGPUBindGroupLayoutEntry e[2];
        memset(e, 0, sizeof(e));
        e[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 16 } };
        e[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 2, .entries = e };
        bk->bgl_arc = wgpuDeviceCreateBindGroupLayout(dev, &bgld);
        WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &bk->bgl_arc };
        bk->pl_arc = wgpuDeviceCreatePipelineLayout(dev, &pld);
        bk->p_atmos_arc = cpde_compile_pipe(dev, bk->pl_arc, k_tmv_atmos_arc_decay_wgsl, "cs_atmos_arc_decay");
        if (!bk->p_atmos_arc) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }

    /* 3. Explicit layout for `cs_atmos_pack` (1 Uniform + 5 ReadOnlyStorage + 2 Storage `pool_hdr_buf`/`pool_cell_buf` = 8!) */
    {
        WGPUBindGroupLayoutEntry e[8];
        memset(e, 0, sizeof(e));
        e[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 16 } };
        e[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[4] = (WGPUBindGroupLayoutEntry){ .binding = 4, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[5] = (WGPUBindGroupLayoutEntry){ .binding = 5, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        e[6] = (WGPUBindGroupLayoutEntry){ .binding = 6, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        e[7] = (WGPUBindGroupLayoutEntry){ .binding = 7, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 8, .entries = e };
        bk->bgl_pack = wgpuDeviceCreateBindGroupLayout(dev, &bgld);
        WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &bk->bgl_pack };
        bk->pl_pack = wgpuDeviceCreatePipelineLayout(dev, &pld);
        bk->p_atmos_pack = cpde_compile_pipe(dev, bk->pl_pack, k_tmv_atmos_pack_wgsl, "cs_atmos_pack");
        if (!bk->p_atmos_pack) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }

    /* 4. Allocate Acoustic `64^3` `:f16 :rk2` Session via `carp-pde` */
    if (!cpde_async_session_init(&bk->acou, ctx, bk->p_acou, NULL, NULL,
                                 TMV_ACOU_BDIM, TMV_ACOU_PCAP, 2u, 3u, 1, 2, 0)) {
        tmv_pde_destroy_bank_impl(ctx, bk);
        return 0;
    }

    WGPUBufferUsage su = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    WGPUBufferUsage uu = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;

    /* 5. Allocate `8` Atmos `32^3` `11-ch :f32` Sessions + unified `RingPool` `cs_atmos_pack` couplers */
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if (!cpde_async_session_init(&as->core, ctx, bk->p_atmos, NULL, NULL,
                                     TMV_ATMOS_BDIM, TMV_ATMOS_PCAP, TMV_ATMOS_NCH, 8u, 0, 1, 0)) {
            tmv_pde_destroy_bank_impl(ctx, bk);
            return 0;
        }
        as->b_dyn_own  = cpde_make_buf(dev, 32768ull,                             su);
        as->b_arc      = cpde_make_buf(dev, 32768ull * 4ull,                      su);
        as->b_rpids    = cpde_make_buf(dev, 512ull * 4ull,                        su);
        as->b_post_uni = cpde_make_buf(dev, 32ull,                                uu);
        as->b_post_out = cpde_make_buf(dev, (uint64_t)TMV_ATMOS_POST_U32 * 4ull,  su);
        as->b_compact  = cpde_make_buf(dev, (uint64_t)TMV_ATMOS_FIELD_F32 * 4ull, su);
        as->b_arc_uni  = cpde_make_buf(dev, 16ull,                                uu);
        as->b_pack_uni = cpde_make_buf(dev, 16ull,                                uu);

        uint64_t cap_b = (uint64_t)TMV_ATMOS_PCAP * 8ull +
                         (uint64_t)TMV_ATMOS_POST_U32 * 4ull +
                         (uint64_t)TMV_ATMOS_FIELD_F32 * 4ull;
        if (!cpde_async_stage_init(&as->stg, dev, cap_b, TMV_ATMOS_PCAP)) {
            tmv_pde_destroy_bank_impl(ctx, bk);
            return 0;
        }

        WGPUBindGroupEntry pe[7];
        memset(pe, 0, sizeof(pe));
        pe[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = as->b_post_uni, .offset = 0, .size = 32ull };
        pe[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = as->core.b_nav, .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = as->b_dyn_own,  .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = as->core.b_pa,  .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = as->b_post_out, .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[5] = (WGPUBindGroupEntry){ .binding = 5, .buffer = as->b_compact,  .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[6] = (WGPUBindGroupEntry){ .binding = 6, .buffer = as->core.b_pb,  .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor pbgd = { .layout = bk->bgl_post, .entryCount = 7, .entries = pe };
        as->bg_post_a = wgpuDeviceCreateBindGroup(dev, &pbgd);
        pe[3].buffer  = as->core.b_pb;
        pe[6].buffer  = as->core.b_pa;
        as->bg_post_b = wgpuDeviceCreateBindGroup(dev, &pbgd);

        WGPUBindGroupEntry ae[2];
        memset(ae, 0, sizeof(ae));
        ae[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = as->b_arc_uni, .offset = 0, .size = 16ull };
        ae[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = as->b_arc,     .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor abgd = { .layout = bk->bgl_arc, .entryCount = 2, .entries = ae };
        as->bg_arc = wgpuDeviceCreateBindGroup(dev, &abgd);

        WGPUBindGroupEntry ke[8];
        memset(ke, 0, sizeof(ke));
        ke[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = as->b_pack_uni,    .offset = 0, .size = 16ull };
        ke[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = as->core.b_nav,    .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = as->core.b_pa,     .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = as->b_arc,         .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = as->b_rpids,       .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[5] = (WGPUBindGroupEntry){ .binding = 5, .buffer = pool_hdr_buf,      .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[6] = (WGPUBindGroupEntry){ .binding = 6, .buffer = pool_cell_buf,     .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[7] = (WGPUBindGroupEntry){ .binding = 7, .buffer = as->core.b_cfg[0], .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor kbgd = { .layout = bk->bgl_pack, .entryCount = 8, .entries = ke };
        as->bg_pack_a = wgpuDeviceCreateBindGroup(dev, &kbgd);
        ke[2].buffer  = as->core.b_pb;
        as->bg_pack_b = wgpuDeviceCreateBindGroup(dev, &kbgd);

        if (!as->bg_post_a || !as->bg_post_b || !as->bg_arc || !as->bg_pack_a || !as->bg_pack_b) {
            tmv_pde_destroy_bank_impl(ctx, bk);
            return 0;
        }
    }

    /* 6. Allocate `6` Solid `32^3` `:f16 :rk3` Sessions via `carp-pde` */
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
        if (!cpde_async_session_init(&bk->solid[i], ctx, bk->p_solid, bk->p_solid_copy, &bk->gather,
                                     TMV_SOLID_BDIM, TMV_SOLID_PCAP, 8u, 8u, 1, 3, 1)) {
            tmv_pde_destroy_bank_impl(ctx, bk);
            return 0;
        }
    }

    /* 7. Compile `carp-pde` 2-Way Nested Berger-Colella Seam & 24-Byte Parallel Observable Reduction Pipelines (all <= 6 storage buffers!) */
    {
        WGPUBindGroupLayoutEntry e5[5];
        memset(e5, 0, sizeof(e5));
        for (uint32_t k = 0u; k < 4u; k++) {
            e5[k] = (WGPUBindGroupLayoutEntry){ .binding = k, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        }
        e5[4] = (WGPUBindGroupLayoutEntry){ .binding = 4u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor d5 = { .entryCount = 5u, .entries = e5 };
        bk->bgl_nested5 = wgpuDeviceCreateBindGroupLayout(dev, &d5);
        WGPUPipelineLayoutDescriptor pl5 = { .bindGroupLayoutCount = 1u, .bindGroupLayouts = &bk->bgl_nested5 };
        bk->pl_nested5 = wgpuDeviceCreatePipelineLayout(dev, &pl5);
        bk->p_nested_prolong  = cpde_compile_pipe(dev, bk->pl_nested5, nested_prolong_wgsl,  "cs_main");
        bk->p_nested_restrict = cpde_compile_pipe(dev, bk->pl_nested5, nested_restrict_wgsl, "cs_main");
        if (!bk->p_nested_prolong || !bk->p_nested_restrict) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }
    {
        WGPUBindGroupLayoutEntry e6[6];
        memset(e6, 0, sizeof(e6));
        for (uint32_t k = 0u; k < 5u; k++) {
            e6[k] = (WGPUBindGroupLayoutEntry){ .binding = k, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        }
        e6[5] = (WGPUBindGroupLayoutEntry){ .binding = 5u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor d6 = { .entryCount = 6u, .entries = e6 };
        bk->bgl_nested6 = wgpuDeviceCreateBindGroupLayout(dev, &d6);
        WGPUPipelineLayoutDescriptor pl6 = { .bindGroupLayoutCount = 1u, .bindGroupLayouts = &bk->bgl_nested6 };
        bk->pl_nested6 = wgpuDeviceCreatePipelineLayout(dev, &pl6);
        bk->p_nested_probe = cpde_compile_pipe(dev, bk->pl_nested6, nested_probe_wgsl,           "cs_main");
        bk->p_nested_prep  = cpde_compile_pipe(dev, bk->pl_nested6, k_tmv_nested_prep_reflux_wgsl, "cs_nested_prep_reflux");
        if (!bk->p_nested_probe || !bk->p_nested_prep) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }
    {
        WGPUBindGroupLayoutEntry ea[4];
        memset(ea, 0, sizeof(ea));
        ea[0] = (WGPUBindGroupLayoutEntry){ .binding = 0u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 16 } };
        ea[1] = (WGPUBindGroupLayoutEntry){ .binding = 1u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        ea[2] = (WGPUBindGroupLayoutEntry){ .binding = 2u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        ea[3] = (WGPUBindGroupLayoutEntry){ .binding = 3u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor da = { .entryCount = 4u, .entries = ea };
        bk->bgl_nested_accum = wgpuDeviceCreateBindGroupLayout(dev, &da);
        WGPUPipelineLayoutDescriptor pla = { .bindGroupLayoutCount = 1u, .bindGroupLayouts = &bk->bgl_nested_accum };
        bk->pl_nested_accum = wgpuDeviceCreatePipelineLayout(dev, &pla);
        bk->p_nested_accum  = cpde_compile_pipe(dev, bk->pl_nested_accum, k_tmv_nested_accum_rdf_wgsl, "cs_nested_accum_rdf");
        if (!bk->p_nested_accum) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }
    {
        WGPUBindGroupLayoutEntry e4[4];
        memset(e4, 0, sizeof(e4));
        for (uint32_t k = 0u; k < 3u; k++) {
            e4[k] = (WGPUBindGroupLayoutEntry){ .binding = k, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        }
        e4[3] = (WGPUBindGroupLayoutEntry){ .binding = 3u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor d4 = { .entryCount = 4u, .entries = e4 };
        bk->bgl_nested4 = wgpuDeviceCreateBindGroupLayout(dev, &d4);
        WGPUPipelineLayoutDescriptor pl4 = { .bindGroupLayoutCount = 1u, .bindGroupLayouts = &bk->bgl_nested4 };
        bk->pl_nested4 = wgpuDeviceCreatePipelineLayout(dev, &pl4);
        bk->p_nested_reflux = cpde_compile_pipe(dev, bk->pl_nested4, nested_reflux_wgsl, "cs_main");
        bk->p_red_brick_f32 = cpde_compile_pipe(dev, bk->pl_nested4, red_brick_f32_wgsl, "cs_main");
        bk->p_red_brick_f16 = cpde_compile_pipe(dev, bk->pl_nested4, red_brick_f16_wgsl, "cs_main");
        if (!bk->p_nested_reflux || !bk->p_red_brick_f32 || !bk->p_red_brick_f16) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }
    {
        WGPUBindGroupLayoutEntry e2[2];
        memset(e2, 0, sizeof(e2));
        e2[0] = (WGPUBindGroupLayoutEntry){ .binding = 0u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e2[1] = (WGPUBindGroupLayoutEntry){ .binding = 1u, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor d2 = { .entryCount = 2u, .entries = e2 };
        bk->bgl_red_final = wgpuDeviceCreateBindGroupLayout(dev, &d2);
        WGPUPipelineLayoutDescriptor pl2 = { .bindGroupLayoutCount = 1u, .bindGroupLayouts = &bk->bgl_red_final };
        bk->pl_red_final = wgpuDeviceCreatePipelineLayout(dev, &pl2);
        bk->p_red_final  = cpde_compile_pipe(dev, bk->pl_red_final, red_final_wgsl, "cs_main");
        if (!bk->p_red_final) { tmv_pde_destroy_bank_impl(ctx, bk); return 0; }
    }

    /* 8. Allocate VRAM Seam Buffers & 24-Byte Parallel Observable Reduction Buffers */
    {
        uint64_t rbytes = (uint64_t)TMV_SEAM_MAX_RVOL * (uint64_t)TMV_ATMOS_NCH * 4ull;
        uint64_t dbytes = (uint64_t)TMV_SEAM_MAX_RVOL * (uint64_t)(TMV_ATMOS_NCH + 1u) * 4ull;
        uint64_t cbytes = (uint64_t)(32u + 64u * TMV_ATMOS_NCH) * 4ull;
        bk->b_seam_mc1   = cpde_make_buf(dev, rbytes, su);
        bk->b_seam_rbase = cpde_make_buf(dev, rbytes, su);
        bk->b_seam_rcur  = cpde_make_buf(dev, rbytes, su);
        bk->b_seam_du    = cpde_make_buf(dev, dbytes, su);
        if (!bk->b_seam_mc1 || !bk->b_seam_rbase || !bk->b_seam_rcur || !bk->b_seam_du) {
            tmv_pde_destroy_bank_impl(ctx, bk);
            return 0;
        }
        for (int p = 0; p < TMV_PDE_MAX_NESTED_PAIRS; p++) {
            TmvNestedGpuPair* np = &bk->nested_pairs[p];
            np->b_ncfg_prolong  = cpde_make_buf(dev, cbytes, su);
            np->b_ncfg_probe0   = cpde_make_buf(dev, cbytes, su);
            np->b_ncfg_probe1   = cpde_make_buf(dev, cbytes, su);
            np->b_ncfg_restrict = cpde_make_buf(dev, cbytes, su);
            np->b_ncfg_prep     = cpde_make_buf(dev, 32ull * 4ull, su);
            np->b_ncfg_reflux   = cpde_make_buf(dev, 32ull * 4ull, su);
            np->b_accum_clr     = cpde_make_buf(dev, 16ull, uu);
            np->b_accum_add     = cpde_make_buf(dev, 16ull, uu);
            np->b_mc0           = cpde_make_buf(dev, rbytes, su);
            np->b_rdf           = cpde_make_buf(dev, rbytes, su);
            if (!np->b_ncfg_prolong || !np->b_ncfg_probe0 || !np->b_ncfg_probe1 || !np->b_ncfg_restrict ||
                !np->b_ncfg_prep || !np->b_ncfg_reflux || !np->b_accum_clr || !np->b_accum_add ||
                !np->b_mc0 || !np->b_rdf) {
                tmv_pde_destroy_bank_impl(ctx, bk);
                return 0;
            }
        }

        uint64_t rmeta_bytes = (uint64_t)(6u + TMV_ACOU_PCAP * 6u) * 4ull;
        bk->b_acou_red_cfg  = cpde_make_buf(dev, 32ull * 4ull, su);
        bk->b_acou_red_meta = cpde_make_buf(dev, rmeta_bytes,  su);
        bk->b_red_cfg       = cpde_make_buf(dev, 32ull * 4ull, su);
        bk->b_red_meta      = cpde_make_buf(dev, rmeta_bytes,  su);
        bk->b_red_stg       = cpde_make_buf(dev, 24ull, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
        if (!bk->b_acou_red_cfg || !bk->b_acou_red_meta || !bk->b_red_cfg || !bk->b_red_meta || !bk->b_red_stg ||
            !cpde_async_stage_init(&bk->acou_red_stg, dev, 24ull, 1u)) {
            tmv_pde_destroy_bank_impl(ctx, bk);
            return 0;
        }
        WGPUBuffer ba[4] = { bk->b_acou_red_cfg, bk->acou.b_nav, bk->acou.b_pa, bk->b_acou_red_meta };
        WGPUBuffer bb[4] = { bk->b_acou_red_cfg, bk->acou.b_nav, bk->acou.b_pb, bk->b_acou_red_meta };
        WGPUBuffer bf[2] = { bk->b_acou_red_cfg, bk->b_acou_red_meta };
        WGPUBuffer qf[2] = { bk->b_red_cfg, bk->b_red_meta };
        bk->bg_acou_red_a   = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested4,   ba, NULL, 4u);
        bk->bg_acou_red_b   = tmv_pde_mk_bg_bufs(dev, bk->bgl_nested4,   bb, NULL, 4u);
        bk->bg_acou_red_fin = tmv_pde_mk_bg_bufs(dev, bk->bgl_red_final, bf, NULL, 2u);
        bk->bg_red_fin      = tmv_pde_mk_bg_bufs(dev, bk->bgl_red_final, qf, NULL, 2u);
        if (!bk->bg_acou_red_a || !bk->bg_acou_red_b || !bk->bg_acou_red_fin || !bk->bg_red_fin) {
            tmv_pde_destroy_bank_impl(ctx, bk);
            return 0;
        }
    }

    bk->ready = 1;
    return 1;
}

static int tmv_pde_queue_nested_pair_impl(
    WGPUContext* ctx, TmvPdeGpuBank* bk,
    int c_slot, int f_slot, int k_macro, const int* box6,
    double ox_c, double oy_c, double oz_c, double h_c,
    double ox_f, double oy_f, double oz_f, double h_f,
    const float* fold_pal_c, const float* fold_pal_f
) {
    if (!ctx || !ctx->device || !ctx->queue || !bk || !bk->ready || !box6 ||
        bk->n_queued_nested >= TMV_PDE_MAX_NESTED_PAIRS ||
        c_slot < 0 || c_slot >= TMV_PDE_MAX_ATMOS_SLOTS ||
        f_slot < 0 || f_slot >= TMV_PDE_MAX_ATMOS_SLOTS || c_slot == f_slot) return 0;

    int cx0 = box6[0], cx1 = box6[1], cy0 = box6[2], cy1 = box6[3], cz0 = box6[4], cz1 = box6[5];
    int rx = cx1 - cx0 + 2, ry = cy1 - cy0 + 2, rz = cz1 - cz0 + 2;
    if (rx <= 2 || ry <= 2 || rz <= 2) return 0;
    uint32_t r_vol = (uint32_t)(rx * ry * rz);
    if (r_vol == 0u || r_vol > TMV_SEAM_MAX_RVOL) return 0;

    TmvAtmosGpuSess* ac = &bk->atmos[c_slot];
    TmvAtmosGpuSess* af = &bk->atmos[f_slot];
    if (ac->core.queued_na <= 0 || af->core.queued_na <= 0 || af->core.queued_steps <= 0 ||
        ac->is_nested_child || af->is_nested_child) return 0;
    for (int e = 0; e < bk->n_queued_nested; e++) {
        if (bk->nested_pairs[e].queued &&
            (bk->nested_pairs[e].c_slot == c_slot || bk->nested_pairs[e].f_slot == c_slot ||
             bk->nested_pairs[e].c_slot == f_slot || bk->nested_pairs[e].f_slot == f_slot)) {
            return 0;
        }
    }

    int p_idx = bk->n_queued_nested;
    if (!tmv_pde_ensure_nested_pair_bgs(ctx->device, bk, p_idx, c_slot, f_slot)) return 0;

    TmvNestedGpuPair* np = &bk->nested_pairs[p_idx];
    WGPUQueue q = ctx->queue;
    float ncfg[32 + 64 * TMV_ATMOS_NCH];
    const uint64_t full_bytes = (uint64_t)sizeof(ncfg);
    const float dox_fc = (float)(ox_f - ox_c), doy_fc = (float)(oy_f - oy_c), doz_fc = (float)(oz_f - oz_c);
    const float dox_cf = (float)(ox_c - ox_f), doy_cf = (float)(oy_c - oy_f), doz_cf = (float)(oz_c - oz_f);
    const float hc_f   = (float)h_c, hf_f = (float)h_f;
    const float inv_hc = 1.0f / fmaxf(1.0e-18f, hc_f);
    const float inv_hf = 1.0f / fmaxf(1.0e-18f, hf_f);

    /* 1. Prolongation `ncfg` (`collar_vox = 2`, `all 12 channels`) */
    memset(ncfg, 0, sizeof(ncfg));
    ncfg[0]  = (float)TMV_ATMOS_BDIM;
    ncfg[1]  = (float)TMV_ATMOS_BDIM;
    ncfg[2]  = (float)TMV_ATMOS_NCH;
    ncfg[3]  = 2.0f;
    ncfg[6]  = 2.0f;
    ncfg[7]  = -1.0f;
    ncfg[8]  = 0.0f;
    ncfg[10] = dox_fc; ncfg[11] = doy_fc; ncfg[12] = doz_fc;
    ncfg[13] = inv_hc; ncfg[14] = hf_f;
    ncfg[20] = -1.0f;  ncfg[21] = 0.0f;
    ncfg[22] = (float)TMV_ATMOS_NCH;
    ncfg[23] = (float)TMV_ATMOS_NCH;
    if (fold_pal_c) memcpy(&ncfg[32], fold_pal_c, 64u * TMV_ATMOS_NCH * sizeof(float));
    wgpuQueueWriteBuffer(q, np->b_ncfg_prolong, 0ull, ncfg, full_bytes);

    /* 2. Ring Probe `mode = 0` (coarse core mass `mc0` / `mc1`) & `mode = 1` (fine collar + ring `rbase` / `rcur`) */
    memset(ncfg, 0, sizeof(ncfg));
    ncfg[0]  = (float)TMV_ATMOS_BDIM;
    ncfg[1]  = (float)TMV_ATMOS_BDIM;
    ncfg[2]  = (float)TMV_ATMOS_NCH;
    ncfg[3]  = (float)TMV_ATMOS_PCAP;
    ncfg[4]  = (float)TMV_ATMOS_PCAP;
    ncfg[5]  = 0.0f;
    ncfg[6]  = 2.0f;
    ncfg[7]  = (float)cx0; ncfg[8]  = (float)cx1;
    ncfg[9]  = (float)cy0; ncfg[10] = (float)cy1;
    ncfg[11] = (float)cz0; ncfg[12] = (float)cz1;
    ncfg[13] = dox_fc; ncfg[14] = doy_fc; ncfg[15] = doz_fc;
    ncfg[16] = hc_f;   ncfg[17] = hf_f;
    ncfg[18] = inv_hc; ncfg[19] = inv_hf;
    ncfg[22] = (float)TMV_ATMOS_NCH;
    ncfg[23] = (float)TMV_ATMOS_NCH;
    if (fold_pal_c) memcpy(&ncfg[32], fold_pal_c, 64u * TMV_ATMOS_NCH * sizeof(float));
    wgpuQueueWriteBuffer(q, np->b_ncfg_probe0, 0ull, ncfg, full_bytes);

    ncfg[5] = 1.0f;
    if (fold_pal_f) memcpy(&ncfg[32], fold_pal_f, 64u * TMV_ATMOS_NCH * sizeof(float));
    else            memset(&ncfg[32], 0,          64u * TMV_ATMOS_NCH * sizeof(float));
    wgpuQueueWriteBuffer(q, np->b_ncfg_probe1, 0ull, ncfg, full_bytes);

    /* 3. Beta-Weighted Restriction `ncfg` (`conserve_mask = 3855 = 0x0F0F`) */
    memset(ncfg, 0, sizeof(ncfg));
    ncfg[0]  = (float)TMV_ATMOS_BDIM;
    ncfg[1]  = (float)TMV_ATMOS_BDIM;
    ncfg[2]  = (float)TMV_ATMOS_NCH;
    ncfg[3]  = (float)TMV_ATMOS_PCAP;
    ncfg[4]  = (float)TMV_ATMOS_PCAP;
    ncfg[5]  = -1.0f;
    ncfg[6]  = 3855.0f;
    ncfg[7]  = (float)cx0; ncfg[8]  = (float)cx1;
    ncfg[9]  = (float)cy0; ncfg[10] = (float)cy1;
    ncfg[11] = (float)cz0; ncfg[12] = (float)cz1;
    ncfg[13] = dox_cf; ncfg[14] = doy_cf; ncfg[15] = doz_cf;
    ncfg[16] = hc_f;   ncfg[17] = hf_f;
    ncfg[18] = inv_hf; ncfg[19] = inv_hc * inv_hc * inv_hc;
    ncfg[20] = -1.0f;  ncfg[21] = 0.0f;
    ncfg[22] = (float)TMV_ATMOS_NCH;
    ncfg[23] = (float)TMV_ATMOS_NCH;
    if (fold_pal_f) memcpy(&ncfg[32], fold_pal_f, 64u * TMV_ATMOS_NCH * sizeof(float));
    wgpuQueueWriteBuffer(q, np->b_ncfg_restrict, 0ull, ncfg, full_bytes);

    /* 4. Berger-Colella Prep & Reflux `ncfg` (`reflux_mask = 3855 = 0x0F0F`) */
    float rcfg[32];
    memset(rcfg, 0, sizeof(rcfg));
    rcfg[0]  = (float)TMV_ATMOS_BDIM;
    rcfg[2]  = (float)TMV_ATMOS_NCH;
    rcfg[3]  = (float)TMV_ATMOS_PCAP;
    rcfg[5]  = 3855.0f;
    rcfg[6]  = 2.0f;
    rcfg[7]  = (float)cx0; rcfg[8]  = (float)cx1;
    rcfg[9]  = (float)cy0; rcfg[10] = (float)cy1;
    rcfg[11] = (float)cz0; rcfg[12] = (float)cz1;
    rcfg[16] = hc_f;
    rcfg[22] = (float)TMV_ATMOS_NCH;
    wgpuQueueWriteBuffer(q, np->b_ncfg_prep,   0ull, rcfg, sizeof(rcfg));
    wgpuQueueWriteBuffer(q, np->b_ncfg_reflux, 0ull, rcfg, sizeof(rcfg));

    uint32_t ac_clr[4] = { r_vol * TMV_ATMOS_NCH, 1u, 0u, 0u };
    uint32_t ac_add[4] = { r_vol * TMV_ATMOS_NCH, 0u, 0u, 0u };
    wgpuQueueWriteBuffer(q, np->b_accum_clr, 0ull, ac_clr, 16ull);
    wgpuQueueWriteBuffer(q, np->b_accum_add, 0ull, ac_add, 16ull);

    np->queued  = 1;
    np->c_slot  = c_slot;
    np->f_slot  = f_slot;
    np->k_macro = (k_macro < 1) ? 1 : ((k_macro > 4) ? 4 : k_macro);
    np->r_vol   = r_vol;
    af->is_nested_child = 1;
    bk->n_queued_nested++;
    return 1;
}

static void tmv_pde_encode_passes_impl(TmvPdeGpuBank* bk, WGPUCommandEncoder enc) {
    if (!bk || !bk->ready || !enc) return;
    int dispatches = 0;
    int acou_stepped = (bk->acou.queued_steps > 0 && bk->acou.queued_na > 0);
    uint32_t acou_na = acou_stepped ? (uint32_t)bk->acou.queued_na : 0u;

    int any_work = (acou_stepped || bk->n_queued_nested > 0);
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS && !any_work; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if ((as->core.queued_steps > 0 && as->core.queued_na > 0) ||
            as->queued_arc_decay || as->queued_pack || as->queued_clear) {
            any_work = 1;
        }
    }
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS && !any_work; i++) {
        if (bk->solid[i].queued_steps > 0 && bk->solid[i].queued_na > 0) any_work = 1;
    }

    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if (as->core.queued_steps > 0 && as->core.queued_na > 0) {
            wgpuCommandEncoderClearBuffer(enc, as->b_post_out, 0ull, 384ull * 4ull);
        }
    }

    if (any_work) {
        WGPUComputePassEncoder cpass = wgpuCommandEncoderBeginComputePass(enc, NULL);

        /* 1. `TmvAcousticPde` (`64^3` `:f16` `SSP-RK2`) + 24-Byte VRAM Parallel Wave Observable Reduction! */
        dispatches += cpde_async_session_encode_pass(&bk->acou, NULL, cpass);
        if (acou_stepped && acou_na > 0u) {
            WGPUBindGroup rbg = (bk->acou.gpu_ping == 0) ? bk->bg_acou_red_a : bk->bg_acou_red_b;
            wgpuComputePassEncoderSetPipeline(cpass, bk->p_red_brick_f16);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, rbg, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, acou_na, 1u, 1u);
            wgpuComputePassEncoderSetPipeline(cpass, bk->p_red_final);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bk->bg_acou_red_fin, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, 1u, 1u, 1u);
            dispatches += 2;
        }

        /* 2A. `TmvAtmosPde` Arc Decay + Pre-Coarse Nested 2-Way Prolongation & Fine Sub-Cycling (`0` CPU readback stalls!) */
        for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
            TmvAtmosGpuSess* as = &bk->atmos[i];
            if (as->queued_arc_decay) {
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_atmos_arc);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, as->bg_arc, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, 512u, 1u, 1u);
            }
        }
        for (int p = 0; p < bk->n_queued_nested; p++) {
            TmvNestedGpuPair* np = &bk->nested_pairs[p];
            if (!np->queued) continue;
            TmvAtmosGpuSess* ac = &bk->atmos[np->c_slot];
            TmvAtmosGpuSess* af = &bk->atmos[np->f_slot];
            uint32_t na_f   = (uint32_t)af->core.queued_na;
            uint32_t wg_prb = (np->r_vol + 63u) / 64u;
            uint32_t wg_acc = (np->r_vol * TMV_ATMOS_NCH + 63u) / 64u;

            /* Snapshot coarse core mass `mc0` at `t` */
            wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_probe);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_probe0_mc0[ac->core.gpu_ping][af->core.gpu_ping], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, wg_prb, 1u, 1u);
            dispatches++;

            /* Sub-cycle fine volume `k_macro` times across `[t, t + dt_c]`, refreshing `collar = 2` halo & accumulating `rdf` */
            for (int ks = 0; ks < np->k_macro; ks++) {
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_prolong);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_prolong[ac->core.gpu_ping][af->core.gpu_ping], 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, 512u, 1u, 1u);

                wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_probe);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_probe1_base[ac->core.gpu_ping][af->core.gpu_ping], 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, wg_prb, 1u, 1u);

                dispatches += 2 + cpde_async_encode_pde_steps(&af->core, cpass, na_f, af->core.queued_steps);

                wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_probe);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_probe1_cur[ac->core.gpu_ping][af->core.gpu_ping], 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, wg_prb, 1u, 1u);

                wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_accum);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, (ks == 0) ? np->bg_accum_clr : np->bg_accum_add, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, wg_acc, 1u, 1u);
                dispatches += 2;
            }
        }

        /* 2B. Step All Standalone & Coarse Parent `TmvAtmosPde` Volumes Once */
        for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
            TmvAtmosGpuSess* as = &bk->atmos[i];
            if (!as->is_nested_child && as->core.queued_steps > 0 && as->core.queued_na > 0) {
                dispatches += cpde_async_session_encode_pass(&as->core, NULL, cpass);
            }
        }

        /* 2C. Post-Coarse Beta-Weighted Restriction (`fine -> coarse`) & Berger-Colella Seam Reflux (`Delta Phi -> coarse ring`) */
        for (int p = 0; p < bk->n_queued_nested; p++) {
            TmvNestedGpuPair* np = &bk->nested_pairs[p];
            if (!np->queued) continue;
            TmvAtmosGpuSess* ac = &bk->atmos[np->c_slot];
            TmvAtmosGpuSess* af = &bk->atmos[np->f_slot];
            uint32_t wg_prb = (np->r_vol + 63u) / 64u;

            wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_probe);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_probe0_mc1[ac->core.gpu_ping][af->core.gpu_ping], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, wg_prb, 1u, 1u);

            wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_restrict);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_restrict[af->core.gpu_ping][ac->core.gpu_ping], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, 512u, 1u, 1u);

            wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_prep);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_prep_reflux, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, TMV_ATMOS_NCH, 1u, 1u);

            wgpuComputePassEncoderSetPipeline(cpass, bk->p_nested_reflux);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, np->bg_reflux[ac->core.gpu_ping], 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, wg_prb, 1u, 1u);
            dispatches += 4;
            np->queued = 0;
        }
        bk->n_queued_nested = 0;

        /* 2D. `cs_atmos_post` (6-DOF wrenches + `b_pa <-> b_pb` sync + `b_compact` gather) & Zero-Copy `cs_atmos_pack -> RingPool` */
        for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
            TmvAtmosGpuSess* as = &bk->atmos[i];
            if (as->core.queued_steps > 0 && as->core.queued_na > 0) {
                uint32_t na = (uint32_t)as->core.queued_na;
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_atmos_post);
                WGPUBindGroup pbg = (as->core.gpu_ping == 0) ? as->bg_post_a : as->bg_post_b;
                wgpuComputePassEncoderSetBindGroup(cpass, 0, pbg, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            }
            if (as->queued_pack || as->queued_clear) {
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_atmos_pack);
                WGPUBindGroup kbg = (as->core.gpu_ping == 0) ? as->bg_pack_a : as->bg_pack_b;
                wgpuComputePassEncoderSetBindGroup(cpass, 0, kbg, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, 512u, 1u, 1u);
            }
        }

        /* 3. `TmvSolidPde` (`6 x 32^3` `:f16` `SSP-RK3` + `cs_cpde_gather`) */
        for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
            dispatches += cpde_async_session_encode_pass(&bk->solid[i], &bk->gather, cpass);
        }

        wgpuComputePassEncoderEnd(cpass);
        wgpuComputePassEncoderRelease(cpass);
    }

    /* 4. Stage non-blocking DMA copies into idle `MapRead` buffers (+ 24-byte `acou_red_stg`!) */
    if (acou_stepped && !bk->acou_red_stg.in_flight) {
        wgpuCommandEncoderCopyBufferToBuffer(enc, bk->b_acou_red_meta, 0ull, bk->acou_red_stg.buf, 0ull, 24ull);
        bk->acou_red_stg.copy_bytes   = 24ull;
        bk->acou_red_stg.na           = 1;
        bk->acou_red_stg.epoch        = bk->acou.epoch;
        bk->acou_red_stg.pending_kick = 1;
    }
    cpde_async_session_encode_copies(&bk->acou, enc);

    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if (as->core.queued_steps > 0 && as->core.queued_na > 0 && !as->stg.in_flight) {
            CpdeAsyncStage* stg = &as->stg;
            uint32_t na     = (uint32_t)as->core.queued_na;
            uint64_t mbytes = (uint64_t)na * 8ull;
            uint64_t pbytes = (uint64_t)(384u + na * 4u) * 4ull;
            uint64_t fbytes = (uint64_t)na * (uint64_t)TMV_ATMOS_STRIDE_F32 * 4ull;
            stg->off_aux    = mbytes;
            stg->off_fields = mbytes + pbytes;
            stg->copy_bytes = mbytes + pbytes + fbytes;
            wgpuCommandEncoderCopyBufferToBuffer(enc, as->core.b_meta, 0ull, stg->buf, 0ull,            mbytes);
            wgpuCommandEncoderCopyBufferToBuffer(enc, as->b_post_out,  0ull, stg->buf, stg->off_aux,    pbytes);
            wgpuCommandEncoderCopyBufferToBuffer(enc, as->b_compact,   0ull, stg->buf, stg->off_fields, fbytes);
            stg->na           = (int)na;
            stg->epoch        = as->core.epoch;
            stg->aux_f0       = as->queued_scale_pa;
            stg->aux_f1       = as->queued_cs;
            memcpy(stg->act_bi,  as->core.queued_act, (size_t)na * sizeof(int));
            memcpy(stg->act_pid, as->core.queued_pid, (size_t)na * sizeof(int));
            stg->pending_kick = 1;
        }
        as->core.queued_steps = 0;
        as->core.queued_na    = 0;
        as->queued_pack       = 0;
        as->queued_clear      = 0;
        as->queued_arc_decay  = 0;
        as->is_nested_child   = 0;
    }

    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
        cpde_async_session_encode_copies(&bk->solid[i], enc);
    }

    bk->last_frame_dispatches = dispatches;
}

static void tmv_pde_kick_async_maps_impl(TmvPdeGpuBank* bk) {
    if (!bk || !bk->ready) return;
    cpde_async_kick(&bk->acou.stg);
    cpde_async_kick(&bk->acou_red_stg);
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) cpde_async_kick(&bk->atmos[i].stg);
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) cpde_async_kick(&bk->solid[i].stg);
}

#endif /* TMBLAS_VOXELS_PDE_GPU_H */
