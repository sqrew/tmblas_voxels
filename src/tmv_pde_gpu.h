#ifndef TMBLAS_VOXELS_PDE_GPU_H
#define TMBLAS_VOXELS_PDE_GPU_H

/* ============================================================================
 * tmblas_voxels / src/tmv_pde_gpu.h
 * Single-Command-Encoder, Zero-Stall WebGPU Compute Bank for `carp-pde`:
 *   1. `TmvAcousticPde` (`64^3`, `:f16` `pack2x16float`, `SSP-RK2`)
 *   2. `TmvAtmosPde`    (`8 x 32^3`, `:f32`, auto-CFL FVM + Arrhenius Plasma Fire
 *                        + `cs_atmos_post` + zero-copy `cs_atmos_pack -> atmos_buf`)
 *   3. `TmvSolidPde`    (`6 x 32^3`, `:f16`, 3-stage Shu-Osher `SSP-RK3`
 *                        3D Navier-Cauchy Elastodynamics & Phase-Field Fracture)
 *
 * Browser WebGPU Design:
 *   - Compiles each WGSL compute pipeline ONCE and shares across all volume slots.
 *   - Encodes ALL multi-substep PDE bursts + post-step + `@binding(8)` volumetric
 *     packing into `frame->encoder` (`1` `wgpuQueueSubmit` per frame, `0` IPC spam!).
 *   - Uses non-blocking `wgpuBufferMapAsync` callbacks (`0` `emscripten_sleep` stalls!)
 *     over compact active-brick DMA buffers (`~16-120 KB` instead of `1 MB`!).
 * ============================================================================ */

#include "wgpu_render_helpers.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TMV_PDE_MAX_ATMOS_SLOTS 8
#define TMV_PDE_MAX_SOLID_SLOTS 6

#define TMV_ACOU_BDIM           16u
#define TMV_ACOU_NDIR           4096u
#define TMV_ACOU_PCAP           1024u
#define TMV_ACOU_STRIDE_U32     64u     /* 2 ch f16 = 1 u32/vox * 64 vox = 256 B/slot */
#define TMV_ACOU_FIELD_U32      (TMV_ACOU_PCAP * TMV_ACOU_STRIDE_U32)
#define TMV_ACOU_NAV_U32        (TMV_ACOU_NDIR + TMV_ACOU_PCAP * 8u + TMV_ACOU_PCAP * 16u + TMV_ACOU_PCAP)
#define TMV_ACOU_CFG_F32        1568u
#define TMV_ACOU_META_F32       (TMV_ACOU_PCAP * 4u)

#define TMV_ATMOS_BDIM          8u
#define TMV_ATMOS_NDIR          512u
#define TMV_ATMOS_PCAP          512u
#define TMV_ATMOS_STRIDE_F32    512u    /* 8 ch f32 * 64 vox = 2 KB/slot */
#define TMV_ATMOS_FIELD_F32     (TMV_ATMOS_PCAP * TMV_ATMOS_STRIDE_F32)
#define TMV_ATMOS_NAV_U32       (TMV_ATMOS_NDIR + TMV_ATMOS_PCAP * 8u + TMV_ATMOS_PCAP * 16u + TMV_ATMOS_PCAP)
#define TMV_ATMOS_CFG_F32       1568u
#define TMV_ATMOS_META_F32      (TMV_ATMOS_PCAP * 4u)
#define TMV_ATMOS_POST_U32      (384u + TMV_ATMOS_NDIR * 4u) /* 384 i32 dyn wrench + 512 * 4 brick stats */

#define TMV_SOLID_BDIM          8u
#define TMV_SOLID_NDIR          512u
#define TMV_SOLID_PCAP          1024u
#define TMV_SOLID_STRIDE_U32    256u    /* 8 ch f16 = 4 u32/vox * 64 vox = 1 KB/slot */
#define TMV_SOLID_FIELD_U32     (TMV_SOLID_PCAP * TMV_SOLID_STRIDE_U32)
#define TMV_SOLID_NAV_U32       (TMV_SOLID_NDIR + TMV_SOLID_PCAP * 8u + TMV_SOLID_PCAP * 16u + TMV_SOLID_PCAP)
#define TMV_SOLID_CFG_F32       1568u
#define TMV_SOLID_META_F32      (TMV_SOLID_PCAP * 4u)

typedef struct TmvAsyncStage {
    WGPUBuffer buf;
    uint64_t   cap_bytes;
    uint64_t   copy_bytes;
    uint64_t   off_post;
    uint64_t   off_fields;
    int        pending_kick;
    volatile int in_flight;
    volatile int map_done;
    volatile int map_ok;
    int        epoch;
    int        na;
    float      scale_pa;
    float      cell_size;
    int        act_bi[1024];
    int        act_pid[1024];
} TmvAsyncStage;

typedef struct TmvAcouGpuSess {
    WGPUBuffer    b_cfg0;     /* rk_blend = 0.0 */
    WGPUBuffer    b_cfg1;     /* rk_blend = 0.5 */
    WGPUBuffer    b_nav;
    WGPUBuffer    b_pa;
    WGPUBuffer    b_pb;
    WGPUBuffer    b_meta;
    WGPUBindGroup bg_s0_ab;
    WGPUBindGroup bg_s1_ba;
    TmvAsyncStage stg;
    int           queued_steps;
    int           queued_na;
    int           queued_epoch;
    int           queued_act[1024];
    int           queued_pid[1024];
    uint32_t      cpu_dirty_bmap[TMV_ACOU_PCAP / 32u];
    int           ever_uploaded;
} TmvAcouGpuSess;

typedef struct TmvAtmosGpuSess {
    WGPUBuffer    b_cfg;
    WGPUBuffer    b_nav;
    WGPUBuffer    b_pa;
    WGPUBuffer    b_pb;
    WGPUBuffer    b_meta;
    WGPUBuffer    b_dyn_own;      /* 8192 u32 = 32768 u8 dyn_owner */
    WGPUBuffer    b_arc;          /* 32768 f32 arc_glow */
    WGPUBuffer    b_post_uni;     /* 32 B uniform for cs_atmos_post */
    WGPUBuffer    b_post_out;     /* 384 atomic<i32> + 512*4 u32 brick stats */
    WGPUBuffer    b_compact;      /* Compact active-brick f32 gather buffer */
    WGPUBuffer    b_arc_uni;      /* 16 B uniform for cs_atmos_arc_decay */
    WGPUBuffer    b_pack_uni;     /* 16 B uniform for cs_atmos_pack */
    WGPUBindGroup bg_ab;
    WGPUBindGroup bg_ba;
    WGPUBindGroup bg_post_a;
    WGPUBindGroup bg_post_b;
    WGPUBindGroup bg_arc;
    WGPUBindGroup bg_pack_a;
    WGPUBindGroup bg_pack_b;
    TmvAsyncStage stg;
    int           gpu_ping;
    int           epoch;
    int           queued_steps;
    int           queued_na;
    int           queued_pack;
    int           queued_clear;
    int           queued_arc_decay;
    float         queued_scale_pa;
    float         queued_cs;
    int           queued_act[512];
    int           queued_pid[512];
    uint32_t      cpu_dirty_bmap[TMV_ATMOS_PCAP / 32u];
    int           ever_uploaded;
} TmvAtmosGpuSess;

typedef struct TmvSolidGpuSess {
    WGPUBuffer    b_cfg0;     /* rk_blend = 0.0 */
    WGPUBuffer    b_cfg1;     /* rk_blend = 0.25 */
    WGPUBuffer    b_cfg2;     /* rk_blend = 2/3 */
    WGPUBuffer    b_nav;
    WGPUBuffer    b_pa;
    WGPUBuffer    b_pb;
    WGPUBuffer    b_pc;
    WGPUBuffer    b_meta;
    WGPUBuffer    b_gather_uni;
    WGPUBuffer    b_compact;
    WGPUBindGroup cbg_ac;
    WGPUBindGroup bg_s0_ab;
    WGPUBindGroup bg_s1_bc;
    WGPUBindGroup bg_s2_ca;
    WGPUBindGroup bg_gather_a;
    TmvAsyncStage stg;
    int           epoch;
    int           queued_steps;
    int           queued_na;
    int           queued_act[512];
    int           queued_pid[512];
    uint32_t      cpu_dirty_bmap[TMV_SOLID_PCAP / 32u];
    int           ever_uploaded;
} TmvSolidGpuSess;

typedef struct TmvPdeGpuBank {
    int                 ready;
    WGPUComputePipeline p_acou;
    WGPUComputePipeline p_atmos;
    WGPUComputePipeline p_solid;
    WGPUComputePipeline p_solid_copy;

    WGPUBindGroupLayout bgl_post;
    WGPUPipelineLayout  pl_post;
    WGPUComputePipeline p_atmos_post;

    WGPUBindGroupLayout bgl_arc;
    WGPUPipelineLayout  pl_arc;
    WGPUComputePipeline p_atmos_arc;

    WGPUBindGroupLayout bgl_pack;
    WGPUPipelineLayout  pl_pack;
    WGPUComputePipeline p_atmos_pack;

    WGPUBindGroupLayout bgl_gather;
    WGPUPipelineLayout  pl_gather;
    WGPUComputePipeline p_f16_gather;

    TmvAcouGpuSess      acou;
    TmvAtmosGpuSess     atmos[TMV_PDE_MAX_ATMOS_SLOTS];
    TmvSolidGpuSess     solid[TMV_PDE_MAX_SOLID_SLOTS];
    int                 last_frame_dispatches;
} TmvPdeGpuBank;

/* ============================================================================
 * Embedded Companion WGSL Compute Shaders (Dawn & Tint Validated)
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
"const CPDE_FOLD_BIT: u32  = 0x80000000u;\n"
"const CPDE_PAYLOAD30: u32 = 0x3FFFFFFFu;\n"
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
"fn san_f32(v: f32, lo: f32, hi: f32) -> f32 {\n"
"    if (!(v >= lo) && !(v <= hi)) { return 0.0; }\n"
"    return clamp(v, lo, hi);\n"
"}\n"
"@compute @workgroup_size(4, 4, 4)\n"
"fn cs_atmos_post(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {\n"
"    let tid = (lid.z << 4u) | (lid.y << 2u) | lid.x;\n"
"    let hdr_off = 512u;\n"
"    let act_off = 512u + pcfg.pool_cap * 24u;\n"
"    var my_pkpa: f32 = 0.0;\n"
"    var my_ptk:  f32 = 0.0;\n"
"    var my_pspd: f32 = 0.0;\n"
"    var my_flg:  u32 = 0u;\n"
"    if (wid.x < pcfg.n_active) {\n"
"        let bi = cpde_nav[act_off + wid.x];\n"
"        let sl = cpde_nav[bi];\n"
"        let cbase = wid.x * 512u + tid;\n"
"        if (sl != 0u && (sl & CPDE_FOLD_BIT) == 0u) {\n"
"            let pid = sl & CPDE_PAYLOAD30;\n"
"            let sw  = cpde_nav[hdr_off + pid * 8u + 2u + (tid >> 5u)];\n"
"            let is_sol = ((sw >> (tid & 31u)) & 1u) != 0u;\n"
"            let sbase = pid * 512u + tid;\n"
"            let bz = bi >> 6u; let by = (bi >> 3u) & 7u; let bx = bi & 7u;\n"
"            let vx = i32(bx * 4u + lid.x);\n"
"            let vy = i32(by * 4u + lid.y);\n"
"            let vz = i32(bz * 4u + lid.z);\n"
"            var rho: f32 = 0.0; var co2: f32 = 0.0; var cst: f32 = 0.0; var cpl: f32 = 0.0;\n"
"            var tk:  f32 = 0.0; var ux:  f32 = 0.0; var uy:  f32 = 0.0; var uz:  f32 = 0.0;\n"
"            if (!is_sol) {\n"
"                rho = san_f32(pde_field[sbase + 0u * 64u], 0.0, 5000.0);\n"
"                co2 = san_f32(pde_field[sbase + 1u * 64u], 0.0, 5000.0);\n"
"                cst = san_f32(pde_field[sbase + 2u * 64u], -5000.0, 5000.0);\n"
"                cpl = san_f32(pde_field[sbase + 3u * 64u], 0.0, 5000.0);\n"
"                tk  = san_f32(pde_field[sbase + 4u * 64u], 0.0, 5200.0);\n"
"                ux  = san_f32(pde_field[sbase + 5u * 64u], -355.0, 355.0);\n"
"                uy  = san_f32(pde_field[sbase + 6u * 64u], -355.0, 355.0);\n"
"                uz  = san_f32(pde_field[sbase + 7u * 64u], -355.0, 355.0);\n"
"                if (pcfg.vrim_mode != 0u) {\n"
"                    let v2 = pcfg.vrim_mode == 2u;\n"
"                    if (vx == 0 || vx == 31 || vy == 0 || vy == 31 || vz == 0 || vz == 31) {\n"
"                        let rk = select(0.45, 0.34, v2);\n"
"                        rho = rho * rk; co2 = co2 * rk; cst = cst * rk; cpl = cpl * rk;\n"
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
"                            }\n"
"                        }\n"
"                    }\n"
"                    if (v2) {\n"
"                        let p_open = rho * R_GAS * max(2.7, tk);\n"
"                        if (p_open < 24000.0) {\n"
"                            let vd = select(0.986, 0.968, p_open < 4000.0);\n"
"                            rho = rho * vd; co2 = co2 * vd; cst = cst * vd; cpl = cpl * vd;\n"
"                            if (tk > 295.0) { tk = 295.0 + (tk - 295.0) * 0.992; }\n"
"                        }\n"
"                    }\n"
"                }\n"
"                if (rho <= 8.0e-3) {\n"
"                    rho = 0.0; co2 = 0.0; cst = 0.0; cpl = 0.0; tk = 0.0; ux = 0.0; uy = 0.0; uz = 0.0;\n"
"                } else {\n"
"                    co2 = min(co2, rho);\n"
"                    cpl = min(cpl, rho);\n"
"                    cst = clamp(cst, -rho, rho);\n"
"                    let p_pa  = rho * R_GAS * tk;\n"
"                    let p_kpa = 0.001 * p_pa;\n"
"                    let spd   = sqrt(ux * ux + uy * uy + uz * uz);\n"
"                    my_pkpa = p_kpa; my_ptk = tk; my_pspd = spd;\n"
"                    if (p_pa > 5.0) { my_flg = my_flg | 5u; }\n"
"                    if (tk > 535.0 && cpl > 0.02 && co2 > 0.02) { my_flg = my_flg | 2u; }\n"
"                    if (p_pa > 10.0 && vx >= 1 && vx <= 30 && vy >= 1 && vy <= 30 && vz >= 1 && vz <= 30) {\n"
"                        let rx_g = f32(vx) + 0.5 - 16.0;\n"
"                        let ry_g = f32(vy) + 0.5 - 16.0;\n"
"                        let rz_g = f32(vz) + 0.5 - 16.0;\n"
"                        let p_norm = clamp(p_pa * pcfg.inv_scale_pa, 0.0, 16.0) * 65536.0;\n"
"                        var dx6 = array<i32, 6>(-1, 1, 0, 0, 0, 0);\n"
"                        var dy6 = array<i32, 6>(0, 0, -1, 1, 0, 0);\n"
"                        var dz6 = array<i32, 6>(0, 0, 0, 0, -1, 1);\n"
"                        for (var k: u32 = 0u; k < 6u; k = k + 1u) {\n"
"                            let nid = u32(((vz + dz6[k]) * 32 + (vy + dy6[k])) * 32 + (vx + dx6[k]));\n"
"                            let own = read_dyn_own(nid);\n"
"                            if (own > 0u && own <= 64u) {\n"
"                                let di = (own - 1u) * 6u;\n"
"                                let fx = p_norm * f32(dx6[k]);\n"
"                                let fy = p_norm * f32(dy6[k]);\n"
"                                let fz = p_norm * f32(dz6[k]);\n"
"                                let tx = ry_g * fz - rz_g * fy;\n"
"                                let ty = rz_g * fx - rx_g * fz;\n"
"                                let tz = rx_g * fy - ry_g * fx;\n"
"                                atomicAdd(&post_out[di + 0u], i32(round(fx)));\n"
"                                atomicAdd(&post_out[di + 1u], i32(round(fy)));\n"
"                                atomicAdd(&post_out[di + 2u], i32(round(fz)));\n"
"                                atomicAdd(&post_out[di + 3u], i32(round(tx)));\n"
"                                atomicAdd(&post_out[di + 4u], i32(round(ty)));\n"
"                                atomicAdd(&post_out[di + 5u], i32(round(tz)));\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                }\n"
"            }\n"
"            pde_field[sbase + 0u * 64u] = rho; pde_peer[sbase + 0u * 64u] = rho; compact_out[cbase + 0u * 64u] = rho;\n"
"            pde_field[sbase + 1u * 64u] = co2; pde_peer[sbase + 1u * 64u] = co2; compact_out[cbase + 1u * 64u] = co2;\n"
"            pde_field[sbase + 2u * 64u] = cst; pde_peer[sbase + 2u * 64u] = cst; compact_out[cbase + 2u * 64u] = cst;\n"
"            pde_field[sbase + 3u * 64u] = cpl; pde_peer[sbase + 3u * 64u] = cpl; compact_out[cbase + 3u * 64u] = cpl;\n"
"            pde_field[sbase + 4u * 64u] = tk;  pde_peer[sbase + 4u * 64u] = tk;  compact_out[cbase + 4u * 64u] = tk;\n"
"            pde_field[sbase + 5u * 64u] = ux;  pde_peer[sbase + 5u * 64u] = ux;  compact_out[cbase + 5u * 64u] = ux;\n"
"            pde_field[sbase + 6u * 64u] = uy;  pde_peer[sbase + 6u * 64u] = uy;  compact_out[cbase + 6u * 64u] = uy;\n"
"            pde_field[sbase + 7u * 64u] = uz;  pde_peer[sbase + 7u * 64u] = uz;  compact_out[cbase + 7u * 64u] = uz;\n"
"        } else {\n"
"            for (var c: u32 = 0u; c < 8u; c = c + 1u) { compact_out[cbase + c * 64u] = 0.0; }\n"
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
"const CPDE_FOLD_BIT: u32       = 0x80000000u;\n"
"const CPDE_PAYLOAD30: u32      = 0x3FFFFFFFu;\n"
"const CPDE_SOLID_FOLD_TAG: u32 = 0x3FFF0000u;\n"
"const R_GAS: f32               = 8.3144626;\n"
"struct PackCfg {\n"
"    slot_idx: u32,\n"
"    has_arc: u32,\n"
"    clear_only: u32,\n"
"    pad0: u32,\n"
"};\n"
"struct OpenEval {\n"
"    valid: bool,\n"
"    is_sol: bool,\n"
"    pkpa: f32,\n"
"    tkel: f32,\n"
"    w0: u32,\n"
"    w1: u32,\n"
"};\n"
"@group(0) @binding(0) var<uniform> kcfg: PackCfg;\n"
"@group(0) @binding(1) var<storage, read> cpde_nav: array<u32>;\n"
"@group(0) @binding(2) var<storage, read> pde_field: array<f32>;\n"
"@group(0) @binding(3) var<storage, read> arc_buf: array<f32>;\n"
"@group(0) @binding(4) var<storage, read_write> atmos_out: array<u32>;\n"
"fn san_f32(v: f32, lo: f32, hi: f32) -> f32 {\n"
"    if (!(v >= lo) && !(v <= hi)) { return 0.0; }\n"
"    return clamp(v, lo, hi);\n"
"}\n"
"fn pack_f16_safe(p_kpa: f32, t_kel: f32) -> u32 {\n"
"    return pack2x16float(vec2<f32>(san_f32(p_kpa, 0.0, 65000.0), san_f32(t_kel, 0.0, 65000.0)));\n"
"}\n"
"fn pack_word1(soot_v: f32, vap_v: f32, arc_v: f32, c_pl: f32, o2_f: f32, has_rho: bool) -> u32 {\n"
"    let bs = u32(clamp(round(san_f32(soot_v, 0.0, 3.0) * 100.0), 0.0, 255.0));\n"
"    let bv = u32(clamp(round(san_f32(vap_v,  0.0, 3.0) * 100.0), 0.0, 255.0));\n"
"    let ba = u32(clamp(round(san_f32(arc_v,  0.0, 4.0) * 85.0),  0.0, 255.0));\n"
"    var bp: u32 = 0u;\n"
"    if (c_pl > 0.03) {\n"
"        bp = 128u + u32(clamp(round(min(1.0, san_f32(c_pl, 0.0, 5000.0) * 0.25) * 127.0), 1.0, 127.0));\n"
"    } else if (has_rho) {\n"
"        bp = u32(clamp(round(san_f32(o2_f, 0.0, 1.0) * 100.0), 0.0, 100.0));\n"
"    }\n"
"    return bs | (bv << 8u) | (ba << 16u) | (bp << 24u);\n"
"}\n"
"fn eval_cell(vx: i32, vy: i32, vz: i32) -> OpenEval {\n"
"    var r: OpenEval;\n"
"    r.valid = false; r.is_sol = false; r.pkpa = 0.0; r.tkel = 0.0; r.w0 = 0u; r.w1 = 0u;\n"
"    if (vx < 0 || vx > 31 || vy < 0 || vy > 31 || vz < 0 || vz > 31) { return r; }\n"
"    let id = u32((vz * 32 + vy) * 32 + vx);\n"
"    let arc_v = select(0.0, san_f32(arc_buf[id], 0.0, 4.0), kcfg.has_arc != 0u);\n"
"    let bi = u32(((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2));\n"
"    let bit = (u32(vz & 3) << 4u) | (u32(vy & 3) << 2u) | u32(vx & 3);\n"
"    let sl = cpde_nav[bi];\n"
"    if (sl == 0u) {\n"
"        if (arc_v > 0.012) {\n"
"            r.valid = true; r.pkpa = 0.0; r.tkel = 3200.0;\n"
"            r.w0 = pack_f16_safe(0.0, 3200.0);\n"
"            r.w1 = pack_word1(0.0, 0.0, arc_v, 0.0, 0.0, false);\n"
"        }\n"
"        return r;\n"
"    }\n"
"    if ((sl & CPDE_FOLD_BIT) != 0u) {\n"
"        let pay = sl & CPDE_PAYLOAD30;\n"
"        if ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) { r.is_sol = true; }\n"
"        if (arc_v > 0.012) {\n"
"            r.valid = true; r.pkpa = 0.0; r.tkel = 3200.0;\n"
"            r.w0 = pack_f16_safe(0.0, 3200.0);\n"
"            r.w1 = pack_word1(0.0, 0.0, arc_v, 0.0, 0.0, false);\n"
"        }\n"
"        return r;\n"
"    }\n"
"    let pid = sl & CPDE_PAYLOAD30;\n"
"    let sw  = cpde_nav[512u + pid * 8u + 2u + (bit >> 5u)];\n"
"    if (((sw >> (bit & 31u)) & 1u) != 0u) {\n"
"        r.is_sol = true;\n"
"        if (arc_v > 0.012) {\n"
"            r.valid = true; r.pkpa = 0.0; r.tkel = 3200.0;\n"
"            r.w0 = pack_f16_safe(0.0, 3200.0);\n"
"            r.w1 = pack_word1(0.0, 0.0, arc_v, 0.0, 0.0, false);\n"
"        }\n"
"        return r;\n"
"    }\n"
"    let sb    = pid * 512u + bit;\n"
"    let rho   = san_f32(pde_field[sb + 0u * 64u], 0.0, 5000.0);\n"
"    var t_kel = san_f32(pde_field[sb + 4u * 64u], 0.0, 65000.0);\n"
"    let p_pa  = rho * R_GAS * t_kel;\n"
"    let has_rho = (rho > 1.0e-5 && p_pa > 5.0);\n"
"    if (!has_rho && arc_v <= 0.012) { return r; }\n"
"    if (!has_rho) {\n"
"        r.valid = true; r.pkpa = 0.0; r.tkel = 3200.0;\n"
"        r.w0 = pack_f16_safe(0.0, 3200.0);\n"
"        r.w1 = pack_word1(0.0, 0.0, arc_v, 0.0, 0.0, false);\n"
"        return r;\n"
"    }\n"
"    let p_kpa = san_f32(0.001 * p_pa, 0.0, 65000.0);\n"
"    if (arc_v > 0.012 && t_kel < 295.0) { t_kel = 295.0; }\n"
"    let c_o2 = san_f32(pde_field[sb + 1u * 64u], 0.0, 5000.0);\n"
"    let c_st = san_f32(pde_field[sb + 2u * 64u], -5000.0, 5000.0);\n"
"    let c_pl = san_f32(pde_field[sb + 3u * 64u], 0.0, 5000.0);\n"
"    let o2_f = clamp(c_o2 / (rho + 1.0e-9), 0.0, 1.0);\n"
"    let soot_c = select(0.0, -c_st, c_st < -0.004);\n"
"    let vap_c  = select(0.0,  c_st, c_st >  0.004);\n"
"    let soot_v = select(0.0, 0.042 * soot_c + 0.34 * sqrt(max(0.0, soot_c)), soot_c > 0.0);\n"
"    var vap_v  = select(0.0, 0.032 * vap_c  + 0.28 * sqrt(max(0.0, vap_c)),  vap_c  > 0.0);\n"
"    if (soot_c <= 0.01 * rho && t_kel < 318.0) {\n"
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
"    r.valid = true; r.pkpa = p_kpa; r.tkel = t_kel;\n"
"    r.w0 = pack_f16_safe(p_kpa, t_kel);\n"
"    r.w1 = pack_word1(soot_v, vap_v, arc_v, c_pl, o2_f, true);\n"
"    return r;\n"
"}\n"
"@compute @workgroup_size(4, 4, 4)\n"
"fn cs_atmos_pack(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {\n"
"    let bi = wid.x;\n"
"    if (bi >= 512u) { return; }\n"
"    let bz = bi >> 6u; let by = (bi >> 3u) & 7u; let bx = bi & 7u;\n"
"    let vx = i32(bx * 4u + lid.x);\n"
"    let vy = i32(by * 4u + lid.y);\n"
"    let vz = i32(bz * 4u + lid.z);\n"
"    let id = u32((vz * 32 + vy) * 32 + vx);\n"
"    let dst = kcfg.slot_idx * 65536u + id * 2u;\n"
"    if (kcfg.clear_only != 0u) {\n"
"        atmos_out[dst + 0u] = 0u;\n"
"        atmos_out[dst + 1u] = 0u;\n"
"        return;\n"
"    }\n"
"    let me = eval_cell(vx, vy, vz);\n"
"    if (!me.is_sol || me.valid) {\n"
"        atmos_out[dst + 0u] = me.w0;\n"
"        atmos_out[dst + 1u] = me.w1;\n"
"        return;\n"
"    }\n"
"    var dx6 = array<i32, 6>(-1, 1, 0, 0, 0, 0);\n"
"    var dy6 = array<i32, 6>(0, 0, -1, 1, 0, 0);\n"
"    var dz6 = array<i32, 6>(0, 0, 0, 0, -1, 1);\n"
"    var sum_p: f32 = 0.0; var sum_t: f32 = 0.0;\n"
"    var sum_bs: u32 = 0u; var sum_bv: u32 = 0u; var sum_ba: u32 = 0u; var max_bp: u32 = 0u;\n"
"    var cnt: u32 = 0u;\n"
"    for (var d: u32 = 0u; d < 6u; d = d + 1u) {\n"
"        let nb = eval_cell(vx + dx6[d], vy + dy6[d], vz + dz6[d]);\n"
"        if (!nb.is_sol && nb.valid) {\n"
"            sum_p  = sum_p + nb.pkpa;\n"
"            sum_t  = sum_t + select(295.0, nb.tkel, nb.tkel > 10.0);\n"
"            sum_bs = sum_bs + (nb.w1 & 0xFFu);\n"
"            sum_bv = sum_bv + ((nb.w1 >> 8u) & 0xFFu);\n"
"            sum_ba = sum_ba + ((nb.w1 >> 16u) & 0xFFu);\n"
"            max_bp = max(max_bp, (nb.w1 >> 24u) & 0xFFu);\n"
"            cnt    = cnt + 1u;\n"
"        }\n"
"    }\n"
"    if (cnt > 0u) {\n"
"        let inv = 1.0 / f32(cnt);\n"
"        let bs  = min(255u, (sum_bs + (cnt >> 1u)) / cnt);\n"
"        let bv  = min(255u, (sum_bv + (cnt >> 1u)) / cnt);\n"
"        let ba  = min(255u, (sum_ba + (cnt >> 1u)) / cnt);\n"
"        atmos_out[dst + 0u] = pack_f16_safe(sum_p * inv, sum_t * inv);\n"
"        atmos_out[dst + 1u] = bs | (bv << 8u) | (ba << 16u) | (max_bp << 24u);\n"
"    } else {\n"
"        atmos_out[dst + 0u] = 0u;\n"
"        atmos_out[dst + 1u] = 0u;\n"
"    }\n"
"}\n";

static const char* k_tmv_f16_gather_wgsl =
"const CPDE_FOLD_BIT: u32  = 0x80000000u;\n"
"const CPDE_PAYLOAD30: u32 = 0x3FFFFFFFu;\n"
"struct GatherCfg { n_active: u32, act_off: u32, pad0: u32, pad1: u32 };\n"
"@group(0) @binding(0) var<uniform> gcfg: GatherCfg;\n"
"@group(0) @binding(1) var<storage, read> cpde_nav: array<u32>;\n"
"@group(0) @binding(2) var<storage, read> pde_f16: array<u32>;\n"
"@group(0) @binding(3) var<storage, read_write> compact_f16: array<u32>;\n"
"@compute @workgroup_size(4, 4, 4)\n"
"fn cs_f16_gather(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {\n"
"    if (wid.x >= gcfg.n_active) { return; }\n"
"    let tid = (lid.z << 4u) | (lid.y << 2u) | lid.x;\n"
"    let sl  = cpde_nav[cpde_nav[gcfg.act_off + wid.x]];\n"
"    let dst = wid.x * 256u + tid;\n"
"    if (sl != 0u && (sl & CPDE_FOLD_BIT) == 0u) {\n"
"        let src = (sl & CPDE_PAYLOAD30) * 256u + tid;\n"
"        for (var pr: u32 = 0u; pr < 4u; pr = pr + 1u) {\n"
"            compact_f16[dst + pr * 64u] = pde_f16[src + pr * 64u];\n"
"        }\n"
"    } else {\n"
"        for (var pr: u32 = 0u; pr < 4u; pr = pr + 1u) {\n"
"            compact_f16[dst + pr * 64u] = 0u;\n"
"        }\n"
"    }\n"
"}\n";

/* ============================================================================
 * Internal Pipeline / Buffer / Async Map Helpers
 * ============================================================================ */

static void tmv_on_pde_map_cb(WGPUMapAsyncStatus status, WGPUStringView message, void* userdata1, void* userdata2) {
    (void)message;
    (void)userdata2;
    TmvAsyncStage* stg = (TmvAsyncStage*)userdata1;
    if (!stg) return;
    stg->map_ok   = (status == WGPUMapAsyncStatus_Success) ? 1 : 0;
    stg->map_done = 1;
}

static WGPUBuffer tmv_pde_make_buf(WGPUDevice dev, uint64_t bytes, WGPUBufferUsage usage) {
    uint64_t sz = (bytes < 16ull) ? 16ull : ((bytes + 3ull) & ~3ull);
    WGPUBufferDescriptor bd = { .size = sz, .usage = usage, .mappedAtCreation = false };
    return wgpuDeviceCreateBuffer(dev, &bd);
}

static WGPUComputePipeline tmv_pde_compile_pipe(
    WGPUDevice dev, WGPUPipelineLayout layout, const char* wgsl, const char* entry
) {
    WGPUShaderSourceWGSL src = {
        .chain = { .sType = WGPUSType_ShaderSourceWGSL },
        .code  = { .data = wgsl, .length = strlen(wgsl) },
    };
    WGPUShaderModuleDescriptor smd = { .nextInChain = (WGPUChainedStruct*)&src };
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(dev, &smd);
    if (!sm) return NULL;
    WGPUComputePipelineDescriptor cpd = {
        .layout  = layout,
        .compute = {
            .module     = sm,
            .entryPoint = { .data = entry, .length = strlen(entry) },
        },
    };
    WGPUComputePipeline p = wgpuDeviceCreateComputePipeline(dev, &cpd);
    wgpuShaderModuleRelease(sm);
    return p;
}

static WGPUBindGroup tmv_pde_bg5(WGPUContext* ctx, WGPUComputePipeline pipe,
                                 WGPUBuffer b0, WGPUBuffer b1, WGPUBuffer b2, WGPUBuffer b3, WGPUBuffer b4) {
    WGPUBuffer bufs[5] = { b0, b1, b2, b3, b4 };
    return wgpu_create_bind_group(ctx, pipe, bufs, 5);
}

static inline int tmv_pde_bitcast_f2i(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(uint32_t));
    return (int)u;
}

static inline float tmv_pde_bitcast_i2f(int32_t i) {
    float f = 0.0f;
    memcpy(&f, &i, sizeof(float));
    return f;
}

static inline float tmv_pde_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t e = (h >> 10u) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0u;
    if (e == 0u) {
        if (m != 0u) {
            e = 1u;
            while ((m & 0x0400u) == 0u) { m <<= 1u; e--; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23u) | (m << 13u);
        } else {
            u = s;
        }
    } else if (e == 31u) {
        u = s;
    } else {
        u = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

/* Pack `dir + hdr + mat_pool + active_bricks` into `out_nav` matching `carp-pde` `PdeWGPU.pack-nav-u32`! */
static uint32_t tmv_pde_pack_nav(
    uint32_t* out_nav,
    const uint32_t* dir, uint32_t ndir,
    const uint32_t* hdr, uint32_t pcap,
    const uint8_t* mat_pool,
    const int* act_bi, uint32_t na
) {
    uint32_t nhdr   = pcap * 8u;
    uint32_t nmat_w = pcap * 16u;
    memcpy(out_nav, dir, (size_t)ndir * sizeof(uint32_t));
    memcpy(out_nav + ndir, hdr, (size_t)nhdr * sizeof(uint32_t));
    /* Little-endian `4 x uint8_t -> uint32_t` matches `b0 | (b1<<8) | (b2<<16) | (b3<<24)` */
    memcpy(out_nav + ndir + nhdr, mat_pool, (size_t)nmat_w * sizeof(uint32_t));
    uint32_t aoff = ndir + nhdr + nmat_w;
    for (uint32_t k = 0u; k < na; k++) {
        out_nav[aoff + k] = (uint32_t)act_bi[k];
    }
    return aoff + na;
}

/* Pack `cpde_cfg` matching `PdeWGPU.pack-cfg-floats-rk`! */
static uint32_t tmv_pde_pack_cfg(
    float* cfg, int bdim, int wall_mode, double cell_h, double dt_sub,
    double wake_eps, int na, int pcap, float rk_blend,
    const double* params, int n_params,
    const float* mat_lut, const float* fold_pal, const float* solid_amb,
    double fold_eps, int solid_ch_mask
) {
    uint32_t loff = 8u + (uint32_t)n_params;
    uint32_t ntot = loff + 1548u;
    memset(cfg, 0, (size_t)ntot * sizeof(float));
    cfg[0] = (float)bdim;
    cfg[1] = (float)wall_mode;
    cfg[2] = (float)cell_h;
    cfg[3] = (float)dt_sub;
    cfg[4] = (float)wake_eps;
    cfg[5] = (float)na;
    cfg[6] = (float)pcap;
    cfg[7] = rk_blend;
    for (int p = 0; p < n_params; p++) cfg[8 + p] = (float)params[p];
    if (mat_lut)   memcpy(cfg + loff,         mat_lut,   1024u * sizeof(float));
    if (fold_pal)  memcpy(cfg + loff + 1024u, fold_pal,  512u  * sizeof(float));
    if (solid_amb) memcpy(cfg + loff + 1536u, solid_amb, 8u    * sizeof(float));
    cfg[loff + 1544u] = (float)fold_eps;
    cfg[loff + 1545u] = (float)solid_ch_mask;
    return ntot;
}

/* Coalesce dirty slot bitmaps (`bmap`) into strictly contiguous `[s0..s1]` `wgpuQueueWriteBuffer` spans! */
static void tmv_pde_upload_dirty_slots_u32(
    WGPUQueue queue, WGPUBuffer dst_a, WGPUBuffer dst_b, WGPUBuffer dst_c,
    const uint32_t* cpu_words, uint32_t stride_u32, uint32_t pcap, uint32_t* bmap
) {
    uint32_t nw = pcap >> 5u;
    int run_s = -1, run_e = -1;
    for (uint32_t w = 0u; w < nw; w++) {
        uint32_t m = bmap[w];
        bmap[w] = 0u;
        while (m != 0u) {
            int bit = __builtin_ctz(m);
            m &= (m - 1u);
            int s = (int)(w << 5u) | bit;
            if (s <= 0 || (uint32_t)s >= pcap) continue;
            if (run_s < 0) { run_s = run_e = s; }
            else if (s == run_e + 1) { run_e = s; }
            else {
                uint64_t off = (uint64_t)run_s * (uint64_t)stride_u32 * 4ull;
                uint64_t cnt = (uint64_t)(run_e - run_s + 1) * (uint64_t)stride_u32 * 4ull;
                const void* src = cpu_words + (size_t)run_s * (size_t)stride_u32;
                if (dst_a) wgpuQueueWriteBuffer(queue, dst_a, off, src, cnt);
                if (dst_b) wgpuQueueWriteBuffer(queue, dst_b, off, src, cnt);
                if (dst_c) wgpuQueueWriteBuffer(queue, dst_c, off, src, cnt);
                run_s = run_e = s;
            }
        }
    }
    if (run_s >= 0) {
        uint64_t off = (uint64_t)run_s * (uint64_t)stride_u32 * 4ull;
        uint64_t cnt = (uint64_t)(run_e - run_s + 1) * (uint64_t)stride_u32 * 4ull;
        const void* src = cpu_words + (size_t)run_s * (size_t)stride_u32;
        if (dst_a) wgpuQueueWriteBuffer(queue, dst_a, off, src, cnt);
        if (dst_b) wgpuQueueWriteBuffer(queue, dst_b, off, src, cnt);
        if (dst_c) wgpuQueueWriteBuffer(queue, dst_c, off, src, cnt);
    }
}

static inline void tmv_pde_mark_slot(uint32_t* bmap, uint32_t pcap, int pid) {
    if (pid > 0 && (uint32_t)pid < pcap) {
        bmap[(uint32_t)pid >> 5u] |= (1u << ((uint32_t)pid & 31u));
    }
}

/* Scan `dir + hdr` for active (`awake_mask != 0`) bricks matching `PyramidBlas64.compact-active-bricks`! */
static int tmv_pde_collect_active_bricks(
    const uint32_t* dir, const uint32_t* hdr, uint32_t ndir, uint32_t pcap,
    int* out_bi, int* out_pid, int max_out
) {
    int na = 0;
    for (uint32_t bi = 0u; bi < ndir && na < max_out; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & 0x80000000u) != 0u) continue;
        uint32_t pid = sl & 0x3FFFFFFFu;
        if (pid == 0u || pid >= pcap) continue;
        const uint32_t* h8 = &hdr[(size_t)pid * 8u];
        if ((h8[4] | h8[5]) != 0u) {
            out_bi[na]  = (int)bi;
            out_pid[na] = (int)pid;
            na++;
        }
    }
    return na;
}

static void tmv_pde_mark_all_unfolded(const uint32_t* dir, uint32_t ndir, uint32_t pcap, uint32_t* bmap) {
    for (uint32_t bi = 0u; bi < ndir; bi++) {
        uint32_t sl = dir[bi];
        if (sl != 0u && (sl & 0x80000000u) == 0u) {
            tmv_pde_mark_slot(bmap, pcap, (int)(sl & 0x3FFFFFFFu));
        }
    }
}

/* ============================================================================
 * Initialization (`tmv_gpu_init_pde_bank`)
 * ============================================================================ */

static int tmv_pde_init_bank_impl(
    WGPUContext* ctx, WGPUBuffer atmos_render_buf, TmvPdeGpuBank* bk,
    const char* acou_wgsl, const char* atmos_wgsl, const char* solid_wgsl, const char* solid_copy_wgsl
) {
    if (!ctx || !ctx->device || !atmos_render_buf || !bk) return 0;
    memset(bk, 0, sizeof(*bk));
    WGPUDevice dev = ctx->device;

    bk->p_acou       = wgpu_create_compute_pipeline(ctx, acou_wgsl,       "cs_main");
    bk->p_atmos      = wgpu_create_compute_pipeline(ctx, atmos_wgsl,      "cs_main");
    bk->p_solid      = wgpu_create_compute_pipeline(ctx, solid_wgsl,      "cs_main");
    bk->p_solid_copy = wgpu_create_compute_pipeline(ctx, solid_copy_wgsl, "cs_main");
    if (!bk->p_acou || !bk->p_atmos || !bk->p_solid || !bk->p_solid_copy) return 0;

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
        bk->p_atmos_post = tmv_pde_compile_pipe(dev, bk->pl_post, k_tmv_atmos_post_wgsl, "cs_atmos_post");
        if (!bk->p_atmos_post) return 0;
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
        bk->p_atmos_arc = tmv_pde_compile_pipe(dev, bk->pl_arc, k_tmv_atmos_arc_decay_wgsl, "cs_atmos_arc_decay");
        if (!bk->p_atmos_arc) return 0;
    }

    /* 3. Explicit layout for `cs_atmos_pack` (1 Uniform + 3 ReadOnlyStorage + 1 Storage `atmos_buf`!) */
    {
        WGPUBindGroupLayoutEntry e[5];
        memset(e, 0, sizeof(e));
        e[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 16 } };
        e[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[4] = (WGPUBindGroupLayoutEntry){ .binding = 4, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 5, .entries = e };
        bk->bgl_pack = wgpuDeviceCreateBindGroupLayout(dev, &bgld);
        WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &bk->bgl_pack };
        bk->pl_pack = wgpuDeviceCreatePipelineLayout(dev, &pld);
        bk->p_atmos_pack = tmv_pde_compile_pipe(dev, bk->pl_pack, k_tmv_atmos_pack_wgsl, "cs_atmos_pack");
        if (!bk->p_atmos_pack) return 0;
    }

    /* 4. Explicit layout for `cs_f16_gather` (1 Uniform + 2 ReadOnlyStorage + 1 Storage) */
    {
        WGPUBindGroupLayoutEntry e[4];
        memset(e, 0, sizeof(e));
        e[0] = (WGPUBindGroupLayoutEntry){ .binding = 0, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Uniform, .minBindingSize = 16 } };
        e[1] = (WGPUBindGroupLayoutEntry){ .binding = 1, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[2] = (WGPUBindGroupLayoutEntry){ .binding = 2, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_ReadOnlyStorage } };
        e[3] = (WGPUBindGroupLayoutEntry){ .binding = 3, .visibility = WGPUShaderStage_Compute, .buffer = { .type = WGPUBufferBindingType_Storage } };
        WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 4, .entries = e };
        bk->bgl_gather = wgpuDeviceCreateBindGroupLayout(dev, &bgld);
        WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &bk->bgl_gather };
        bk->pl_gather = wgpuDeviceCreatePipelineLayout(dev, &pld);
        bk->p_f16_gather = tmv_pde_compile_pipe(dev, bk->pl_gather, k_tmv_f16_gather_wgsl, "cs_f16_gather");
        if (!bk->p_f16_gather) return 0;
    }

    WGPUBufferUsage su = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    WGPUBufferUsage uu = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    WGPUBufferUsage mu = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;

    /* 5. Allocate Acoustic `64^3` `:f16 :rk2` Session */
    {
        TmvAcouGpuSess* ac = &bk->acou;
        ac->b_cfg0 = tmv_pde_make_buf(dev, (uint64_t)TMV_ACOU_CFG_F32 * 4ull,  su);
        ac->b_cfg1 = tmv_pde_make_buf(dev, (uint64_t)TMV_ACOU_CFG_F32 * 4ull,  su);
        ac->b_nav  = tmv_pde_make_buf(dev, (uint64_t)TMV_ACOU_NAV_U32 * 4ull,  su);
        ac->b_pa   = tmv_pde_make_buf(dev, (uint64_t)TMV_ACOU_FIELD_U32 * 4ull, su);
        ac->b_pb   = tmv_pde_make_buf(dev, (uint64_t)TMV_ACOU_FIELD_U32 * 4ull, su);
        ac->b_meta = tmv_pde_make_buf(dev, (uint64_t)TMV_ACOU_META_F32 * 4ull,  su);
        ac->stg.cap_bytes = (uint64_t)TMV_ACOU_PCAP * 8ull;
        ac->stg.buf       = tmv_pde_make_buf(dev, ac->stg.cap_bytes, mu);
        ac->bg_s0_ab = tmv_pde_bg5(ctx, bk->p_acou, ac->b_cfg0, ac->b_nav, ac->b_pa, ac->b_pb, ac->b_meta);
        ac->bg_s1_ba = tmv_pde_bg5(ctx, bk->p_acou, ac->b_cfg1, ac->b_nav, ac->b_pb, ac->b_pa, ac->b_meta);
        if (!ac->bg_s0_ab || !ac->bg_s1_ba || !ac->stg.buf) return 0;
    }

    /* 6. Allocate `8` Atmos `32^3` `:f32` Sessions (bound straight to `atmos_render_buf`!) */
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        as->b_cfg      = tmv_pde_make_buf(dev, (uint64_t)TMV_ATMOS_CFG_F32 * 4ull,   su);
        as->b_nav      = tmv_pde_make_buf(dev, (uint64_t)TMV_ATMOS_NAV_U32 * 4ull,   su);
        as->b_pa       = tmv_pde_make_buf(dev, (uint64_t)TMV_ATMOS_FIELD_F32 * 4ull, su);
        as->b_pb       = tmv_pde_make_buf(dev, (uint64_t)TMV_ATMOS_FIELD_F32 * 4ull, su);
        as->b_meta     = tmv_pde_make_buf(dev, (uint64_t)TMV_ATMOS_META_F32 * 4ull,  su);
        as->b_dyn_own  = tmv_pde_make_buf(dev, 32768ull,                             su);
        as->b_arc      = tmv_pde_make_buf(dev, 32768ull * 4ull,                      su);
        as->b_post_uni = tmv_pde_make_buf(dev, 32ull,                                uu);
        as->b_post_out = tmv_pde_make_buf(dev, (uint64_t)TMV_ATMOS_POST_U32 * 4ull,  su);
        as->b_compact  = tmv_pde_make_buf(dev, (uint64_t)TMV_ATMOS_FIELD_F32 * 4ull, su);
        as->b_arc_uni  = tmv_pde_make_buf(dev, 16ull,                                uu);
        as->b_pack_uni = tmv_pde_make_buf(dev, 16ull,                                uu);

        uint64_t meta_max = (uint64_t)TMV_ATMOS_PCAP * 8ull;
        uint64_t post_max = (uint64_t)TMV_ATMOS_POST_U32 * 4ull;
        uint64_t fld_max  = (uint64_t)TMV_ATMOS_FIELD_F32 * 4ull;
        as->stg.cap_bytes = meta_max + post_max + fld_max;
        as->stg.buf       = tmv_pde_make_buf(dev, as->stg.cap_bytes, mu);

        as->bg_ab = tmv_pde_bg5(ctx, bk->p_atmos, as->b_cfg, as->b_nav, as->b_pa, as->b_pb, as->b_meta);
        as->bg_ba = tmv_pde_bg5(ctx, bk->p_atmos, as->b_cfg, as->b_nav, as->b_pb, as->b_pa, as->b_meta);

        WGPUBindGroupEntry pe[7];
        memset(pe, 0, sizeof(pe));
        pe[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = as->b_post_uni, .offset = 0, .size = 32ull };
        pe[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = as->b_nav,      .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = as->b_dyn_own,  .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = as->b_pa,       .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = as->b_post_out, .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[5] = (WGPUBindGroupEntry){ .binding = 5, .buffer = as->b_compact,  .offset = 0, .size = WGPU_WHOLE_SIZE };
        pe[6] = (WGPUBindGroupEntry){ .binding = 6, .buffer = as->b_pb,       .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor pbgd = { .layout = bk->bgl_post, .entryCount = 7, .entries = pe };
        as->bg_post_a = wgpuDeviceCreateBindGroup(dev, &pbgd);
        pe[3].buffer  = as->b_pb;
        pe[6].buffer  = as->b_pa;
        as->bg_post_b = wgpuDeviceCreateBindGroup(dev, &pbgd);

        WGPUBindGroupEntry ae[2];
        memset(ae, 0, sizeof(ae));
        ae[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = as->b_arc_uni, .offset = 0, .size = 16ull };
        ae[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = as->b_arc,     .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor abgd = { .layout = bk->bgl_arc, .entryCount = 2, .entries = ae };
        as->bg_arc = wgpuDeviceCreateBindGroup(dev, &abgd);

        WGPUBindGroupEntry ke[5];
        memset(ke, 0, sizeof(ke));
        ke[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = as->b_pack_uni,   .offset = 0, .size = 16ull };
        ke[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = as->b_nav,        .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = as->b_pa,         .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = as->b_arc,        .offset = 0, .size = WGPU_WHOLE_SIZE };
        ke[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = atmos_render_buf, .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor kbgd = { .layout = bk->bgl_pack, .entryCount = 5, .entries = ke };
        as->bg_pack_a = wgpuDeviceCreateBindGroup(dev, &kbgd);
        ke[2].buffer  = as->b_pb;
        as->bg_pack_b = wgpuDeviceCreateBindGroup(dev, &kbgd);

        if (!as->bg_ab || !as->bg_ba || !as->bg_post_a || !as->bg_post_b ||
            !as->bg_arc || !as->bg_pack_a || !as->bg_pack_b || !as->stg.buf) {
            return 0;
        }
    }

    /* 7. Allocate `6` Solid `32^3` `:f16 :rk3` Sessions */
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
        TmvSolidGpuSess* ss = &bk->solid[i];
        ss->b_cfg0       = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_CFG_F32 * 4ull,   su);
        ss->b_cfg1       = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_CFG_F32 * 4ull,   su);
        ss->b_cfg2       = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_CFG_F32 * 4ull,   su);
        ss->b_nav        = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_NAV_U32 * 4ull,   su);
        ss->b_pa         = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_FIELD_U32 * 4ull, su);
        ss->b_pb         = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_FIELD_U32 * 4ull, su);
        ss->b_pc         = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_FIELD_U32 * 4ull, su);
        ss->b_meta       = tmv_pde_make_buf(dev, (uint64_t)TMV_SOLID_META_F32 * 4ull,  su);
        ss->b_gather_uni = tmv_pde_make_buf(dev, 16ull,                                uu);
        ss->b_compact    = tmv_pde_make_buf(dev, 512ull * 256ull * 4ull,               su);

        ss->stg.cap_bytes = 512ull * 8ull + 512ull * 256ull * 4ull;
        ss->stg.buf       = tmv_pde_make_buf(dev, ss->stg.cap_bytes, mu);

        ss->cbg_ac   = tmv_pde_bg5(ctx, bk->p_solid_copy, ss->b_cfg0, ss->b_nav, ss->b_pa, ss->b_pc, ss->b_meta);
        ss->bg_s0_ab = tmv_pde_bg5(ctx, bk->p_solid,      ss->b_cfg0, ss->b_nav, ss->b_pa, ss->b_pb, ss->b_meta);
        ss->bg_s1_bc = tmv_pde_bg5(ctx, bk->p_solid,      ss->b_cfg1, ss->b_nav, ss->b_pb, ss->b_pc, ss->b_meta);
        ss->bg_s2_ca = tmv_pde_bg5(ctx, bk->p_solid,      ss->b_cfg2, ss->b_nav, ss->b_pc, ss->b_pa, ss->b_meta);

        WGPUBindGroupEntry ge[4];
        memset(ge, 0, sizeof(ge));
        ge[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = ss->b_gather_uni, .offset = 0, .size = 16ull };
        ge[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = ss->b_nav,        .offset = 0, .size = WGPU_WHOLE_SIZE };
        ge[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = ss->b_pa,         .offset = 0, .size = WGPU_WHOLE_SIZE };
        ge[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = ss->b_compact,    .offset = 0, .size = WGPU_WHOLE_SIZE };
        WGPUBindGroupDescriptor gbgd = { .layout = bk->bgl_gather, .entryCount = 4, .entries = ge };
        ss->bg_gather_a = wgpuDeviceCreateBindGroup(dev, &gbgd);

        if (!ss->cbg_ac || !ss->bg_s0_ab || !ss->bg_s1_bc || !ss->bg_s2_ca || !ss->bg_gather_a || !ss->stg.buf) {
            return 0;
        }
    }

    bk->ready = 1;
    return 1;
}

static void tmv_pde_destroy_stage(TmvAsyncStage* stg) {
    if (stg && stg->buf) {
        wgpuBufferRelease(stg->buf);
        stg->buf = NULL;
    }
}

static void tmv_pde_destroy_bank_impl(TmvPdeGpuBank* bk) {
    if (!bk) return;
    if (bk->acou.bg_s0_ab) wgpuBindGroupRelease(bk->acou.bg_s0_ab);
    if (bk->acou.bg_s1_ba) wgpuBindGroupRelease(bk->acou.bg_s1_ba);
    if (bk->acou.b_cfg0)   wgpuBufferRelease(bk->acou.b_cfg0);
    if (bk->acou.b_cfg1)   wgpuBufferRelease(bk->acou.b_cfg1);
    if (bk->acou.b_nav)    wgpuBufferRelease(bk->acou.b_nav);
    if (bk->acou.b_pa)     wgpuBufferRelease(bk->acou.b_pa);
    if (bk->acou.b_pb)     wgpuBufferRelease(bk->acou.b_pb);
    if (bk->acou.b_meta)   wgpuBufferRelease(bk->acou.b_meta);
    tmv_pde_destroy_stage(&bk->acou.stg);

    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if (as->bg_ab)      wgpuBindGroupRelease(as->bg_ab);
        if (as->bg_ba)      wgpuBindGroupRelease(as->bg_ba);
        if (as->bg_post_a)  wgpuBindGroupRelease(as->bg_post_a);
        if (as->bg_post_b)  wgpuBindGroupRelease(as->bg_post_b);
        if (as->bg_arc)     wgpuBindGroupRelease(as->bg_arc);
        if (as->bg_pack_a)  wgpuBindGroupRelease(as->bg_pack_a);
        if (as->bg_pack_b)  wgpuBindGroupRelease(as->bg_pack_b);
        if (as->b_cfg)      wgpuBufferRelease(as->b_cfg);
        if (as->b_nav)      wgpuBufferRelease(as->b_nav);
        if (as->b_pa)       wgpuBufferRelease(as->b_pa);
        if (as->b_pb)       wgpuBufferRelease(as->b_pb);
        if (as->b_meta)     wgpuBufferRelease(as->b_meta);
        if (as->b_dyn_own)  wgpuBufferRelease(as->b_dyn_own);
        if (as->b_arc)      wgpuBufferRelease(as->b_arc);
        if (as->b_post_uni) wgpuBufferRelease(as->b_post_uni);
        if (as->b_post_out) wgpuBufferRelease(as->b_post_out);
        if (as->b_compact)  wgpuBufferRelease(as->b_compact);
        if (as->b_arc_uni)  wgpuBufferRelease(as->b_arc_uni);
        if (as->b_pack_uni) wgpuBufferRelease(as->b_pack_uni);
        tmv_pde_destroy_stage(&as->stg);
    }

    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
        TmvSolidGpuSess* ss = &bk->solid[i];
        if (ss->cbg_ac)       wgpuBindGroupRelease(ss->cbg_ac);
        if (ss->bg_s0_ab)     wgpuBindGroupRelease(ss->bg_s0_ab);
        if (ss->bg_s1_bc)     wgpuBindGroupRelease(ss->bg_s1_bc);
        if (ss->bg_s2_ca)     wgpuBindGroupRelease(ss->bg_s2_ca);
        if (ss->bg_gather_a)  wgpuBindGroupRelease(ss->bg_gather_a);
        if (ss->b_cfg0)       wgpuBufferRelease(ss->b_cfg0);
        if (ss->b_cfg1)       wgpuBufferRelease(ss->b_cfg1);
        if (ss->b_cfg2)       wgpuBufferRelease(ss->b_cfg2);
        if (ss->b_nav)        wgpuBufferRelease(ss->b_nav);
        if (ss->b_pa)         wgpuBufferRelease(ss->b_pa);
        if (ss->b_pb)         wgpuBufferRelease(ss->b_pb);
        if (ss->b_pc)         wgpuBufferRelease(ss->b_pc);
        if (ss->b_meta)       wgpuBufferRelease(ss->b_meta);
        if (ss->b_gather_uni) wgpuBufferRelease(ss->b_gather_uni);
        if (ss->b_compact)    wgpuBufferRelease(ss->b_compact);
        tmv_pde_destroy_stage(&ss->stg);
    }

    if (bk->p_f16_gather) wgpuComputePipelineRelease(bk->p_f16_gather);
    if (bk->pl_gather)    wgpuPipelineLayoutRelease(bk->pl_gather);
    if (bk->bgl_gather)   wgpuBindGroupLayoutRelease(bk->bgl_gather);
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

/* ============================================================================
 * Single-Encoder Compute Pass & Async Staging Recorder
 * ============================================================================ */

static void tmv_pde_encode_passes_impl(TmvPdeGpuBank* bk, WGPUCommandEncoder enc) {
    if (!bk || !bk->ready || !enc) return;
    int dispatches = 0;

    int any_work = (bk->acou.queued_steps > 0 && bk->acou.queued_na > 0);
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS && !any_work; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if ((as->queued_steps > 0 && as->queued_na > 0) || as->queued_arc_decay || as->queued_pack || as->queued_clear) {
            any_work = 1;
        }
    }
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS && !any_work; i++) {
        TmvSolidGpuSess* ss = &bk->solid[i];
        if (ss->queued_steps > 0 && ss->queued_na > 0) any_work = 1;
    }

    /* Zero `dyn_wrench` `[0..384)` before the compute pass for any stepping AtmosVolume */
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if (as->queued_steps > 0 && as->queued_na > 0) {
            wgpuCommandEncoderClearBuffer(enc, as->b_post_out, 0ull, 384ull * 4ull);
        }
    }

    if (any_work) {
        WGPUComputePassEncoder cpass = wgpuCommandEncoderBeginComputePass(enc, NULL);

        /* 1. `TmvAcousticPde` (`64^3` `:f16` `SSP-RK2`) */
        if (bk->acou.queued_steps > 0 && bk->acou.queued_na > 0) {
            uint32_t na = (uint32_t)bk->acou.queued_na;
            wgpuComputePassEncoderSetPipeline(cpass, bk->p_acou);
            for (int s = 0; s < bk->acou.queued_steps; s++) {
                wgpuComputePassEncoderSetBindGroup(cpass, 0, bk->acou.bg_s0_ab, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, bk->acou.bg_s1_ba, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                dispatches++;
            }
        }

        /* 2. `TmvAtmosPde` (`8 x 32^3` `:f32`) + `cs_atmos_arc_decay` + `cs_atmos_post` + zero-copy `cs_atmos_pack` */
        for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
            TmvAtmosGpuSess* as = &bk->atmos[i];
            if (as->queued_arc_decay) {
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_atmos_arc);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, as->bg_arc, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, 512u, 1u, 1u);
            }
            if (as->queued_steps > 0 && as->queued_na > 0) {
                uint32_t na = (uint32_t)as->queued_na;
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_atmos);
                for (int s = 0; s < as->queued_steps; s++) {
                    WGPUBindGroup bg = (as->gpu_ping == 0) ? as->bg_ab : as->bg_ba;
                    wgpuComputePassEncoderSetBindGroup(cpass, 0, bg, 0, NULL);
                    wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                    as->gpu_ping ^= 1;
                    dispatches++;
                }
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_atmos_post);
                WGPUBindGroup pbg = (as->gpu_ping == 0) ? as->bg_post_a : as->bg_post_b;
                wgpuComputePassEncoderSetBindGroup(cpass, 0, pbg, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            }
            if (as->queued_pack || as->queued_clear) {
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_atmos_pack);
                WGPUBindGroup kbg = (as->gpu_ping == 0) ? as->bg_pack_a : as->bg_pack_b;
                wgpuComputePassEncoderSetBindGroup(cpass, 0, kbg, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, 512u, 1u, 1u);
            }
        }

        /* 3. `TmvSolidPde` (`6 x 32^3` `:f16` `SSP-RK3`) + `cs_f16_gather` */
        for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
            TmvSolidGpuSess* ss = &bk->solid[i];
            if (ss->queued_steps > 0 && ss->queued_na > 0) {
                uint32_t na = (uint32_t)ss->queued_na;
                for (int s = 0; s < ss->queued_steps; s++) {
                    wgpuComputePassEncoderSetPipeline(cpass, bk->p_solid_copy);
                    wgpuComputePassEncoderSetBindGroup(cpass, 0, ss->cbg_ac, 0, NULL);
                    wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);

                    wgpuComputePassEncoderSetPipeline(cpass, bk->p_solid);
                    wgpuComputePassEncoderSetBindGroup(cpass, 0, ss->bg_s0_ab, 0, NULL);
                    wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                    wgpuComputePassEncoderSetBindGroup(cpass, 0, ss->bg_s1_bc, 0, NULL);
                    wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                    wgpuComputePassEncoderSetBindGroup(cpass, 0, ss->bg_s2_ca, 0, NULL);
                    wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
                    dispatches++;
                }
                wgpuComputePassEncoderSetPipeline(cpass, bk->p_f16_gather);
                wgpuComputePassEncoderSetBindGroup(cpass, 0, ss->bg_gather_a, 0, NULL);
                wgpuComputePassEncoderDispatchWorkgroups(cpass, na, 1u, 1u);
            }
        }

        wgpuComputePassEncoderEnd(cpass);
        wgpuComputePassEncoderRelease(cpass);
    }

    /* 4. Stage non-blocking DMA copies into any idle (`in_flight == 0`) `MapRead` buffers! */
    if (bk->acou.queued_steps > 0 && bk->acou.queued_na > 0 && !bk->acou.stg.in_flight) {
        TmvAsyncStage* stg = &bk->acou.stg;
        uint64_t mbytes = (uint64_t)bk->acou.queued_na * 8ull;
        wgpuCommandEncoderCopyBufferToBuffer(enc, bk->acou.b_meta, 0ull, stg->buf, 0ull, mbytes);
        stg->copy_bytes   = mbytes;
        stg->na           = bk->acou.queued_na;
        stg->epoch        = bk->acou.queued_epoch;
        memcpy(stg->act_bi,  bk->acou.queued_act, (size_t)stg->na * sizeof(int));
        memcpy(stg->act_pid, bk->acou.queued_pid, (size_t)stg->na * sizeof(int));
        stg->pending_kick = 1;
    }
    bk->acou.queued_steps = 0;
    bk->acou.queued_na    = 0;

    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        TmvAtmosGpuSess* as = &bk->atmos[i];
        if (as->queued_steps > 0 && as->queued_na > 0 && !as->stg.in_flight) {
            TmvAsyncStage* stg = &as->stg;
            uint32_t na     = (uint32_t)as->queued_na;
            uint64_t mbytes = (uint64_t)na * 8ull;
            uint64_t pbytes = (uint64_t)(384u + na * 4u) * 4ull;
            uint64_t fbytes = (uint64_t)na * 512ull * 4ull;
            stg->off_post   = mbytes;
            stg->off_fields = mbytes + pbytes;
            stg->copy_bytes = mbytes + pbytes + fbytes;
            wgpuCommandEncoderCopyBufferToBuffer(enc, as->b_meta,     0ull, stg->buf, 0ull,            mbytes);
            wgpuCommandEncoderCopyBufferToBuffer(enc, as->b_post_out, 0ull, stg->buf, stg->off_post,   pbytes);
            wgpuCommandEncoderCopyBufferToBuffer(enc, as->b_compact,  0ull, stg->buf, stg->off_fields, fbytes);
            stg->na           = (int)na;
            stg->epoch        = as->epoch;
            stg->scale_pa     = as->queued_scale_pa;
            stg->cell_size    = as->queued_cs;
            memcpy(stg->act_bi,  as->queued_act, (size_t)na * sizeof(int));
            memcpy(stg->act_pid, as->queued_pid, (size_t)na * sizeof(int));
            stg->pending_kick = 1;
        }
        as->queued_steps     = 0;
        as->queued_na        = 0;
        as->queued_pack      = 0;
        as->queued_clear     = 0;
        as->queued_arc_decay = 0;
    }

    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
        TmvSolidGpuSess* ss = &bk->solid[i];
        if (ss->queued_steps > 0 && ss->queued_na > 0 && !ss->stg.in_flight) {
            TmvAsyncStage* stg = &ss->stg;
            uint32_t na     = (uint32_t)ss->queued_na;
            uint64_t mbytes = (uint64_t)na * 8ull;
            uint64_t fbytes = (uint64_t)na * 256ull * 4ull;
            stg->off_fields = mbytes;
            stg->copy_bytes = mbytes + fbytes;
            wgpuCommandEncoderCopyBufferToBuffer(enc, ss->b_meta,    0ull, stg->buf, 0ull,            mbytes);
            wgpuCommandEncoderCopyBufferToBuffer(enc, ss->b_compact, 0ull, stg->buf, stg->off_fields, fbytes);
            stg->na           = (int)na;
            stg->epoch        = ss->epoch;
            memcpy(stg->act_bi,  ss->queued_act, (size_t)na * sizeof(int));
            memcpy(stg->act_pid, ss->queued_pid, (size_t)na * sizeof(int));
            stg->pending_kick = 1;
        }
        ss->queued_steps = 0;
        ss->queued_na    = 0;
    }

    bk->last_frame_dispatches = dispatches;
}

static void tmv_pde_kick_stage_map(TmvAsyncStage* stg) {
    if (!stg || !stg->pending_kick || stg->in_flight || !stg->buf || stg->copy_bytes == 0ull) return;
    stg->pending_kick = 0;
    stg->map_done     = 0;
    stg->map_ok       = 0;
    stg->in_flight    = 1;
    WGPUBufferMapCallbackInfo cb = {
        .mode      = WGPUCallbackMode_AllowSpontaneous,
        .callback  = tmv_on_pde_map_cb,
        .userdata1 = stg,
    };
    wgpuBufferMapAsync(stg->buf, WGPUMapMode_Read, 0ull, stg->copy_bytes, cb);
}

static void tmv_pde_kick_async_maps_impl(TmvPdeGpuBank* bk) {
    if (!bk || !bk->ready) return;
    tmv_pde_kick_stage_map(&bk->acou.stg);
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) tmv_pde_kick_stage_map(&bk->atmos[i].stg);
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) tmv_pde_kick_stage_map(&bk->solid[i].stg);
}

#endif /* TMBLAS_VOXELS_PDE_GPU_H */
