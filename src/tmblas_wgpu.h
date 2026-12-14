#ifndef TMBLAS_VOXELS_WGPU_H
#define TMBLAS_VOXELS_WGPU_H

#include <GLFW/glfw3.h>
#include "wgpu_render_helpers.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#define TMV_MAX_BLAS_GPU     128u
#define TMV_BLAS_TOPO_STR    16896ull   /* 128 u32 s1_occ (512B) + 4096 u32 dir (16384B) */
#define TMV_POOL_CAP_GPU     32768u
#define TMV_MAX_INSTS_GPU     128u
#define TMV_MAX_MLAS_GPU      2048u
#define TMV_TAYLOR_GRID_DIM   8u
#define TMV_TAYLOR_GRID_CELLS 512u
#define TMV_MLAS_NODES_BYTES  ((uint64_t)TMV_MAX_MLAS_GPU * 128ull)      /* 262144B (256 KB) */
#define TMV_TAYLOR_GRID_BYTES ((uint64_t)TMV_TAYLOR_GRID_CELLS * 128ull) /*  65536B ( 64 KB) */
#define TMV_MLAS_TOTAL_BYTES  (TMV_MLAS_NODES_BYTES + TMV_TAYLOR_GRID_BYTES) /* 327680B (320 KB) */
#define TMV_MAX_CWBVH_NODES   128u
#define TMV_MAX_CWBVH_PRIMS  128u
#define TMV_CWBVH_NODES_BYTES ((uint64_t)TMV_MAX_CWBVH_NODES * 80ull) /* 10240B */
#define TMV_CWBVH_TOTAL_BYTES (TMV_CWBVH_NODES_BYTES + (uint64_t)TMV_MAX_CWBVH_PRIMS * 4ull) /* 10752B */
#define TMV_MAX_DAG_NODES    65536u
#define TMV_MAX_DAG_CHILDS   2097152u
#define TMV_DAG_NODES_BYTES  ((uint64_t)TMV_MAX_DAG_NODES * 16ull)    /* 1048576B (1 MB) */
#define TMV_DAG_TOTAL_BYTES  (TMV_DAG_NODES_BYTES + (uint64_t)TMV_MAX_DAG_CHILDS * 4ull) /* 9437184B (9 MB) */
#define TMV_MAX_FLUID_PARCELS_GPU 16u
#define TMV_PARCEL_SLICE_BYTES    16384ull  /* 32x32 cells * 16B (vec4<u32> f16x2) */
#define TMV_PARCEL_STRIDE_BYTES   524288ull /* 32 Z-slices * 16 KB = 512 KB / parcel */
#define TMV_PARCELS_TOTAL_BYTES   ((uint64_t)TMV_MAX_FLUID_PARCELS_GPU * TMV_PARCEL_STRIDE_BYTES) /* 8 MB */
#define TMV_MAX_ACTIVE_BRICKS_GPU 4096u
#define TMV_ACTIVE_BRICKS_BYTES   ((uint64_t)TMV_MAX_ACTIVE_BRICKS_GPU * 16ull) /* 64 KB */
#define TMV_MAX_ATMOS_SLOTS_GPU   8u
#define TMV_ATMOS_SLOT_BYTES      262144ull /* 32^3 * vec2<u32> f16x2 = 256 KB / slot */
#define TMV_ATMOS_TOTAL_BYTES     ((uint64_t)TMV_MAX_ATMOS_SLOTS_GPU * TMV_ATMOS_SLOT_BYTES) /* 2 MB */
#define TMV_UNI_BYTES             368ull    /* 92 floats = 7 vec4 + 8 atmos_boxes + 8 atmos_irots */

/* ============================================================================
 * UI <-> Carp State Bridge
 * ============================================================================ */
static float g_tmv_shade_mode   = 0.0f; /* 0 = Lit + Fluids + Heat, 1 = FOLD_BIT & LOD, 2 = MLAS Field, 3 = Thermal & Phase, 4 = SS13 Pressure Isobars */
static float g_tmv_stamp_mat    = 3.0f; /* 1..8 material ID for RMB stamp */
static float g_tmv_brush_rad    = 3.0f; /* Voxel brush radius */
static float g_tmv_shadows      = 1.0f;
static float g_tmv_ao           = 0.90f;
static float g_tmv_tool_mode    = 0.0f; /* 0 = Carve/Stamp, 1 = Boulder/Kick, 2 = Fluid/Heat, 3 = Vortex/WaveCA, 4 = SS13 Atmos Pump/Plasma */
static float g_tmv_fluid_kind   = 0.0f; /* 0 = Water Glob (300 K), 1 = Magma Glob (1820 K) */
static float g_tmv_gas_kind     = 0.0f; /* 0 = Breathable Air (O2/N2), 3 = SS13 Volatile Purple Plasma */
static float g_tmv_sdf_smooth   = 1.0f; /* 1 = Smooth Sub-Voxel SDF (sdf_q8), 0 = Crisp 64-Tree Voxels */
static float g_tmv_atmos_xforms[64] = {0.0f};
static float g_tmv_atmos_max_kpa  = 0.0f;
static int   g_tmv_atmos_bricks   = 0;
static int   g_tmv_paused       = 0;
static int   g_tmv_mouse_over   = 0;
static int   g_tmv_pending_cmd  = 0;    /* 1..5 = Bookmarks, 6 = Lock, 7 = Reset, 8 = Throw Boulder, 9 = Force-Kick */
static float g_tmv_scroll_delta = 0.0f;
static float g_tmv_look_dx      = 0.0f;
static float g_tmv_look_dy      = 0.0f;
static int   g_tmv_ptr_locked   = 0;
static int   g_tmv_mouse_btns   = 0;    /* bit 0 = LMB, bit 1 = RMB */
static float g_tmv_mouse_ndc_x  = 0.0f;
static float g_tmv_mouse_ndc_y  = 0.0f;
static double g_tmv_last_hud_t  = 0.0;
static WGPUContext* g_tmv_active_ctx = NULL;

typedef struct TmvGPU {
    WGPUContext*        ctx;
    WGPUBindGroupLayout bgl_ren;
    WGPUPipelineLayout  pl_ren;
    WGPURenderPipeline  p_render;
    WGPUBindGroup       bg_ren;

    WGPUBindGroupLayout bgl_comp;
    WGPUPipelineLayout  pl_comp;
    WGPUComputePipeline p_comp_fluid;
    WGPUBindGroup       bg_comp;

    WGPUBuffer          uni_buf;
    WGPUBuffer          tlas_buf;
    WGPUBuffer          mlas_buf;
    WGPUBuffer          blas_topo_buf;
    WGPUBuffer          pool_hdr_buf;
    WGPUBuffer          pool_cell_buf;
    WGPUBuffer          cwbvh_buf;
    WGPUBuffer          dag_buf;
    WGPUBuffer          atmos_buf;

    WGPUBuffer          comp_uni_buf;
    WGPUBuffer          active_brick_buf;
    WGPUBuffer          parcel_cells_buf;
    uint32_t            num_active_fluid_bricks;
    uint32_t            comp_tick;
} TmvGPU;

#ifdef __EMSCRIPTEN__
static void tmv_notify_js_fatal(const char* raw_msg) {
    char clean[256];
    size_t j = 0;
    if (raw_msg) {
        for (size_t i = 0; raw_msg[i] != '\0' && j + 1 < sizeof(clean); i++) {
            char c = raw_msg[i];
            if (c == '\'' || c == '"' || c == '\\') c = ' ';
            else if (c == '\n' || c == '\r') c = ' ';
            clean[j++] = c;
        }
    }
    clean[j] = '\0';
    char js[360];
    snprintf(js, sizeof(js), "if(window.tmv_on_gpu_fatal)window.tmv_on_gpu_fatal('%s');",
             j > 0 ? clean : "WebGPU adapter or device unavailable");
    emscripten_run_script(js);
}
#endif

static void tmv_on_adapter(WGPURequestAdapterStatus status,
                           WGPUAdapter adapter,
                           WGPUStringView message,
                           void* userdata1, void* userdata2) {
    (void)userdata2;
    AdapterResult* r = (AdapterResult*)userdata1;
    r->adapter = (status == WGPURequestAdapterStatus_Success) ? adapter : NULL;
    if (!r->adapter) {
        if (message.data && message.length > 0) {
            char buf[256];
            size_t n = message.length < sizeof(buf) - 1 ? message.length : sizeof(buf) - 1;
            memcpy(buf, message.data, n);
            buf[n] = '\0';
            wgpu_set_error(buf);
            fprintf(stderr, "wgpu: adapter request failed: %s\n", buf);
        } else {
            wgpu_set_error("WebGPU adapter request returned null");
            fprintf(stderr, "wgpu: adapter request failed\n");
        }
    }
    r->done = 1;
}

static WGPUContext* tmv_create_context(void) {
    WGPUContext* ctx = (WGPUContext*)calloc(1, sizeof(WGPUContext));
    if (!ctx) return NULL;
    ctx->instance = wgpuCreateInstance(NULL);
    if (!ctx->instance) { free(ctx); return NULL; }

    AdapterResult ar = {0};
    WGPURequestAdapterCallbackInfo adapter_cb = {
        .mode = WGPUCallbackMode_AllowSpontaneous, .callback = tmv_on_adapter, .userdata1 = &ar,
    };
    WGPURequestAdapterOptions options = {
        .nextInChain = NULL,
#ifdef __EMSCRIPTEN__
        .featureLevel = WGPUFeatureLevel_Undefined,
        .backendType  = WGPUBackendType_Undefined,
#else
        .featureLevel = WGPUFeatureLevel_Core,
        .backendType  = WGPUBackendType_Vulkan,
#endif
        .powerPreference      = WGPUPowerPreference_HighPerformance,
        .forceFallbackAdapter = false,
    };
    wgpuInstanceRequestAdapter(ctx->instance, &options, adapter_cb);
#ifdef __EMSCRIPTEN__
    while (!ar.done) emscripten_sleep(10);
#else
    while (!ar.done) wgpuInstanceProcessEvents(ctx->instance);
#endif
    if (!ar.adapter) {
        ar.done = 0;
        options.powerPreference = WGPUPowerPreference_Undefined;
        wgpuInstanceRequestAdapter(ctx->instance, &options, adapter_cb);
#ifdef __EMSCRIPTEN__
        while (!ar.done) emscripten_sleep(10);
#else
        while (!ar.done) wgpuInstanceProcessEvents(ctx->instance);
#endif
    }
    if (!ar.adapter) {
#ifdef __EMSCRIPTEN__
        tmv_notify_js_fatal(wgpu_last_error());
#endif
        wgpuInstanceRelease(ctx->instance);
        free(ctx);
        return NULL;
    }
    ctx->adapter = ar.adapter;

    DeviceResult dr = {0};
    WGPUDeviceDescriptor dev_desc = {
        .nextInChain = NULL,
        .uncapturedErrorCallbackInfo = { .callback = on_device_error },
    };
    WGPURequestDeviceCallbackInfo dev_cb = {
        .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_device, .userdata1 = &dr,
    };
    wgpuAdapterRequestDevice(ctx->adapter, &dev_desc, dev_cb);
#ifdef __EMSCRIPTEN__
    while (!dr.done) emscripten_sleep(10);
#else
    while (!dr.done) wgpuInstanceProcessEvents(ctx->instance);
#endif
    if (!dr.device) {
#ifdef __EMSCRIPTEN__
        tmv_notify_js_fatal(wgpu_last_error());
#endif
        wgpuAdapterRelease(ctx->adapter);
        wgpuInstanceRelease(ctx->instance);
        free(ctx);
        return NULL;
    }
    ctx->device = dr.device;
    ctx->queue  = wgpuDeviceGetQueue(ctx->device);
    g_tmv_active_ctx = ctx;
    return ctx;
}

static WGPUBuffer tmv_make_buf(WGPUDevice dev, uint64_t size, WGPUBufferUsage flags) {
    WGPUBufferDescriptor bd = { .size = size, .usage = flags, .mappedAtCreation = false };
    return wgpuDeviceCreateBuffer(dev, &bd);
}

static TmvGPU* tmv_gpu_create(WGPUContext* ctx, const char* render_wgsl, const char* surf_fmt_str) {
    if (!ctx || !ctx->device) return NULL;
    TmvGPU* g = (TmvGPU*)calloc(1, sizeof(TmvGPU));
    g->ctx = ctx;

    WGPUShaderSourceWGSL wgsl_src = {
        .chain = { .sType = WGPUSType_ShaderSourceWGSL },
        .code  = { .data = render_wgsl, .length = strlen(render_wgsl) },
    };
    WGPUShaderModuleDescriptor smd = { .nextInChain = (WGPUChainedStruct*)&wgsl_src };
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(ctx->device, &smd);
    if (!sm) { free(g); return NULL; }

    g->uni_buf       = tmv_make_buf(ctx->device, 512ull, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    g->tlas_buf      = tmv_make_buf(ctx->device, (uint64_t)TMV_MAX_INSTS_GPU * 64ull, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->mlas_buf      = tmv_make_buf(ctx->device, TMV_MLAS_TOTAL_BYTES,                WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->blas_topo_buf = tmv_make_buf(ctx->device, (uint64_t)TMV_MAX_BLAS_GPU * TMV_BLAS_TOPO_STR, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->pool_hdr_buf  = tmv_make_buf(ctx->device, (uint64_t)TMV_POOL_CAP_GPU * 32ull,  WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    g->pool_cell_buf = tmv_make_buf(ctx->device, (uint64_t)TMV_POOL_CAP_GPU * 256ull, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    g->cwbvh_buf     = tmv_make_buf(ctx->device, TMV_CWBVH_TOTAL_BYTES,                WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->dag_buf       = tmv_make_buf(ctx->device, TMV_DAG_TOTAL_BYTES,                  WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->atmos_buf     = tmv_make_buf(ctx->device, TMV_ATMOS_TOTAL_BYTES,                WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);

    /* 1 Uniform + 8 ReadOnlyStorage = 9 bindings (`8 <= 8` WebGPU default storage buffer limit everywhere!) */
    WGPUBindGroupLayoutEntry entries[9];
    memset(entries, 0, sizeof(entries));
    entries[0].binding = 0;
    entries[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    entries[0].buffer.type = WGPUBufferBindingType_Uniform;
    entries[0].buffer.minBindingSize = TMV_UNI_BYTES;

    for (int i = 1; i < 9; i++) {
        entries[i].binding = (uint32_t)i;
        entries[i].visibility = WGPUShaderStage_Fragment;
        entries[i].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    }

    WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 9, .entries = entries };
    g->bgl_ren = wgpuDeviceCreateBindGroupLayout(ctx->device, &bgld);
    WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &g->bgl_ren };
    g->pl_ren = wgpuDeviceCreatePipelineLayout(ctx->device, &pld);

    WGPUTextureFormat fmt = (surf_fmt_str && strcmp(surf_fmt_str, "rgba8unorm") == 0)
        ? WGPUTextureFormat_RGBA8Unorm
        : WGPUTextureFormat_BGRA8Unorm;

    WGPUColorTargetState cts = { .format = fmt, .writeMask = WGPUColorWriteMask_All };
    WGPUFragmentState fs = {
        .module = sm,
        .entryPoint = { .data = "fs_main", .length = 7 },
        .targetCount = 1,
        .targets = &cts,
    };
    WGPURenderPipelineDescriptor rpd = {
        .layout = g->pl_ren,
        .vertex = { .module = sm, .entryPoint = { .data = "vs_main", .length = 7 } },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList },
        .multisample = { .count = 1, .mask = 0xFFFFFFFFu },
        .fragment = &fs,
    };
    g->p_render = wgpuDeviceCreateRenderPipeline(ctx->device, &rpd);
    wgpuShaderModuleRelease(sm);
    if (!g->p_render) { free(g); return NULL; }

    WGPUBindGroupEntry bge[9];
    memset(bge, 0, sizeof(bge));
    bge[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = g->uni_buf,       .offset = 0, .size = TMV_UNI_BYTES };
    bge[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = g->tlas_buf,      .offset = 0, .size = (uint64_t)TMV_MAX_INSTS_GPU * 64ull };
    bge[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = g->mlas_buf,      .offset = 0, .size = TMV_MLAS_TOTAL_BYTES };
    bge[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = g->blas_topo_buf, .offset = 0, .size = (uint64_t)TMV_MAX_BLAS_GPU * TMV_BLAS_TOPO_STR };
    bge[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = g->pool_hdr_buf,  .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 32ull };
    bge[5] = (WGPUBindGroupEntry){ .binding = 5, .buffer = g->pool_cell_buf, .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 256ull };
    bge[6] = (WGPUBindGroupEntry){ .binding = 6, .buffer = g->cwbvh_buf,     .offset = 0, .size = TMV_CWBVH_TOTAL_BYTES };
    bge[7] = (WGPUBindGroupEntry){ .binding = 7, .buffer = g->dag_buf,       .offset = 0, .size = TMV_DAG_TOTAL_BYTES };
    bge[8] = (WGPUBindGroupEntry){ .binding = 8, .buffer = g->atmos_buf,     .offset = 0, .size = TMV_ATMOS_TOTAL_BYTES };

    WGPUBindGroupDescriptor bgd = { .layout = g->bgl_ren, .entryCount = 9, .entries = bge };
    g->bg_ren = wgpuDeviceCreateBindGroup(ctx->device, &bgd);
    return g;
}

static int tmv_gpu_init_fluid_compute(TmvGPU* g, const char* compute_wgsl) {
    if (!g || !g->ctx || !g->ctx->device || !compute_wgsl) return 0;

    WGPUShaderSourceWGSL wgsl_src = {
        .chain = { .sType = WGPUSType_ShaderSourceWGSL },
        .code  = { .data = compute_wgsl, .length = strlen(compute_wgsl) },
    };
    WGPUShaderModuleDescriptor smd = { .nextInChain = (WGPUChainedStruct*)&wgsl_src };
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(g->ctx->device, &smd);
    if (!sm) return 0;

    g->comp_uni_buf     = tmv_make_buf(g->ctx->device, 64ull,                  WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    g->active_brick_buf = tmv_make_buf(g->ctx->device, TMV_ACTIVE_BRICKS_BYTES, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->parcel_cells_buf = tmv_make_buf(g->ctx->device, TMV_PARCELS_TOTAL_BYTES, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);

    /* 1 Uniform + 2 ReadOnlyStorage + 2 Storage (`read_write` into `pool_hdr_buf` & `pool_cell_buf`!) = 5 bindings */
    WGPUBindGroupLayoutEntry c_ent[5];
    memset(c_ent, 0, sizeof(c_ent));
    c_ent[0].binding = 0;
    c_ent[0].visibility = WGPUShaderStage_Compute;
    c_ent[0].buffer.type = WGPUBufferBindingType_Uniform;
    c_ent[0].buffer.minBindingSize = 32;

    c_ent[1].binding = 1;
    c_ent[1].visibility = WGPUShaderStage_Compute;
    c_ent[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;

    c_ent[2].binding = 2;
    c_ent[2].visibility = WGPUShaderStage_Compute;
    c_ent[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;

    c_ent[3].binding = 3;
    c_ent[3].visibility = WGPUShaderStage_Compute;
    c_ent[3].buffer.type = WGPUBufferBindingType_Storage;

    c_ent[4].binding = 4;
    c_ent[4].visibility = WGPUShaderStage_Compute;
    c_ent[4].buffer.type = WGPUBufferBindingType_Storage;

    WGPUBindGroupLayoutDescriptor c_bgld = { .entryCount = 5, .entries = c_ent };
    g->bgl_comp = wgpuDeviceCreateBindGroupLayout(g->ctx->device, &c_bgld);
    WGPUPipelineLayoutDescriptor c_pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &g->bgl_comp };
    g->pl_comp = wgpuDeviceCreatePipelineLayout(g->ctx->device, &c_pld);

    WGPUComputePipelineDescriptor cpd = {
        .layout  = g->pl_comp,
        .compute = {
            .module     = sm,
            .entryPoint = { .data = "cs_fluid_bricks", .length = 15 },
        },
    };
    g->p_comp_fluid = wgpuDeviceCreateComputePipeline(g->ctx->device, &cpd);
    wgpuShaderModuleRelease(sm);
    if (!g->p_comp_fluid) return 0;

    WGPUBindGroupEntry c_bge[5];
    memset(c_bge, 0, sizeof(c_bge));
    c_bge[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = g->comp_uni_buf,     .offset = 0, .size = 32 };
    c_bge[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = g->active_brick_buf, .offset = 0, .size = TMV_ACTIVE_BRICKS_BYTES };
    c_bge[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = g->parcel_cells_buf, .offset = 0, .size = TMV_PARCELS_TOTAL_BYTES };
    c_bge[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = g->pool_hdr_buf,     .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 32ull };
    c_bge[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = g->pool_cell_buf,    .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 256ull };

    WGPUBindGroupDescriptor c_bgd = { .layout = g->bgl_comp, .entryCount = 5, .entries = c_bge };
    g->bg_comp = wgpuDeviceCreateBindGroup(g->ctx->device, &c_bgd);
    return g->bg_comp ? 1 : 0;
}

static void tmv_upload_fluid_parcel_slab(TmvGPU* g, int parcel_slot, int z0, int zcount, const uint32_t* slab_words) {
    if (!g || !g->parcel_cells_buf || !slab_words || zcount <= 0) return;
    if (parcel_slot < 0 || (uint32_t)parcel_slot >= TMV_MAX_FLUID_PARCELS_GPU) return;
    if (z0 < 0 || z0 >= 32) return;
    int zc = (z0 + zcount > 32) ? (32 - z0) : zcount;
    if (zc <= 0) return;
    uint64_t off   = (uint64_t)parcel_slot * TMV_PARCEL_STRIDE_BYTES + (uint64_t)z0 * TMV_PARCEL_SLICE_BYTES;
    uint64_t bytes = (uint64_t)zc * TMV_PARCEL_SLICE_BYTES;
    wgpuQueueWriteBuffer(g->ctx->queue, g->parcel_cells_buf, off, slab_words, bytes);
}

static void tmv_set_active_fluid_bricks(TmvGPU* g, const uint32_t* brick_words, int num_bricks) {
    if (!g) return;
    uint32_t nb = (num_bricks > 0) ? (uint32_t)num_bricks : 0u;
    if (nb > TMV_MAX_ACTIVE_BRICKS_GPU) nb = TMV_MAX_ACTIVE_BRICKS_GPU;
    g->num_active_fluid_bricks = nb;
    if (!g->p_comp_fluid || !g->comp_uni_buf || !g->active_brick_buf || nb == 0u) return;

    if (brick_words) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->active_brick_buf, 0ull, brick_words, (uint64_t)nb * 16ull);
    }
    g->comp_tick++;
    struct {
        uint32_t num_bricks;
        uint32_t tick;
        float    tau_water;
        float    tau_magma;
        float    c_smag;
        float    g_cohesion;
        float    pad0;
        float    pad1;
    } cuni = { nb, g->comp_tick, 0.54f, 0.92f, 0.10f, 0.018f, 0.0f, 0.0f };
    wgpuQueueWriteBuffer(g->ctx->queue, g->comp_uni_buf, 0ull, &cuni, 32ull);
}

static void tmv_encode_fluid_compute_pass(TmvGPU* g, WGPUCommandEncoder enc) {
    if (!g || !enc || !g->p_comp_fluid || !g->bg_comp || g->num_active_fluid_bricks == 0u) return;
    WGPUComputePassEncoder cpass = wgpuCommandEncoderBeginComputePass(enc, NULL);
    wgpuComputePassEncoderSetPipeline(cpass, g->p_comp_fluid);
    wgpuComputePassEncoderSetBindGroup(cpass, 0, g->bg_comp, 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(cpass, g->num_active_fluid_bricks, 1u, 1u);
    wgpuComputePassEncoderEnd(cpass);
    wgpuComputePassEncoderRelease(cpass);
}

static void tmv_upload_blas_topo(TmvGPU* g, int blas_id, const uint32_t* s1_ptr, const uint32_t* dir_ptr) {
    if (!g || blas_id < 0 || (uint32_t)blas_id >= TMV_MAX_BLAS_GPU) return;
    uint64_t base = (uint64_t)blas_id * TMV_BLAS_TOPO_STR;
    wgpuQueueWriteBuffer(g->ctx->queue, g->blas_topo_buf, base,          s1_ptr,  512ull);
    wgpuQueueWriteBuffer(g->ctx->queue, g->blas_topo_buf, base + 512ull, dir_ptr, 16384ull);
}

static void tmv_upload_pool(TmvGPU* g, const uint32_t* hdr_ptr, const uint32_t* cell_ptr, int cap_slots) {
    if (!g || cap_slots <= 0) return;
    uint64_t n = ((uint32_t)cap_slots < TMV_POOL_CAP_GPU) ? (uint64_t)cap_slots : (uint64_t)TMV_POOL_CAP_GPU;
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_hdr_buf,  0, hdr_ptr,  n * 32ull);
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_cell_buf, 0, cell_ptr, n * 256ull);
}

static void tmv_upload_pool_slot(TmvGPU* g, int slot, const uint32_t* hdr_base, const uint32_t* cell_base) {
    if (!g || slot <= 0 || (uint32_t)slot >= TMV_POOL_CAP_GPU || !hdr_base || !cell_base) return;
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_hdr_buf,  (uint64_t)slot * 32ull,  hdr_base  + (size_t)slot * 8u,  32ull);
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_cell_buf, (uint64_t)slot * 256ull, cell_base + (size_t)slot * 64u, 256ull);
}

static void tmv_upload_hashdag(TmvGPU* g, const uint32_t* nodes_ptr, int node_words, const uint32_t* child_ptr, int child_words) {
    if (!g) return;
    uint64_t nw = (node_words  > 0) ? (uint64_t)node_words  : 0ull;
    uint64_t cw = (child_words > 0) ? (uint64_t)child_words : 0ull;
    if (nw * 4ull > TMV_DAG_NODES_BYTES) nw = TMV_DAG_NODES_BYTES / 4ull;
    if (cw > TMV_MAX_DAG_CHILDS)         cw = TMV_MAX_DAG_CHILDS;
    if (nw > 0 && nodes_ptr) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->dag_buf, 0ull, nodes_ptr, nw * 4ull);
    }
    if (cw > 0 && child_ptr) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->dag_buf, TMV_DAG_NODES_BYTES, child_ptr, cw * 4ull);
    }
}

static void tmv_set_atmos_xform(const float* xf64, double max_kpa, int atmos_bricks) {
    if (xf64) memcpy(g_tmv_atmos_xforms, xf64, 64u * sizeof(float));
    g_tmv_atmos_max_kpa = (float)max_kpa;
    g_tmv_atmos_bricks  = atmos_bricks;
}

static void tmv_upload_atmos_vol(TmvGPU* g, int slot, const uint32_t* words65536) {
    if (!g || !g->atmos_buf || !words65536 || slot < 0 || (uint32_t)slot >= TMV_MAX_ATMOS_SLOTS_GPU) return;
    wgpuQueueWriteBuffer(g->ctx->queue, g->atmos_buf, (uint64_t)slot * TMV_ATMOS_SLOT_BYTES, words65536, TMV_ATMOS_SLOT_BYTES);
}

static void tmv_upload_cwbvh8(TmvGPU* g, const uint32_t* bvh_words, int num_nodes, const uint32_t* prim_words, int num_prims) {
    if (!g) return;
    uint64_t nn = (num_nodes > 0) ? (uint64_t)num_nodes : 0ull;
    uint64_t np = (num_prims > 0) ? (uint64_t)num_prims : 0ull;
    if (nn > TMV_MAX_CWBVH_NODES) nn = TMV_MAX_CWBVH_NODES;
    if (np > TMV_MAX_CWBVH_PRIMS) np = TMV_MAX_CWBVH_PRIMS;
    if (nn > 0 && bvh_words) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->cwbvh_buf, 0ull, bvh_words, nn * 80ull);
    }
    if (np > 0 && prim_words) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->cwbvh_buf, TMV_CWBVH_NODES_BYTES, prim_words, np * 4ull);
    }
}

static inline double tmv_fin(double v) {
    return isfinite(v) ? v : 0.0;
}

static void tmv_render_frame(
    TmvGPU* g,
    WGPURenderSurface* surf,
    const float* tlas_floats, int num_insts,
    const float* mlas_floats, int num_mlas,
    const float* taylor_floats, double tgrid_half_span,
    const uint32_t* bvh_words, int num_bvh_nodes,
    const uint32_t* bvh_prims, int num_bvh_prims,
    double fx, double fy, double fz,
    double rx, double ry, double rz,
    double ux, double uy, double uz,
    double tan_fov, double aspect, double time_sec,
    double cone_tan, int dag_nodes, int bounce_count, int fracture_count, int fluid_count, int lbm_bricks,
    double log10_scale, double g_const_cam, int locked_flag,
    double fps, const char* scale_str,
    int vis_pockets, int pool_used, int folded_bricks,
    double amb_gx, double amb_gy, double amb_gz
) {
    if (!g || !surf) return;

    int ni = (num_insts     < 0) ? 0 : ((num_insts     > (int)TMV_MAX_INSTS_GPU)   ? (int)TMV_MAX_INSTS_GPU   : num_insts);
    int nm = (num_mlas      < 0) ? 0 : ((num_mlas      > (int)TMV_MAX_MLAS_GPU)    ? (int)TMV_MAX_MLAS_GPU    : num_mlas);
    int nb = (num_bvh_nodes < 0) ? 0 : ((num_bvh_nodes > (int)TMV_MAX_CWBVH_NODES) ? (int)TMV_MAX_CWBVH_NODES : num_bvh_nodes);
    if (ni > 0 && tlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->tlas_buf, 0, tlas_floats, (size_t)ni * 64u);
    }
    if (nm > 0 && mlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, 0, mlas_floats, (size_t)nm * 128u);
    }
    if (taylor_floats && tgrid_half_span > 0.0) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, TMV_MLAS_NODES_BYTES, taylor_floats, (size_t)TMV_TAYLOR_GRID_BYTES);
    }
    tmv_upload_cwbvh8(g, bvh_words, nb, bvh_prims, num_bvh_prims);

    float uni[92];
    memset(uni, 0, sizeof(uni));
    uni[0]  = (float)fx;  uni[1]  = (float)fy;  uni[2]  = (float)fz;  uni[3]  = (float)tan_fov;
    uni[4]  = (float)rx;  uni[5]  = (float)ry;  uni[6]  = (float)rz;  uni[7]  = (float)aspect;
    uni[8]  = (float)ux;  uni[9]  = (float)uy;  uni[10] = (float)uz;  uni[11] = (float)time_sec;
    uni[12] = (float)ni;  uni[13] = (float)nm;  uni[14] = g_tmv_shade_mode; uni[15] = g_tmv_shadows;
    uni[16] = g_tmv_ao;   uni[17] = (float)log10_scale; uni[18] = (float)g_const_cam; uni[19] = (float)locked_flag;
    uni[20] = 0.48f;      uni[21] = 0.72f;      uni[22] = -0.50f;     uni[23] = g_tmv_sdf_smooth;
    uni[24] = (float)nb;  uni[25] = (float)cone_tan;    uni[26] = (float)dag_nodes;   uni[27] = (float)tgrid_half_span;
    memcpy(&uni[28], g_tmv_atmos_xforms, 64u * sizeof(float));
    wgpuQueueWriteBuffer(g->ctx->queue, g->uni_buf, 0, uni, TMV_UNI_BYTES);

    WGPUFrameState* frame = wgpu_begin_frame(surf, g->ctx);
    if (!frame) return;

    /* Dispatch `@workgroup_size(4, 4, 4)` Active-Brick `D3Q19` LBM + 27-Tap `sdf_q8` Compute Pass into VRAM `RingPool`! */
    tmv_encode_fluid_compute_pass(g, frame->encoder);
    g->num_active_fluid_bricks = 0u;

    WGPURenderPassColorAttachment ca = {
        .view       = frame->swapchain_view,
        .loadOp     = WGPULoadOp_Clear,
        .storeOp    = WGPUStoreOp_Store,
        .clearValue = { 0.012, 0.018, 0.032, 1.0 },
#ifndef __EMSCRIPTEN__
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
#endif
    };
#ifdef __EMSCRIPTEN__
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
#endif
    WGPURenderPassDescriptor rpd = { .colorAttachmentCount = 1, .colorAttachments = &ca };
    WGPURenderPassEncoder rpass = wgpuCommandEncoderBeginRenderPass(frame->encoder, &rpd);
    wgpuRenderPassEncoderSetPipeline(rpass, g->p_render);
    wgpuRenderPassEncoderSetBindGroup(rpass, 0, g->bg_ren, 0, NULL);
    wgpuRenderPassEncoderDraw(rpass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(rpass);
    wgpuRenderPassEncoderRelease(rpass);

    wgpu_end_frame(frame, surf, g->ctx);
    wgpu_frame_free(frame);

#ifdef __EMSCRIPTEN__
    double now = glfwGetTime();
    if (now - g_tmv_last_hud_t >= 0.07) {
        g_tmv_last_hud_t = now;
        char js[768];
        snprintf(js, sizeof(js),
                 "if(window.tmv_on_stats)window.tmv_on_stats(%.1f,'%s',%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.1f,%d,%d,%.5f);",
                 tmv_fin(fps), scale_str ? scale_str : "1.0e+0 m",
                 vis_pockets, ni, nb, nm, pool_used, folded_bricks, dag_nodes,
                 bounce_count, fracture_count, fluid_count, lbm_bricks, (int)roundf(tmv_fin(g_tmv_tool_mode)), locked_flag,
                 (int)roundf(tmv_fin(g_tmv_sdf_smooth)),
                 tmv_fin(amb_gx), tmv_fin(amb_gy), tmv_fin(amb_gz),
                 tmv_fin((double)g_tmv_atmos_max_kpa), g_tmv_atmos_bricks, (int)roundf(tmv_fin(g_tmv_shade_mode)),
                 tmv_fin(log10_scale));
        emscripten_run_script(js);
    }
#else
    (void)fracture_count; (void)fluid_count; (void)lbm_bricks;
    (void)fps; (void)scale_str; (void)vis_pockets; (void)pool_used;
    (void)folded_bricks; (void)amb_gx; (void)amb_gy; (void)amb_gz;
#endif
}

/* ============================================================================
 * Input Helpers & Emscripten JS Bridge
 * ============================================================================ */
static void tmv_scroll_cb(GLFWwindow* w, double xoff, double yoff) {
    (void)w; (void)xoff;
    if (!g_tmv_mouse_over) g_tmv_scroll_delta += (float)yoff;
}

static void tmv_install_callbacks(GLFWwindow* win) {
    glfwSetScrollCallback(win, tmv_scroll_cb);
}

static float  tmv_consume_scroll(void)  { float s = g_tmv_scroll_delta; g_tmv_scroll_delta = 0.0f; return s; }
static float  tmv_consume_look_dx(void) { float v = g_tmv_look_dx; g_tmv_look_dx = 0.0f; return v; }
static float  tmv_consume_look_dy(void) { float v = g_tmv_look_dy; g_tmv_look_dy = 0.0f; return v; }
static int    tmv_consume_cmd(void)     { int c = g_tmv_pending_cmd; g_tmv_pending_cmd = 0; return c; }
static int    tmv_pointer_locked(void)  { return g_tmv_ptr_locked; }
static int    tmv_js_mouse_btns(void)   { return g_tmv_mouse_btns; }
static int    tmv_ui_mouse_over(void)   { return g_tmv_ptr_locked ? 0 : g_tmv_mouse_over; }
static int    tmv_stamp_mat(void)       { return (int)roundf(g_tmv_stamp_mat); }
static double tmv_brush_rad(void)       { return (double)g_tmv_brush_rad; }
static int    tmv_tool_mode(void)       { return (int)roundf(g_tmv_tool_mode); }
static int    tmv_fluid_kind(void)      { return (int)roundf(g_tmv_fluid_kind); }
static int    tmv_gas_kind(void)        { return (int)roundf(g_tmv_gas_kind); }
static int    tmv_is_paused(void)       { return g_tmv_paused; }
static double tmv_mouse_ndc_x(void)     { return (double)g_tmv_mouse_ndc_x; }
static double tmv_mouse_ndc_y(void)     { return (double)g_tmv_mouse_ndc_y; }
static void   tmv_cycle_shade(void)     { g_tmv_shade_mode = fmodf(g_tmv_shade_mode + 1.0f, 5.0f); }
static void   tmv_cycle_tool(void)      { g_tmv_tool_mode  = fmodf(g_tmv_tool_mode  + 1.0f, 8.0f); }
static void   tmv_toggle_sdf(void)      { g_tmv_sdf_smooth = (g_tmv_sdf_smooth > 0.5f) ? 0.0f : 1.0f; }
static void   tmv_toggle_pause(void)    { g_tmv_paused = !g_tmv_paused; }

static int tmv_key_down(GLFWwindow* w, int key) {
    return ((!g_tmv_mouse_over || g_tmv_ptr_locked) && glfwGetKey(w, key) == GLFW_PRESS) ? 1 : 0;
}

#ifdef __EMSCRIPTEN__
static int g_tmv_req_w = 0;
static int g_tmv_req_h = 0;

EMSCRIPTEN_KEEPALIVE
void tmv_set_param(int id, float val) {
    switch (id) {
        case 0:  g_tmv_shade_mode    = val; break;
        case 1:  g_tmv_stamp_mat     = val; break;
        case 2:  g_tmv_brush_rad     = val; break;
        case 3:  g_tmv_shadows       = val; break;
        case 4:  g_tmv_ao            = val; break;
        case 5:  g_tmv_tool_mode     = val; break;
        case 6:  g_tmv_fluid_kind    = val; break;
        case 7:  g_tmv_paused        = (val > 0.5f) ? 1 : 0; break;
        case 8:  g_tmv_mouse_over    = (val > 0.5f) ? 1 : 0; break;
        case 9:  g_tmv_scroll_delta += val; break;
        case 10: g_tmv_sdf_smooth    = (val > 0.5f) ? 1.0f : 0.0f; break;
        case 11: g_tmv_gas_kind      = val; break;
        case 13: g_tmv_look_dx      += val; break;
        case 14: g_tmv_look_dy      += val; break;
        case 15: g_tmv_ptr_locked    = (val > 0.5f) ? 1 : 0; break;
        case 16: g_tmv_mouse_btns    = (int)roundf(val); break;
        case 17: g_tmv_mouse_ndc_x   = val; break;
        case 18: g_tmv_mouse_ndc_y   = val; break;
        default: break;
    }
}

EMSCRIPTEN_KEEPALIVE
void tmv_trigger_cmd(int cmd) { g_tmv_pending_cmd = cmd; }

EMSCRIPTEN_KEEPALIVE
void tmv_resize_canvas(int w, int h) { g_tmv_req_w = w; g_tmv_req_h = h; }

EMSCRIPTEN_KEEPALIVE
void tmv_shutdown_wgpu(void) {
    emscripten_cancel_main_loop();
    g_tmv_active_ctx = NULL;
}
#endif

static void tmv_poll_canvas_size(GLFWwindow* win, int* out_w, int* out_h) {
#ifdef __EMSCRIPTEN__
    if (g_tmv_req_w > 16 && g_tmv_req_h > 16) {
        glfwSetWindowSize(win, g_tmv_req_w, g_tmv_req_h);
        g_tmv_req_w = 0;
        g_tmv_req_h = 0;
    }
#endif
    glfwGetFramebufferSize(win, out_w, out_h);
}

#ifndef __EMSCRIPTEN__
static int tmv_headless_draw_verify(
    TmvGPU* g,
    const float* tlas_floats, int num_insts,
    const float* mlas_floats, int num_mlas,
    const float* taylor_floats, double tgrid_half_span,
    const uint32_t* bvh_words, int num_bvh_nodes,
    const uint32_t* bvh_prims, int num_bvh_prims,
    int dag_nodes
) {
    if (!g || !g->ctx || !g->ctx->device || !g->p_render) return 0;
    int ni = (num_insts     < 0) ? 0 : ((num_insts     > (int)TMV_MAX_INSTS_GPU)   ? (int)TMV_MAX_INSTS_GPU   : num_insts);
    int nm = (num_mlas      < 0) ? 0 : ((num_mlas      > (int)TMV_MAX_MLAS_GPU)    ? (int)TMV_MAX_MLAS_GPU    : num_mlas);
    int nb = (num_bvh_nodes < 0) ? 0 : ((num_bvh_nodes > (int)TMV_MAX_CWBVH_NODES) ? (int)TMV_MAX_CWBVH_NODES : num_bvh_nodes);
    if (ni > 0 && tlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->tlas_buf, 0, tlas_floats, (size_t)ni * 64u);
    }
    if (nm > 0 && mlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, 0, mlas_floats, (size_t)nm * 128u);
    }
    if (taylor_floats && tgrid_half_span > 0.0) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, TMV_MLAS_NODES_BYTES, taylor_floats, (size_t)TMV_TAYLOR_GRID_BYTES);
    }
    tmv_upload_cwbvh8(g, bvh_words, nb, bvh_prims, num_bvh_prims);

    float uni[92];
    memset(uni, 0, sizeof(uni));
    uni[0]  = -0.25f; uni[1]  = -0.16f; uni[2]  = 0.95f; uni[3]  = 0.57735f;
    uni[4]  = 0.965f; uni[5]  = 0.0f;   uni[6]  = 0.26f; uni[7]  = 1.0f;
    uni[8]  = -0.04f; uni[9]  = 0.987f; uni[10] = 0.15f; uni[11] = 0.5f;
    uni[12] = (float)ni; uni[13] = (float)nm; uni[14] = g_tmv_shade_mode; uni[15] = 1.0f;
    uni[16] = 0.90f;  uni[17] = 0.0f;   uni[18] = 1.0f;  uni[19] = 0.0f;
    uni[20] = 0.48f;  uni[21] = 0.72f;  uni[22] = -0.50f; uni[23] = 1.0f;
    uni[24] = (float)nb; uni[25] = 0.018f; uni[26] = (float)dag_nodes; uni[27] = (float)tgrid_half_span;
    memcpy(&uni[28], g_tmv_atmos_xforms, 64u * sizeof(float));
    wgpuQueueWriteBuffer(g->ctx->queue, g->uni_buf, 0, uni, TMV_UNI_BYTES);

    WGPUTextureDescriptor td;
    memset(&td, 0, sizeof(td));
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ .width = 64, .height = 64, .depthOrArrayLayers = 1 };
    td.format = WGPUTextureFormat_BGRA8Unorm;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    WGPUTexture tex = wgpuDeviceCreateTexture(g->ctx->device, &td);
    if (!tex) return 0;
    WGPUTextureView view = wgpuTextureCreateView(tex, NULL);
    if (!view) { wgpuTextureRelease(tex); return 0; }

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    tmv_encode_fluid_compute_pass(g, enc);
    g->num_active_fluid_bricks = 0u;
    WGPURenderPassColorAttachment ca = {
        .view       = view,
        .loadOp     = WGPULoadOp_Clear,
        .storeOp    = WGPUStoreOp_Store,
        .clearValue = { 0.012, 0.018, 0.032, 1.0 },
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
    };
    WGPURenderPassDescriptor rpd = { .colorAttachmentCount = 1, .colorAttachments = &ca };
    WGPURenderPassEncoder rpass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(rpass, g->p_render);
    wgpuRenderPassEncoderSetBindGroup(rpass, 0, g->bg_ren, 0, NULL);
    wgpuRenderPassEncoderDraw(rpass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(rpass);
    wgpuRenderPassEncoderRelease(rpass);

    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g->ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuInstanceProcessEvents(g->ctx->instance);

    wgpuTextureViewRelease(view);
    wgpuTextureRelease(tex);
    return 1;
}

static int tmv_verify_fluid_compute_readback(TmvGPU* g, int ring_pool_pid, uint32_t* out_hdr8, uint32_t* out_cells64) {
    if (!g || !g->ctx || !g->ctx->device || !g->p_comp_fluid || ring_pool_pid <= 0 ||
        (uint32_t)ring_pool_pid >= TMV_POOL_CAP_GPU || !out_hdr8 || !out_cells64) {
        return 0;
    }
    if (g->num_active_fluid_bricks == 0u) return 0;

    WGPUBuffer staging = tmv_make_buf(g->ctx->device, 288ull, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    if (!staging) return 0;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    tmv_encode_fluid_compute_pass(g, enc);
    wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_hdr_buf,  (uint64_t)ring_pool_pid * 32ull,  staging, 0ull,  32ull);
    wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_cell_buf, (uint64_t)ring_pool_pid * 256ull, staging, 32ull, 256ull);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g->ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuDevicePoll(g->ctx->device, 1, NULL);

    MapResult mr = {0};
    WGPUBufferMapCallbackInfo map_cb = {
        .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_map, .userdata1 = &mr,
    };
    wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, 288ull, map_cb);
    while (!mr.done) wgpuInstanceProcessEvents(g->ctx->instance);

    const uint8_t* mapped = (const uint8_t*)wgpuBufferGetMappedRange(staging, 0, 288ull);
    if (!mapped) {
        wgpuBufferRelease(staging);
        return 0;
    }
    memcpy(out_hdr8,    mapped,        32u);
    memcpy(out_cells64, mapped + 32u, 256u);
    wgpuBufferUnmap(staging);
    wgpuBufferRelease(staging);
    return 1;
}

static void tmv_gpu_destroy_verify(TmvGPU* g, WGPUContext* ctx) {
    if (g) {
        if (g->bg_comp)          wgpuBindGroupRelease(g->bg_comp);
        if (g->p_comp_fluid)     wgpuComputePipelineRelease(g->p_comp_fluid);
        if (g->pl_comp)          wgpuPipelineLayoutRelease(g->pl_comp);
        if (g->bgl_comp)         wgpuBindGroupLayoutRelease(g->bgl_comp);
        if (g->comp_uni_buf)     wgpuBufferRelease(g->comp_uni_buf);
        if (g->active_brick_buf) wgpuBufferRelease(g->active_brick_buf);
        if (g->parcel_cells_buf) wgpuBufferRelease(g->parcel_cells_buf);
        if (g->bg_ren)           wgpuBindGroupRelease(g->bg_ren);
        if (g->p_render)         wgpuRenderPipelineRelease(g->p_render);
        if (g->pl_ren)           wgpuPipelineLayoutRelease(g->pl_ren);
        if (g->bgl_ren)          wgpuBindGroupLayoutRelease(g->bgl_ren);
        if (g->uni_buf)          wgpuBufferRelease(g->uni_buf);
        if (g->tlas_buf)         wgpuBufferRelease(g->tlas_buf);
        if (g->mlas_buf)         wgpuBufferRelease(g->mlas_buf);
        if (g->blas_topo_buf)    wgpuBufferRelease(g->blas_topo_buf);
        if (g->pool_hdr_buf)     wgpuBufferRelease(g->pool_hdr_buf);
        if (g->pool_cell_buf)    wgpuBufferRelease(g->pool_cell_buf);
        if (g->cwbvh_buf)        wgpuBufferRelease(g->cwbvh_buf);
        if (g->dag_buf)          wgpuBufferRelease(g->dag_buf);
        if (g->atmos_buf)        wgpuBufferRelease(g->atmos_buf);
        free(g);
    }
    if (ctx) {
        if (ctx->queue)    wgpuQueueRelease(ctx->queue);
        if (ctx->device)   wgpuDeviceRelease(ctx->device);
        if (ctx->adapter)  wgpuAdapterRelease(ctx->adapter);
        if (ctx->instance) wgpuInstanceRelease(ctx->instance);
        free(ctx);
    }
}
#endif

#endif /* TMBLAS_VOXELS_WGPU_H */
