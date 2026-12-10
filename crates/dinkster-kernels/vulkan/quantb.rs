//! Quantized linear layers: INT8 Hadamard ("ConvRot") activation and weight quantizers, the INT8
//! dequantizing epilogue and fused INT8 GEMM, fused single-row GEMVs, FP8/NVFP4 activation
//! quantizers and the offline NVFP4/W4A8 weight quantizers (`kernels.cu` sections 5 and 8,
//! `quant4.cu`, `ck/ops/int8_linear.cu`, `ck/ops/cutlass_gemm_int8.cu`).
//!
//! The tensor-core GEMMs `dk_nvfp4_gemm`, `dk_w4a8_mma_gemm` and `dk_nvfp4_w4a16_mma_gemm` report
//! themselves unavailable (`false`); their callers then dequantize weight tiles and run a dense
//! GEMM, or for W4A8 unpack to INT8 and use `launch_cutlass_int8_dequant`, which runs here as a
//! portable fused INT8 GEMM. The fused GGUF GEMV lives with the GGUF decoder in `quanta.rs`.

use super::shaders::{
    QB_CR64, QB_EPI, QB_FP8_ABSMAX, QB_FP8_QUANT, QB_FP8_RESET, QB_FP8_STATIC, QB_GEMV_BF16,
    QB_GEMV_FP8, QB_GEMV_MXFP8, QB_GEMV_NVFP4, QB_GEMV_W4A8, QB_HADQ, QB_I8GEMM, QB_I8GEMV,
    QB_NVFP4_ACT, QB_NVFP4_W, QB_ROTW, QB_W4A8_W,
};
use super::{addr, elems, launch, rows, stream, DT_BF16, DT_F16, DT_F32};
use dinkster_hal::vulkan::{Kernel, Stream, MAX_GROUPS};
use std::ffi::c_void;

/// Arguments of the row quantizers (`QB_HADQ`, `QB_ROTW`, `QB_CR64`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RowArgs {
    x: u64,
    w: u64,
    q: u64,
    sc: u64,
    m: u64,
    k: u64,
    seed: u64,
    group: i32,
    act: i32,
    dt: i32,
    flags: i32,
    eps: f32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct I8GemvArgs {
    x: u64,
    w: u64,
    wq: u64,
    ws: u64,
    bias: u64,
    resid: u64,
    out: u64,
    n: i32,
    k: i32,
    act: i32,
    dt: i32,
    dt_out: i32,
    flags: i32,
    eps: f32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EpiArgs {
    c: u64,
    rs: u64,
    ws: u64,
    bias: u64,
    resid: u64,
    gate: u64,
    seg: u64,
    out: u64,
    m: u64,
    n: u64,
    mode: i32,
    dt: i32,
    flags: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmArgs {
    a: u64,
    b: u64,
    xs: u64,
    ws: u64,
    bias: u64,
    rscale: u64,
    resid: u64,
    d: u64,
    m: i32,
    n: i32,
    k: i32,
    dt: i32,
    flags: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvArgs {
    x: u64,
    aux: u64,
    w: u64,
    sc: u64,
    sc2: u64,
    bias: u64,
    resid: u64,
    out: u64,
    pqs: u64,
    smooth: u64,
    xact: u64,
    cb: u64,
    n: i32,
    k: i32,
    act: i32,
    flags: i32,
    group: i32,
    eps: f32,
    pad0: i32,
    pad1: i32,
}

/// Arguments of the activation and offline weight quantizers (field use per kernel in
/// `quantb.comp`).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct QuantArgs {
    x: u64,
    rms_w: u64,
    aux0: u64,
    aux1: u64,
    aux2: u64,
    q: u64,
    sf: u64,
    s2: u64,
    m: u64,
    m2: u64,
    k: u64,
    dt: i32,
    act: i32,
    flags: i32,
    eps: f32,
}

const GEMV_AUX: i32 = 1;
const GEMV_BIAS: i32 = 2;
const GEMV_RES: i32 = 4;
const GEMV_PQS: i32 = 8;
const GEMV_SMOOTH: i32 = 16;
const GEMV_XACT: i32 = 32;
const GEMV_WS_SCALAR: i32 = 64;
const GEMV_VEC: i32 = 128;

/// `p` or the null page, recording presence in `flags` under `bit`.
fn opt_ptr(s: &Stream, p: u64, bit: i32, flags: &mut i32) -> u64 {
    if p != 0 {
        *flags |= bit;
    }
    s.or_null_page(p)
}

/// The `dtype_code` convention of `int8_linear.cu` and `cutlass_gemm_int8.cu`.
fn ck_dtype(code: i32) -> Option<i32> {
    match code {
        0 => Some(DT_F32),
        1 => Some(DT_F16),
        2 => Some(DT_BF16),
        _ => None,
    }
}

/// `InputAct` codes of the fused GEMVs (0 none, 1 SwiGLU, 2 RMSNorm, 3 GELU-tanh) in the
/// activation-quantizer convention of the shaders (0 none, 1 GELU-tanh, 2 SwiGLU, 3 RMSNorm).
fn gemv_act(act_mode: i32) -> i32 {
    match act_mode {
        1 => 2,
        2 => 3,
        3 => 1,
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn row_quant(
    kernel: &'static Kernel,
    x: u64,
    w: u64,
    q: u64,
    sc: u64,
    m: i64,
    k: i64,
    seed: u64,
    group: i32,
    act: i32,
    dt: i32,
    extra_flags: i32,
    eps: f32,
    st: *mut c_void,
) {
    if m <= 0 {
        return;
    }
    let s = stream(st);
    let mut flags = extra_flags;
    let w = opt_ptr(s, w, 1, &mut flags);
    let args = RowArgs {
        x,
        w,
        q,
        sc,
        m: m as u64,
        k: k.max(0) as u64,
        seed,
        group,
        act,
        dt,
        flags,
        eps,
        pad: 0,
    };
    launch(s, kernel, &args, rows(m as u64));
}

pub unsafe fn dk_hadamard_quant_int8_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    q_out: *mut i8,
    row_scales: *mut f32,
    m: i64,
    k: i64,
    group_size: i32,
    act_mode: i32,
    rms_eps: f32,
    stream: *mut c_void,
) {
    row_quant(
        &QB_HADQ,
        addr(x_bf16),
        addr(rms_w_bf16),
        addr(q_out),
        addr(row_scales),
        m,
        k,
        0,
        group_size,
        act_mode,
        DT_BF16,
        0,
        rms_eps,
        stream,
    );
}

pub unsafe fn dk_hadamard_quant_int8_f16(
    x_f16: *const c_void,
    rms_w_f16: *const c_void,
    q_out: *mut i8,
    row_scales: *mut f32,
    m: i64,
    k: i64,
    group_size: i32,
    act_mode: i32,
    rms_eps: f32,
    stream: *mut c_void,
) {
    row_quant(
        &QB_HADQ,
        addr(x_f16),
        addr(rms_w_f16),
        addr(q_out),
        addr(row_scales),
        m,
        k,
        0,
        group_size,
        act_mode,
        DT_F16,
        0,
        rms_eps,
        stream,
    );
}

/// Rounds stochastically when `sr_seed != 0` with the same PCG noise per element index as the
/// CUDA kernel, so a seed gives the same INT8 weights on every backend (up to sums that land
/// within an FP32 rounding of an FP16 tie).
pub unsafe fn dk_rotate_quant_f32_to_i8(
    w_f32: *const f32,
    q_out: *mut i8,
    w_scales: *mut f32,
    n: i64,
    k: i64,
    group_size: i32,
    sr_seed: u64,
    stream: *mut c_void,
) {
    row_quant(
        &QB_ROTW,
        addr(w_f32),
        0,
        addr(q_out),
        addr(w_scales),
        n,
        k,
        sr_seed,
        group_size,
        0,
        DT_F32,
        0,
        0.0,
        stream,
    );
}

/// Panics on the arguments for which the CUDA launcher aborts the process.
pub unsafe fn launch_quantize_int8_rowwise_convrot64_kernel(
    input: *const c_void,
    output: *mut c_void,
    scales: *mut c_void,
    num_rows: i64,
    num_cols: i64,
    group_size: i32,
    input_dtype_code: i32,
    stochastic: bool,
    act_code: i32,
    seed: u64,
    act_weight: *const c_void,
    act_eps: f32,
    stream: *mut c_void,
) {
    if num_rows <= 0 || num_cols <= 0 {
        return;
    }
    assert!(
        group_size == 256,
        "convrot64 fused kernel only supports group_size 256"
    );
    assert!(
        num_cols % 256 == 0,
        "convrot64 fused kernel requires K divisible by 256"
    );
    assert!(
        num_cols <= i32::MAX as i64,
        "convrot64 fused kernel only supports K <= INT_MAX"
    );
    assert!(
        (0..=4).contains(&act_code),
        "convrot64 fused kernel: unsupported input activation code {act_code}"
    );
    assert!(
        act_code != 3 || !act_weight.is_null(),
        "convrot64 fused kernel: rms_norm activation requires a weight"
    );
    let dt = ck_dtype(input_dtype_code).unwrap_or_else(|| {
        panic!("convrot64 fused kernel: unsupported dtype code {input_dtype_code}")
    });
    row_quant(
        &QB_CR64,
        addr(input),
        addr(act_weight),
        addr(output),
        addr(scales),
        num_rows,
        num_cols,
        seed,
        group_size,
        act_code,
        dt,
        if stochastic { 2 } else { 0 },
        act_eps,
        stream,
    );
}

/// Returns false (the caller then quantizes and runs the GEMM path) for the shapes and codes
/// the CUDA launcher rejects.
pub unsafe fn dk_int8_gemv_convrot_fused(
    input: *const c_void,
    input_dtype_code: i32,
    act_code: i32,
    act_weight: *const c_void,
    act_eps: f32,
    weight: *const c_void,
    weight_scales: *const c_void,
    bias: *const c_void,
    has_bias: bool,
    output: *mut c_void,
    output_dtype_code: i32,
    n: i64,
    k: i64,
    weight_scale_size: i64,
    residual: *const c_void,
    stream: *mut c_void,
) -> bool {
    if n == 0 || k == 0 {
        return true;
    }
    let (Some(dt), Some(dt_out)) = (ck_dtype(input_dtype_code), ck_dtype(output_dtype_code)) else {
        return false;
    };
    if n < 0
        || k < 0
        || n > i32::MAX as i64
        || k > i32::MAX as i64
        || k % 256 != 0
        || addr(weight) & 15 != 0
        || (weight_scale_size != 1 && weight_scale_size != n)
        || !(0..=4).contains(&act_code)
        || (act_code == 3 && act_weight.is_null())
    {
        return false;
    }
    let s = self::stream(stream);
    let mut flags = if weight_scale_size == 1 { 8 } else { 0 };
    let w = opt_ptr(s, addr(act_weight), 1, &mut flags);
    let bias = opt_ptr(s, if has_bias { addr(bias) } else { 0 }, 2, &mut flags);
    let resid = opt_ptr(s, addr(residual), 4, &mut flags);
    let args = I8GemvArgs {
        x: addr(input),
        w,
        wq: addr(weight),
        ws: addr(weight_scales),
        bias,
        resid,
        out: addr(output),
        n: n as i32,
        k: k as i32,
        act: act_code,
        dt,
        dt_out,
        flags,
        eps: act_eps,
        pad: 0,
    };
    // Each workgroup repeats the input quantization, so a capped grid walks the row blocks.
    let blocks = (n as u64).div_ceil(8).min(512);
    launch(s, &QB_I8GEMV, &args, rows(blocks));
    true
}

#[allow(clippy::too_many_arguments)]
unsafe fn dequant_epilogue(
    c_i32: *const i32,
    row_scales: *const f32,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    bias_f32: *const f32,
    residual: *const c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    m: i64,
    n: i64,
    epilogue_mode: i32,
    dt: i32,
    st: *mut c_void,
) {
    if m <= 0 || n <= 0 {
        return;
    }
    let s = stream(st);
    let mut flags = (w_scale_is_scalar != 0) as i32;
    let args = EpiArgs {
        c: addr(c_i32),
        rs: addr(row_scales),
        ws: addr(w_scales),
        bias: opt_ptr(s, addr(bias_f32), 2, &mut flags),
        resid: opt_ptr(s, addr(residual), 4, &mut flags),
        gate: opt_ptr(s, addr(gate_or_scale), 8, &mut flags),
        seg: opt_ptr(s, addr(seg_ids), 16, &mut flags),
        out: addr(out),
        m: m as u64,
        n: n as u64,
        mode: epilogue_mode,
        dt,
        flags,
        pad: 0,
    };
    launch(s, &QB_EPI, &args, elems(m as u64 * n as u64));
}

pub unsafe fn dk_int8_dequant_epilogue_bf16(
    c_i32: *const i32,
    row_scales: *const f32,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    bias_f32: *const f32,
    residual: *const c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    m: i64,
    n: i64,
    epilogue_mode: i32,
    stream: *mut c_void,
) {
    dequant_epilogue(
        c_i32,
        row_scales,
        w_scales,
        w_scale_is_scalar,
        bias_f32,
        residual,
        gate_or_scale,
        seg_ids,
        out,
        m,
        n,
        epilogue_mode,
        DT_BF16,
        stream,
    );
}

pub unsafe fn dk_int8_dequant_epilogue_f16(
    c_i32: *const i32,
    row_scales: *const f32,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    bias_f32: *const f32,
    residual: *const c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    m: i64,
    n: i64,
    epilogue_mode: i32,
    stream: *mut c_void,
) {
    dequant_epilogue(
        c_i32,
        row_scales,
        w_scales,
        w_scale_is_scalar,
        bias_f32,
        residual,
        gate_or_scale,
        seg_ids,
        out,
        m,
        n,
        epilogue_mode,
        DT_F16,
        stream,
    );
}

/// Fused INT8 GEMM; false when the shape or output type is out of range.
#[allow(clippy::too_many_arguments)]
unsafe fn int8_gemm(
    a: u64,
    b: u64,
    xs: u64,
    ws: u64,
    bias: u64,
    residual: Option<(u64, u64)>,
    d: u64,
    m: i64,
    n: i64,
    k: i64,
    out_dtype_code: i32,
    st: *mut c_void,
) -> bool {
    let Some(dt) = ck_dtype(out_dtype_code) else {
        return false;
    };
    let lim = i32::MAX as i64;
    if m < 0 || n < 0 || k < 0 || m > lim || n > lim || k > lim {
        return false;
    }
    let n_tiles = (n as u64).div_ceil(64);
    if n_tiles > MAX_GROUPS as u64 {
        return false;
    }
    let m_tiles = (m as u64).div_ceil(64).min(MAX_GROUPS as u64);
    let s = stream(st);
    let mut flags = 0;
    let bias = opt_ptr(s, bias, 1, &mut flags);
    let (rscale, resid) = residual.unwrap_or((0, 0));
    if residual.is_some() {
        flags |= 2;
    }
    let args = GemmArgs {
        a,
        b,
        xs,
        ws,
        bias,
        rscale: s.or_null_page(rscale),
        resid: s.or_null_page(resid),
        d,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        dt,
        flags,
        pad: 0,
    };
    launch(s, &QB_I8GEMM, &args, [n_tiles as u32, m_tiles as u32, 1]);
    true
}

/// The Vulkan INT8 GEMMs need no split-K workspace.
#[allow(unused_variables)]
pub unsafe fn dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize) {}

/// `d = out(a @ b^T * xs[m] * ws[n] + bias[n])` with bias in the output type.
pub unsafe fn launch_cutlass_int8_dequant(
    a: *const c_void,
    b: *const c_void,
    xs: *const c_void,
    ws: *const c_void,
    bias: *const c_void,
    d: *mut c_void,
    m: i64,
    n: i64,
    k: i64,
    out_dtype_code: i32,
    stream: *mut c_void,
) -> bool {
    if m == 0 || n == 0 || k == 0 {
        return true;
    }
    int8_gemm(
        addr(a),
        addr(b),
        addr(xs),
        addr(ws),
        addr(bias),
        None,
        addr(d),
        m,
        n,
        k,
        out_dtype_code,
        stream,
    )
}

/// `d = out(resid + rscale[n] * out(a @ b^T * xs[m] * ws[n] + bias[n]))`.
pub unsafe fn launch_cutlass_int8_dequant_residual(
    a: *const c_void,
    b: *const c_void,
    xs: *const c_void,
    ws: *const c_void,
    bias: *const c_void,
    rscale: *const c_void,
    resid: *const c_void,
    d: *mut c_void,
    m: i64,
    n: i64,
    k: i64,
    out_dtype_code: i32,
    stream: *mut c_void,
) -> bool {
    if m == 0 || n == 0 {
        return true;
    }
    if k == 0 || rscale.is_null() || resid.is_null() {
        return false;
    }
    int8_gemm(
        addr(a),
        addr(b),
        addr(xs),
        addr(ws),
        addr(bias),
        Some((addr(rscale), addr(resid))),
        addr(d),
        m,
        n,
        k,
        out_dtype_code,
        stream,
    )
}

/// Records a single-row GEMV: `args` holds the pointers, the optional ones still raw.
unsafe fn gemv(kernel: &'static Kernel, mut a: GemvArgs, st: *mut c_void) {
    if a.n <= 0 || a.k <= 0 {
        return;
    }
    let s = stream(st);
    a.bias = opt_ptr(s, a.bias, GEMV_BIAS, &mut a.flags);
    a.resid = opt_ptr(s, a.resid, GEMV_RES, &mut a.flags);
    a.pqs = opt_ptr(s, a.pqs, GEMV_PQS, &mut a.flags);
    a.smooth = opt_ptr(s, a.smooth, GEMV_SMOOTH, &mut a.flags);
    if a.xact != 0 {
        a.flags |= GEMV_XACT;
    }
    a.sc = s.or_null_page(a.sc);
    a.sc2 = s.or_null_page(a.sc2);
    a.cb = s.or_null_page(a.cb);
    launch(s, kernel, &a, rows((a.n as u64).div_ceil(8)));
}

/// Gives the RMSNorm weight its presence bit and null-page fallback.
fn rms_weight(s: &Stream, p: u64, flags: &mut i32) -> u64 {
    opt_ptr(s, p, GEMV_AUX, flags)
}

pub unsafe fn dk_bf16_gemv_fused(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    weight_bf16: *const c_void,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    act_mode: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let mut flags = 0;
    if k & 7 == 0 && addr(weight_bf16) & 15 == 0 {
        flags |= GEMV_VEC;
    }
    let aux = rms_weight(self::stream(stream), addr(rms_w_bf16), &mut flags);
    let args = GemvArgs {
        x: addr(x_bf16),
        aux,
        w: addr(weight_bf16),
        bias: addr(bias_bf16),
        resid: addr(residual_bf16),
        out: addr(out_bf16),
        n,
        k,
        act: gemv_act(act_mode),
        flags,
        eps: rms_eps,
        ..Default::default()
    };
    gemv(&QB_GEMV_BF16, args, stream);
}

pub unsafe fn dk_fp8_gemv_fused_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    w_fp8: *const u8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    act_mode: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let mut flags = if w_scale_is_scalar != 0 {
        GEMV_WS_SCALAR
    } else {
        0
    };
    if k & 15 == 0 && addr(w_fp8) & 15 == 0 {
        flags |= GEMV_VEC;
    }
    let aux = rms_weight(self::stream(stream), addr(rms_w_bf16), &mut flags);
    let args = GemvArgs {
        x: addr(x_bf16),
        aux,
        w: addr(w_fp8),
        sc2: addr(w_scales),
        bias: addr(bias_bf16),
        resid: addr(residual_bf16),
        out: addr(out_bf16),
        n,
        k,
        act: gemv_act(act_mode),
        flags,
        eps: rms_eps,
        ..Default::default()
    };
    gemv(&QB_GEMV_FP8, args, stream);
}

pub unsafe fn dk_mxfp8_gemv_fused_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    w_e4m3: *const u8,
    scale_e8m0: *const u8,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    act_mode: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let mut flags = 0;
    if k & 15 == 0 && addr(w_e4m3) & 15 == 0 {
        flags |= GEMV_VEC;
    }
    let aux = rms_weight(self::stream(stream), addr(rms_w_bf16), &mut flags);
    let args = GemvArgs {
        x: addr(x_bf16),
        aux,
        w: addr(w_e4m3),
        sc: addr(scale_e8m0),
        bias: addr(bias_bf16),
        resid: addr(residual_bf16),
        out: addr(out_bf16),
        n,
        k,
        act: gemv_act(act_mode),
        flags,
        eps: rms_eps,
        ..Default::default()
    };
    gemv(&QB_GEMV_MXFP8, args, stream);
}

pub unsafe fn dk_nvfp4_gemv_fused_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    pre_quant_scale_bf16: *const c_void,
    smooth_scale_bf16: *const c_void,
    x_act_out_bf16: *mut c_void,
    w_fp4: *const u8,
    sfb_ue4m3: *const u8,
    w_scale2: *const f32,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    act_mode: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let mut flags = 0;
    if k & 31 == 0 && addr(w_fp4) & 15 == 0 {
        flags |= GEMV_VEC;
    }
    let aux = rms_weight(self::stream(stream), addr(rms_w_bf16), &mut flags);
    let args = GemvArgs {
        x: addr(x_bf16),
        aux,
        w: addr(w_fp4),
        sc: addr(sfb_ue4m3),
        sc2: addr(w_scale2),
        bias: addr(bias_bf16),
        resid: addr(residual_bf16),
        out: addr(out_bf16),
        pqs: addr(pre_quant_scale_bf16),
        smooth: addr(smooth_scale_bf16),
        xact: addr(x_act_out_bf16),
        n,
        k,
        act: gemv_act(act_mode),
        flags,
        eps: rms_eps,
        ..Default::default()
    };
    gemv(&QB_GEMV_NVFP4, args, stream);
}

pub unsafe fn dk_w4a8_gemv_i8act_bf16(
    q_act_i8: *const i8,
    d_row_scale: *const f32,
    w_q4: *const u8,
    s_rel_e4m3: *const u8,
    s_channel: *const f32,
    codebook16: *const f32,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    group_size: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    assert!(group_size > 0, "W4A8 GEMV needs a positive group size");
    let args = GemvArgs {
        x: addr(q_act_i8),
        aux: addr(d_row_scale),
        w: addr(w_q4),
        sc: addr(s_rel_e4m3),
        sc2: addr(s_channel),
        bias: addr(bias_bf16),
        resid: addr(residual_bf16),
        out: addr(out_bf16),
        cb: addr(codebook16),
        n,
        k,
        group: group_size,
        ..Default::default()
    };
    gemv(&QB_GEMV_W4A8, args, stream);
}

/// Static scale: one pass. Dynamic scale: clears the max bits in `d_scale_out[1]`, caches the
/// activation in `act_cache_scratch` while reducing its absmax, then quantizes with
/// `d_scale_out[0] = absmax / 448`.
pub unsafe fn dk_fp8_quant_act(
    x: *const c_void,
    dtype_code: i32,
    act_mode: i32,
    rms_w: *const c_void,
    rms_eps: f32,
    d_static_input_scale: *const f32,
    act_cache_scratch: *mut c_void,
    q_fp8_out: *mut u8,
    d_scale_out: *mut f32,
    m: i64,
    k: i64,
    stream: *mut c_void,
) {
    if m <= 0 || k <= 0 {
        return;
    }
    let s = self::stream(stream);
    let mut flags = 0;
    let mut args = QuantArgs {
        x: addr(x),
        rms_w: opt_ptr(s, addr(rms_w), 1, &mut flags),
        q: addr(q_fp8_out),
        sf: addr(d_scale_out),
        m: m as u64,
        k: k as u64,
        dt: if dtype_code == 2 { DT_BF16 } else { DT_F16 },
        act: act_mode,
        flags,
        eps: rms_eps,
        ..Default::default()
    };
    if !d_static_input_scale.is_null() {
        args.aux0 = addr(d_static_input_scale);
        launch(s, &QB_FP8_STATIC, &args, rows(m as u64));
        return;
    }
    assert!(
        !act_cache_scratch.is_null(),
        "dk_fp8_quant_act needs an activation cache for a dynamic scale"
    );
    args.aux1 = addr(act_cache_scratch);
    args.flags |= 4;
    launch(s, &QB_FP8_RESET, &args, [1, 1, 1]);
    launch(s, &QB_FP8_ABSMAX, &args, rows(m as u64));
    launch(s, &QB_FP8_QUANT, &args, elems(m as u64 * k as u64));
}

/// `dtype_code` 2 BF16, 1 FP16; other codes record nothing, like the CUDA launcher.
pub unsafe fn dk_nvfp4_quant_act(
    x: *const c_void,
    dtype_code: i32,
    act_mode: i32,
    rms_w: *const c_void,
    rms_eps: f32,
    pre_quant_scale: *const c_void,
    smooth_scale: *const c_void,
    x_act_out: *mut c_void,
    q_fp4_out: *mut u8,
    sfa_ue4m3_out: *mut u8,
    act_scale2_out: *mut f32,
    m_real: i64,
    m_pad: i64,
    k: i64,
    stream: *mut c_void,
) {
    if m_pad <= 0 || k <= 0 {
        return;
    }
    let dt = match dtype_code {
        2 => DT_BF16,
        1 => DT_F16,
        _ => return,
    };
    let s = self::stream(stream);
    let mut flags = 0;
    let rms_w = opt_ptr(s, addr(rms_w), 1, &mut flags);
    let aux0 = opt_ptr(s, addr(pre_quant_scale), 2, &mut flags);
    let aux1 = opt_ptr(s, addr(smooth_scale), 4, &mut flags);
    if !x_act_out.is_null() {
        flags |= 8;
    }
    let args = QuantArgs {
        x: addr(x),
        rms_w,
        aux0,
        aux1,
        aux2: addr(x_act_out),
        q: addr(q_fp4_out),
        sf: addr(sfa_ue4m3_out),
        s2: addr(act_scale2_out),
        m: m_real.max(0) as u64,
        m2: m_pad as u64,
        k: k as u64,
        dt,
        act: act_mode,
        flags,
        eps: rms_eps,
    };
    launch(s, &QB_NVFP4_ACT, &args, rows(m_pad as u64));
}

pub unsafe fn dk_quantize_f32_to_nvfp4_hi_first(
    w_f32: *const f32,
    per_tensor_scale: f32,
    q_hi_first_out: *mut u8,
    scale_unsw_out: *mut u8,
    n: i64,
    k: i64,
    stream: *mut c_void,
) {
    if n <= 0 || k < 16 {
        return;
    }
    let args = QuantArgs {
        x: addr(w_f32),
        q: addr(q_hi_first_out),
        sf: addr(scale_unsw_out),
        m: n as u64,
        k: k as u64,
        eps: per_tensor_scale,
        ..Default::default()
    };
    launch(
        self::stream(stream),
        &QB_NVFP4_W,
        &args,
        elems(n as u64 * (k as u64 >> 4)),
    );
}

/// `w_rot_scratch` receives the rotated FP32 weight `[n, k]`, as on CUDA.
pub unsafe fn dk_quantize_f32_to_w4a8_convrot256(
    w_f32: *const f32,
    codebook16: *const f32,
    q_w4_out: *mut u8,
    s_rel_e4m3_out: *mut u8,
    s_channel_out: *mut f32,
    w_rot_scratch: *mut f32,
    n: i64,
    k: i64,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let args = QuantArgs {
        x: addr(w_f32),
        aux0: addr(codebook16),
        aux1: addr(w_rot_scratch),
        q: addr(q_w4_out),
        sf: addr(s_rel_e4m3_out),
        s2: addr(s_channel_out),
        m: n as u64,
        k: k as u64,
        ..Default::default()
    };
    launch(self::stream(stream), &QB_W4A8_W, &args, rows(n as u64));
}

/// Blackwell NVFP4 x NVFP4 tensor-core GEMM: unavailable; the caller dequantizes the weight
/// (`dk_nvfp4_dequant_tile`) and runs the dense GEMM.
#[allow(unused_variables)]
pub unsafe fn dk_nvfp4_gemm(
    a_fp4: *const u8,
    b_fp4: *const u8,
    sfa_ue4m3: *const u8,
    sfb_ue4m3: *const u8,
    act_scale2: *const f32,
    w_scale2: *const f32,
    bias_f32: *const f32,
    residual: *const c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    dtype_code: i32,
    m_real: i64,
    m_pad: i64,
    n: i64,
    k: i64,
    epilogue_mode: i32,
    stream: *mut c_void,
) -> bool {
    false
}

/// W4A8 tensor-core GEMM: unavailable; the caller unpacks the weight to INT8
/// (`dk_w4a8_unpack_i8_tile`) and runs `launch_cutlass_int8_dequant`.
#[allow(unused_variables)]
pub unsafe fn dk_w4a8_mma_gemm(
    a_i8: *const i8,
    row_scales: *const f32,
    b_q4: *const u8,
    s_rel_e4m3: *const u8,
    s_channel: *const f32,
    codebook16: *const f32,
    bias_f32: *const f32,
    residual: *const c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    dtype_code: i32,
    m: i64,
    n: i64,
    k: i64,
    group_size: i32,
    epilogue_mode: i32,
    stream: *mut c_void,
) -> bool {
    false
}

/// NVFP4-weight tensor-core GEMM: unavailable; the caller dequantizes weight tiles and runs
/// the dense GEMM.
#[allow(unused_variables)]
pub unsafe fn dk_nvfp4_w4a16_mma_gemm(
    a: *const c_void,
    b_fp4: *const u8,
    sfb: *const u8,
    w_scale2: *const f32,
    bias_f32: *const f32,
    out: *mut c_void,
    dtype_code: i32,
    m: i64,
    n: i64,
    k: i64,
    stream: *mut c_void,
) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;

    type HadQuant = unsafe fn(
        *const c_void,
        *const c_void,
        *mut i8,
        *mut f32,
        i64,
        i64,
        i32,
        i32,
        f32,
        *mut c_void,
    );
    type Epilogue = unsafe fn(
        *const i32,
        *const f32,
        *const f32,
        i32,
        *const f32,
        *const c_void,
        *const f32,
        *const i32,
        *mut c_void,
        i64,
        i64,
        i32,
        *mut c_void,
    );

    fn rt(v: f32, dt: i32) -> f32 {
        round(&[v], dt)[0]
    }
    fn rbf(v: f32) -> f32 {
        rt(v, DT_BF16)
    }
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
    fn gelu(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
    }
    fn rstd(x: &[f32], eps: f32) -> f32 {
        let ms = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
        (1.0 / (ms + eps as f64).sqrt()) as f32
    }
    fn i8s(b: &[u8]) -> Vec<i8> {
        b.iter().map(|&v| v as i8).collect()
    }
    fn absmax(v: &[f32]) -> f32 {
        v.iter().fold(0f32, |a, b| a.max(b.abs()))
    }

    /// Normalized Hadamard transform of 4^d values: entry (i, j) is -1 to the number of base-4
    /// digit positions where the digits of i and j sum to 3, divided by sqrt(n).
    fn hadamard(v: &[f32]) -> Vec<f32> {
        let n = v.len();
        (0..n)
            .map(|i| {
                let mut s = 0f64;
                for (j, &x) in v.iter().enumerate() {
                    let (mut a, mut b, mut sign) = (i, j, 1f64);
                    while a > 0 || b > 0 {
                        if a % 4 + b % 4 == 3 {
                            sign = -sign;
                        }
                        a /= 4;
                        b /= 4;
                    }
                    s += sign * x as f64;
                }
                (s / (n as f64).sqrt()) as f32
            })
            .collect()
    }

    /// Rotates consecutive groups of `g` values (zero padded), returning the first `v.len()`.
    fn rotate_groups(v: &[f32], g: usize) -> Vec<f32> {
        if g == 1 {
            return v.to_vec();
        }
        let mut out = Vec::new();
        for chunk in v.chunks(g) {
            let mut p = chunk.to_vec();
            p.resize(g, 0.0);
            out.extend(hadamard(&p));
        }
        out.truncate(v.len());
        out
    }

    fn pcg(x: u32) -> u32 {
        let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
        (word >> 22) ^ word
    }
    fn noise(idx: u64, seed: u64) -> f32 {
        let key = idx.wrapping_add(seed);
        let folded = (key as u32) ^ ((key >> 32) as u32);
        (pcg(folded) >> 8) as f32 / 16_777_216.0
    }

    fn e4m3(b: u8) -> f32 {
        let e = ((b >> 3) & 15) as i32;
        let m = (b & 7) as f32;
        if e == 15 && b & 7 == 7 {
            return f32::NAN;
        }
        let v = if e == 0 {
            m / 8.0 * 2f32.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f32.powi(e - 7)
        };
        if b & 0x80 != 0 {
            -v
        } else {
            v
        }
    }
    /// Nearest finite E4M3 code, ties to the even code, saturating.
    fn to_e4m3(v: f32) -> u8 {
        let a = v.abs();
        let mut best = 0u8;
        for c in 1..=0x7eu8 {
            let (d, bd) = ((e4m3(c) - a).abs(), (e4m3(best) - a).abs());
            if d < bd || (d == bd && c % 2 == 0) {
                best = c;
            }
        }
        if v.is_sign_negative() {
            best | 0x80
        } else {
            best
        }
    }
    const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    fn e2m1(n: u8) -> f32 {
        let v = E2M1_MAG[(n & 7) as usize];
        if n & 8 != 0 {
            -v
        } else {
            v
        }
    }
    fn to_e2m1(v: f32) -> u8 {
        let a = v.abs();
        let mut best = 0usize;
        for c in 1..8 {
            let (d, bd) = ((E2M1_MAG[c] - a).abs(), (E2M1_MAG[best] - a).abs());
            if d < bd || (d == bd && c % 2 == 0) {
                best = c;
            }
        }
        best as u8 | if v < 0.0 { 8 } else { 0 }
    }
    const E4M3_STEP: (f32, f32) = (0.15, 1.0 / 512.0);
    const E2M1_STEP: (f32, f32) = (0.5, 0.5);
    fn e8m0(e: u8) -> f32 {
        if e == 255 {
            0.0
        } else {
            2f32.powi(e as i32 - 127)
        }
    }

    /// INT8 codes within one of the reference, and at most 1% of them off.
    fn assert_q_close(got: &[i8], want: &[i32], what: &str) {
        let mut off = 0;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let d = (g as i32 - w).abs();
            assert!(d <= 1, "{what}: element {i}: got {g}, want {w}");
            off += (d != 0) as usize;
        }
        assert!(
            off * 100 <= got.len(),
            "{what}: {off} of {} codes off by one",
            got.len()
        );
    }

    fn assert_tol(got: f32, want: f32, tol: f32, what: &str) {
        assert!(
            (got - want).abs() <= tol,
            "{what}: got {got}, want {want} (tolerance {tol})"
        );
    }

    /// kernels.cu activation quantizer for one row (InputAct codes).
    fn had_quant_ref(
        x: &[f32],
        w: &[f32],
        k: usize,
        group: i32,
        act: i32,
        dt: i32,
    ) -> (Vec<i32>, f32) {
        let inv = if act == 2 { rstd(&x[..k], 1e-5) } else { 1.0 };
        let v: Vec<f32> = (0..k)
            .map(|c| match act {
                0 => x[c],
                1 => rt(silu(x[c]) * x[k + c], dt),
                3 => rt(gelu(x[c]), dt),
                _ => rt(x[c] * inv * w[c], dt),
            })
            .collect();
        let g = if group == 256 && k % 256 == 0 {
            256
        } else if group == 64 {
            64
        } else {
            1
        };
        let r = rotate_groups(&v, g);
        let sc = (absmax(&r) / 127.0).max(1e-30);
        let sct = rt(sc, dt);
        let q = r
            .iter()
            .map(|&y| {
                rt(rt(y, dt) / sct, dt)
                    .round_ties_even()
                    .clamp(-128.0, 127.0) as i32
            })
            .collect();
        (q, sc)
    }

    /// FP16-pipeline weight quantizer for one row, with PCG stochastic rounding when seeded.
    fn rot_quant_ref(w: &[f32], row: usize, group: i32, seed: u64) -> (Vec<i32>, f32) {
        let k = w.len();
        let h = |v: f32| rt(v, DT_F16);
        let fast = group == 256 && k % 256 == 0;
        let g = if fast {
            256
        } else if group == 64 {
            64
        } else {
            1
        };
        let mut r = rotate_groups(&w.iter().map(|&v| h(v)).collect::<Vec<_>>(), g);
        if fast {
            r = r.into_iter().map(h).collect();
        }
        let sc = (absmax(&r).min(65504.0) / 127.0).max(1e-30);
        let sch = h(sc);
        let q = r
            .iter()
            .enumerate()
            .map(|(c, &y)| {
                let scaled = h(h(y) / sch);
                let q = if seed != 0 {
                    h(scaled + h(noise((row * k + c) as u64, seed))).floor()
                } else {
                    scaled.round_ties_even()
                };
                q.clamp(-128.0, 127.0) as i32
            })
            .collect();
        (q, sc)
    }

    /// Hadamard activation quantizers in both element types (256-point, 64-point with a padded
    /// last group, and unrotated), and the FP16 weight quantizer with and without stochastic
    /// rounding, whose noise must follow the PCG sequence of the element index.
    #[test]
    fn hadamard_and_weight_rotation_quantizers_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let cases = [
            (DT_BF16, 256, 512, 0, 3),
            (DT_BF16, 256, 512, 1, 2),
            (DT_F16, 256, 768, 2, 3),
            (DT_BF16, 256, 512, 3, 1),
            (DT_F16, 64, 200, 2, 2),
            (DT_BF16, 256, 300, 1, 2),
        ];
        for (ci, &(dt, group, k, act, m)) in cases.iter().enumerate() {
            let width = if act == 1 { 2 * k } else { k };
            let x = round(&values(m * width, 10 + ci as u64, 3.0), dt);
            let w = round(&values(k, 50 + ci as u64, 1.5), dt);
            let (px, pw) = (dev.upload(&x, dt), dev.upload(&w, dt));
            let (pq, ps) = (dev.alloc(m * k), dev.alloc(m * 4));
            let f: HadQuant = if dt == DT_BF16 {
                dk_hadamard_quant_int8_bf16
            } else {
                dk_hadamard_quant_int8_f16
            };
            unsafe {
                f(
                    px as _, pw as _, pq as _, ps as _, m as i64, k as i64, group, act, 1e-5, st,
                )
            };
            let q = i8s(&dev.download_bytes(pq, m * k));
            let s = dev.download(ps, m, DT_F32);
            for r in 0..m {
                let (wq, ws) = had_quant_ref(&x[r * width..(r + 1) * width], &w, k, group, act, dt);
                assert_close(&s[r..r + 1], &[ws], DT_F32, 0.0);
                assert_q_close(
                    &q[r * k..(r + 1) * k],
                    &wq,
                    &format!("hadamard case {ci} row {r}"),
                );
            }
        }

        for (ci, &(group, k, n, seed)) in [
            (256, 768, 3, 0u64),
            (256, 768, 2, 0x0123_4567_89ab_cdef),
            (64, 200, 2, 99),
        ]
        .iter()
        .enumerate()
        {
            let w = values(n * k, 70 + ci as u64, 0.2);
            let pw = dev.upload(&w, DT_F32);
            let (pq, ps) = (dev.alloc(n * k), dev.alloc(n * 4));
            unsafe {
                dk_rotate_quant_f32_to_i8(
                    pw as _, pq as _, ps as _, n as i64, k as i64, group, seed, st,
                )
            };
            let q = i8s(&dev.download_bytes(pq, n * k));
            let s = dev.download(ps, n, DT_F32);
            for r in 0..n {
                let (wq, ws) = rot_quant_ref(&w[r * k..(r + 1) * k], r, group, seed);
                assert_close(&s[r..r + 1], &[ws], DT_F32, 0.0);
                assert_q_close(
                    &q[r * k..(r + 1) * k],
                    &wq,
                    &format!("rotate case {ci} row {r}"),
                );
            }
        }
    }

    /// ConvRot (comfy-kitchen) activation quantizer for one row: FP32 activation and rotation,
    /// type-rounded quotient, optional stochastic rounding with element index `base + c`.
    fn cr64_ref(
        x: &[f32],
        w: &[f32],
        k: usize,
        act: i32,
        dt: i32,
        stochastic: Option<(u64, u64)>,
    ) -> (Vec<i32>, f32) {
        let rs = if act == 3 { rstd(&x[..k], 1e-6) } else { 1.0 };
        let v: Vec<f32> = (0..k)
            .map(|c| match act {
                3 => x[c] * rs * w[c],
                2 => silu(x[c]) * x[k + c],
                4 => {
                    let (hidden, gate) = (x[c], x[k + c]);
                    4.0 * (gate / 4.0).tanh() / (1.0 + (-gate).exp())
                        * 25.0
                        * (hidden / 25.0).tanh()
                }
                1 => gelu(x[c]),
                _ => x[c],
            })
            .collect();
        let r = rotate_groups(&v, 256);
        let fmax = match dt {
            DT_F32 => f32::MAX,
            DT_F16 => 65504.0,
            _ => 3.389_531_4e38,
        };
        let scale = (absmax(&r).min(fmax) / 127.0).max(1e-30);
        let st = rt(scale, dt);
        let q = r
            .iter()
            .enumerate()
            .map(|(c, &y)| {
                let scaled = rt(rt(y, dt) / st, dt);
                let q = match stochastic {
                    Some((base, seed)) => {
                        let s = scaled + rt(noise(base + c as u64, seed), dt);
                        if dt == DT_F32 { s } else { rt(s, dt) }.floor()
                    }
                    None => scaled.round_ties_even(),
                };
                q.clamp(-128.0, 127.0) as i32
            })
            .collect();
        (q, scale)
    }

    /// The ConvRot quantizer for every activation and element type (one case stochastic), and
    /// the fused INT8 GEMV against the integer dot product of those validated activations,
    /// including the two-chunk path for K > 8192 and the shapes it must decline.
    #[test]
    fn convrot64_quantizer_and_fused_gemv_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let cases = [
            (DT_BF16, 3, 3, 768, None),
            (DT_F16, 2, 2, 512, None),
            (DT_F32, 4, 2, 256, None),
            (DT_BF16, 1, 2, 512, Some(0xdead_beef_0000_0001u64)),
            (DT_F16, 0, 1, 8448, None),
        ];
        for (ci, &(dt, act, m, k, seed)) in cases.iter().enumerate() {
            let width = if act == 2 || act == 4 { 2 * k } else { k };
            let x = round(&values(m * width, 90 + ci as u64, 2.5), dt);
            let w = round(&values(k, 95 + ci as u64, 1.2), dt);
            let (px, pw) = (dev.upload(&x, dt), dev.upload(&w, dt));
            let (pq, ps) = (dev.alloc(m * k), dev.alloc(m * 4));
            unsafe {
                launch_quantize_int8_rowwise_convrot64_kernel(
                    px as _,
                    pq as _,
                    ps as _,
                    m as i64,
                    k as i64,
                    256,
                    dt,
                    seed.is_some(),
                    act,
                    seed.unwrap_or(0),
                    pw as _,
                    1e-6,
                    st,
                )
            };
            let q = i8s(&dev.download_bytes(pq, m * k));
            let s = dev.download(ps, m, DT_F32);
            for r in 0..m {
                let row = &x[r * width..(r + 1) * width];
                let (wq, ws) = cr64_ref(row, &w, k, act, dt, seed.map(|sd| ((r * k) as u64, sd)));
                assert_close(&s[r..r + 1], &[ws], DT_F32, 0.0);
                assert_q_close(
                    &q[r * k..(r + 1) * k],
                    &wq,
                    &format!("convrot64 case {ci} row {r}"),
                );
            }
        }

        // (input type, act, n, k, output type, scalar weight scale, bias and residual)
        for (ci, &(dt, act, n, k, dt_out, scalar, extras)) in [
            (DT_BF16, 3, 37usize, 512usize, DT_BF16, false, true),
            (DT_F16, 0, 20, 8448, DT_F16, true, false),
        ]
        .iter()
        .enumerate()
        {
            let x = round(&values(k, 120 + ci as u64, 2.0), dt);
            let aw = round(&values(k, 121 + ci as u64, 1.0), dt);
            let (px, paw) = (dev.upload(&x, dt), dev.upload(&aw, dt));
            let (pq, ps) = (dev.alloc(k), dev.alloc(4));
            unsafe {
                launch_quantize_int8_rowwise_convrot64_kernel(
                    px as _, pq as _, ps as _, 1, k as i64, 256, dt, false, act, 0, paw as _, 1e-6,
                    st,
                )
            };
            let qa = i8s(&dev.download_bytes(pq, k));
            let xs = dev.download(ps, 1, DT_F32)[0];
            let (wq, ws_ref) = cr64_ref(&x, &aw, k, act, dt, None);
            assert_close(&[xs], &[ws_ref], DT_F32, 0.0);
            assert_q_close(&qa, &wq, "gemv input");

            let wts: Vec<i8> = values(n * k, 122 + ci as u64, 1.0)
                .iter()
                .map(|v| (v * 127.0).round() as i8)
                .collect();
            let pwt = dev.upload_bytes(bytemuck::cast_slice(&wts));
            let wsc: Vec<f32> = values(n, 123, 0.01)
                .iter()
                .map(|v| v.abs() + 0.001)
                .collect();
            let pws = dev.upload(&wsc, DT_F32);
            let bias = round(&values(n, 124, 0.5), dt_out);
            let res = round(&values(n, 125, 4.0), dt_out);
            let (pb, pr) = (dev.upload(&bias, dt_out), dev.upload(&res, dt_out));
            let po = dev.alloc(n * 4);
            let ok = unsafe {
                dk_int8_gemv_convrot_fused(
                    px as _,
                    dt,
                    act,
                    paw as _,
                    1e-6,
                    pwt as _,
                    pws as _,
                    if extras { pb as _ } else { std::ptr::null() },
                    extras,
                    po as _,
                    dt_out,
                    n as i64,
                    k as i64,
                    if scalar { 1 } else { n as i64 },
                    if extras { pr as _ } else { std::ptr::null() },
                    st,
                )
            };
            assert!(ok);
            let want: Vec<f32> = (0..n)
                .map(|r| {
                    let dot: i64 = (0..k).map(|c| qa[c] as i64 * wts[r * k + c] as i64).sum();
                    let mut v = dot as f32 * xs * wsc[if scalar { 0 } else { r }];
                    if extras {
                        v = res[r] + rt(v + bias[r], dt_out);
                    }
                    v
                })
                .collect();
            assert_close(&dev.download(po, n, dt_out), &want, dt_out, 1e-3);
        }

        let declined = |k: i64, ws_size: i64, act: i32, aw: *const c_void| unsafe {
            dk_int8_gemv_convrot_fused(
                std::ptr::null(),
                DT_BF16,
                act,
                aw,
                1e-6,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                false,
                std::ptr::null_mut(),
                DT_BF16,
                8,
                k,
                ws_size,
                std::ptr::null(),
                st,
            )
        };
        assert!(!declined(300, 8, 0, std::ptr::null()));
        assert!(!declined(256, 5, 0, std::ptr::null()));
        assert!(!declined(256, 8, 3, std::ptr::null()));
        assert!(!declined(256, 8, 7, std::ptr::null()));
    }

    /// The dequant epilogue in every mode and both output types (bias, scalar and per-channel
    /// weight scales), and the fused INT8 GEMM in all three output types with and without bias
    /// and in its residual form over partial tiles, plus the unavailable tensor-core GEMMs.
    #[test]
    fn int8_epilogue_and_fused_gemm_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (m, n) = (5usize, 300usize);
        let c: Vec<i32> = values(m * n, 140, 20000.0)
            .iter()
            .map(|v| *v as i32)
            .collect();
        let rs: Vec<f32> = values(m, 141, 1e-3)
            .iter()
            .map(|v| v.abs() + 1e-4)
            .collect();
        let ws: Vec<f32> = values(n, 142, 1e-2)
            .iter()
            .map(|v| v.abs() + 1e-3)
            .collect();
        let bias = values(n, 143, 0.5);
        let segs = [0i32, 2, 1, 2, 0];
        let gate = values(3 * n, 144, 1.5);
        let pc = dev.upload_i32(&c);
        let (prs, pws, pb) = (
            dev.upload(&rs, DT_F32),
            dev.upload(&ws, DT_F32),
            dev.upload(&bias, DT_F32),
        );
        let (pseg, pg) = (dev.upload_i32(&segs), dev.upload(&gate, DT_F32));
        let po = dev.alloc(m * n * 2);
        for (dt, scalar, with_bias) in [(DT_BF16, false, true), (DT_F16, true, false)] {
            let res = round(&values(m * n, 145, 3.0), dt);
            let pr = dev.upload(&res, dt);
            let gate_dt = round(&gate[..n], dt);
            let pgd = dev.upload(&gate_dt, dt);
            let f: Epilogue = if dt == DT_BF16 {
                dk_int8_dequant_epilogue_bf16
            } else {
                dk_int8_dequant_epilogue_f16
            };
            for mode in 0..5 {
                let g = if mode == 4 { pgd } else { pg };
                unsafe {
                    f(
                        pc as _,
                        prs as _,
                        pws as _,
                        scalar as i32,
                        if with_bias { pb as _ } else { std::ptr::null() },
                        if mode == 0 { std::ptr::null() } else { pr as _ },
                        if mode == 0 || mode == 3 {
                            std::ptr::null()
                        } else {
                            g as _
                        },
                        if mode == 1 {
                            pseg as _
                        } else {
                            std::ptr::null()
                        },
                        po as _,
                        m as i64,
                        n as i64,
                        mode,
                        st,
                    )
                };
                let want: Vec<f32> = (0..m * n)
                    .map(|i| {
                        let (r, col) = (i / n, i % n);
                        let mut v = c[i] as f32 * rs[r] * ws[if scalar { 0 } else { col }];
                        if with_bias {
                            v += rt(bias[col], dt);
                        }
                        v = rt(v, dt);
                        match mode {
                            1 => res[i] + rt(gate[segs[r] as usize * n + col], dt) * v,
                            2 => res[i] + rt(gate[col], dt) * v,
                            3 => res[i] + v,
                            4 => res[i] + gate_dt[col] * v,
                            _ => v,
                        }
                    })
                    .collect();
                assert_close(&dev.download(po, m * n, dt), &want, dt, 1e-4);
            }
        }

        let (m, n, k) = (70usize, 130usize, 50usize);
        let a: Vec<i8> = values(m * k, 150, 127.0).iter().map(|v| *v as i8).collect();
        let b: Vec<i8> = values(n * k, 151, 127.0).iter().map(|v| *v as i8).collect();
        let xs: Vec<f32> = values(m, 152, 1e-3)
            .iter()
            .map(|v| v.abs() + 1e-4)
            .collect();
        let (pa, pbm) = (
            dev.upload_bytes(bytemuck::cast_slice(&a)),
            dev.upload_bytes(bytemuck::cast_slice(&b)),
        );
        let (pxs, pws) = (dev.upload(&xs, DT_F32), dev.upload(&ws[..n], DT_F32));
        let po = dev.alloc(m * n * 4);
        let acc = |r: usize, col: usize| -> i32 {
            (0..k)
                .map(|i| a[r * k + i] as i32 * b[col * k + i] as i32)
                .sum()
        };
        for (dt, with_bias) in [
            (DT_F32, true),
            (DT_F16, false),
            (DT_BF16, true),
            (DT_BF16, false),
        ] {
            let bias = round(&values(n, 153, 0.5), dt);
            let pbias = dev.upload(&bias, dt);
            let ok = unsafe {
                launch_cutlass_int8_dequant(
                    pa as _,
                    pbm as _,
                    pxs as _,
                    pws as _,
                    if with_bias {
                        pbias as _
                    } else {
                        std::ptr::null()
                    },
                    po as _,
                    m as i64,
                    n as i64,
                    k as i64,
                    dt,
                    st,
                )
            };
            assert!(ok);
            let want: Vec<f32> = (0..m * n)
                .map(|i| {
                    let (r, col) = (i / n, i % n);
                    acc(r, col) as f32 * xs[r] * ws[col] + if with_bias { bias[col] } else { 0.0 }
                })
                .collect();
            assert_close(&dev.download(po, m * n, dt), &want, dt, 1e-5);
        }
        let bias = round(&values(n, 154, 0.5), DT_BF16);
        let rsc = round(&values(n, 155, 1.0), DT_BF16);
        let res = round(&values(m * n, 156, 2.0), DT_BF16);
        let (pbias, prsc, pres) = (
            dev.upload(&bias, DT_BF16),
            dev.upload(&rsc, DT_BF16),
            dev.upload(&res, DT_BF16),
        );
        let ok = unsafe {
            launch_cutlass_int8_dequant_residual(
                pa as _, pbm as _, pxs as _, pws as _, pbias as _, prsc as _, pres as _, po as _,
                m as i64, n as i64, k as i64, DT_BF16, st,
            )
        };
        assert!(ok);
        let want: Vec<f32> = (0..m * n)
            .map(|i| {
                let (r, col) = (i / n, i % n);
                let v = rbf(acc(r, col) as f32 * xs[r] * ws[col] + bias[col]);
                res[i] + v * rsc[col]
            })
            .collect();
        assert_close(&dev.download(po, m * n, DT_BF16), &want, DT_BF16, 1e-5);

        fn null<T>() -> *const T {
            std::ptr::null()
        }
        let nm = std::ptr::null_mut();
        unsafe {
            assert!(launch_cutlass_int8_dequant(
                null(),
                null(),
                null(),
                null(),
                null(),
                nm,
                0,
                8,
                8,
                2,
                st
            ));
            assert!(!launch_cutlass_int8_dequant(
                null(),
                null(),
                null(),
                null(),
                null(),
                nm,
                8,
                8,
                8,
                7,
                st
            ));
            assert!(!launch_cutlass_int8_dequant_residual(
                null(),
                null(),
                null(),
                null(),
                null(),
                pres as _,
                pres as _,
                nm,
                8,
                8,
                0,
                2,
                st
            ));
            assert!(!launch_cutlass_int8_dequant_residual(
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                pres as _,
                nm,
                8,
                8,
                8,
                2,
                st
            ));
            assert!(!dk_nvfp4_gemm(
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                nm,
                2,
                8,
                64,
                8,
                64,
                0,
                st
            ));
            assert!(!dk_w4a8_mma_gemm(
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                nm,
                2,
                8,
                8,
                64,
                16,
                0,
                st
            ));
            assert!(!dk_nvfp4_w4a16_mma_gemm(
                null(),
                null(),
                null(),
                null(),
                null(),
                nm,
                2,
                8,
                8,
                64,
                st
            ));
        }
    }

    /// Activation in the quantizer convention (0 none, 1 GELU-tanh, 2 SwiGLU, 3 RMSNorm), with
    /// the intermediate roundings to `dt`.
    fn act_q4_ref(x: &[f32], w: &[f32], k: usize, act: i32, dt: i32, eps: f32) -> Vec<f32> {
        let rs = if act == 3 { rstd(&x[..k], eps) } else { 1.0 };
        (0..k)
            .map(|c| match act {
                3 => rt(rt(x[c] * rs, dt) * w[c], dt),
                2 => rt(rt(silu(x[c]), dt) * x[k + c], dt),
                1 => rt(gelu(x[c]), dt),
                _ => x[c],
            })
            .collect()
    }

    /// GEMV input row, its activation (InputAct code `act`), RMSNorm weight, bias and residual.
    struct GemvIn {
        v: Vec<f32>,
        bias: Vec<f32>,
        res: Vec<f32>,
        px: u64,
        prms: u64,
        pb: u64,
        pr: u64,
        po: u64,
    }

    fn gemv_input(dev: &Dev, n: usize, k: usize, act: i32, seed: u64) -> GemvIn {
        let width = if act == 1 { 2 * k } else { k };
        let x = round(&values(width, seed, 1.0), DT_BF16);
        let rms: Vec<f32> = values(k, seed + 1, 0.5).iter().map(|v| v + 1.0).collect();
        let rms = round(&rms, DT_BF16);
        let bias = round(&values(n, seed + 2, 4.0), DT_BF16);
        let res = round(&values(n, seed + 3, 8.0), DT_BF16);
        GemvIn {
            v: act_q4_ref(&x, &rms, k, gemv_act(act), DT_BF16, 1e-5),
            px: dev.upload(&x, DT_BF16),
            prms: dev.upload(&rms, DT_BF16),
            pb: dev.upload(&bias, DT_BF16),
            pr: dev.upload(&res, DT_BF16),
            po: dev.alloc(n * 2),
            bias,
            res,
        }
    }

    /// Per-row dot products of the dequantized weight with `v` and the sums of |terms|.
    fn dot_rows(
        n: usize,
        k: usize,
        v: &[f32],
        deq: impl Fn(usize, usize) -> f32,
    ) -> Vec<(f64, f64)> {
        (0..n)
            .map(|r| {
                (0..k).fold((0.0, 0.0), |(s, a), c| {
                    let t = deq(r, c) as f64 * v[c] as f64;
                    (s + t, a + t.abs())
                })
            })
            .collect()
    }

    /// Checks `out = bf16(res + bf16(acc * scale + bias))` (`res_rounded`) or
    /// `bf16(res + acc * scale + bias)`, with optional bias and residual, to within the BF16
    /// roundings and the FP32 accumulation error.
    #[allow(clippy::too_many_arguments)]
    fn check_gemv(
        got: &[f32],
        acc: &[(f64, f64)],
        scale: &dyn Fn(usize) -> f32,
        inp: &GemvIn,
        bias: bool,
        res: bool,
        res_rounded: bool,
        what: &str,
    ) {
        for (r, &(dot, sumabs)) in acc.iter().enumerate() {
            let a = dot as f32 * scale(r) + if bias { inp.bias[r] } else { 0.0 };
            let want = match (res, res_rounded) {
                (true, true) => inp.res[r] + rbf(a),
                (true, false) => inp.res[r] + a,
                _ => a,
            };
            let tol =
                (sumabs as f32) * scale(r).abs() * 3e-5 + (a.abs() + want.abs()) / 256.0 + 1e-5;
            assert_tol(got[r], want, tol, &format!("{what} row {r}"));
        }
    }

    /// BF16, FP8, MXFP8 and NVFP4 fused GEMVs for every input activation, the vectorized and
    /// element-wise loops (unaligned K or weight pointer), inputs longer than one shared-memory
    /// chunk, bias and residual epilogues, and the NVFP4 pre-quant/smooth scales and activation
    /// copy.
    #[test]
    fn float_gemvs_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let one = |_: usize| 1.0f32;
        let null = std::ptr::null::<c_void>();

        // BF16: (n, k, act, bias, residual)
        for (ci, &(n, k, act, bias, res)) in [
            (37usize, 2504usize, 2, true, true),
            (37, 2504, 1, false, true),
            (19, 1001, 3, true, false),
            (19, 1001, 0, false, false),
        ]
        .iter()
        .enumerate()
        {
            let inp = gemv_input(&dev, n, k, act, 200 + 10 * ci as u64);
            let w = round(&values(n * k, 201 + ci as u64, 1.0), DT_BF16);
            let pw = dev.upload(&w, DT_BF16);
            unsafe {
                dk_bf16_gemv_fused(
                    inp.px as _,
                    inp.prms as _,
                    1e-5,
                    pw as _,
                    if bias { inp.pb as _ } else { null },
                    if res { inp.pr as _ } else { null },
                    inp.po as _,
                    n as i32,
                    k as i32,
                    act,
                    st,
                )
            };
            let acc = dot_rows(n, k, &inp.v, |r, c| w[r * k + c]);
            let got = dev.download(inp.po, n, DT_BF16);
            check_gemv(
                &got,
                &acc,
                &one,
                &inp,
                bias,
                res,
                true,
                &format!("bf16 case {ci}"),
            );
        }

        // FP8 E4M3 codes with exponents up to 8 (|w| < 4).
        let fp8 = |len: usize, seed: u64| -> Vec<u8> {
            values(len, seed, 1.0)
                .iter()
                .map(|u| (u.abs() * 72.0) as u8 | if *u < 0.0 { 0x80 } else { 0 })
                .collect()
        };
        for (ci, &(n, k, act, scalar)) in [(37usize, 2064usize, 2, false), (21, 1001, 3, true)]
            .iter()
            .enumerate()
        {
            let inp = gemv_input(&dev, n, k, act, 300 + 10 * ci as u64);
            let w = fp8(n * k, 301 + ci as u64);
            let ws: Vec<f32> = values(n, 302, 0.05)
                .iter()
                .map(|v| v.abs() + 0.01)
                .collect();
            let (pw, pws) = (dev.upload_bytes(&w), dev.upload(&ws, DT_F32));
            unsafe {
                dk_fp8_gemv_fused_bf16(
                    inp.px as _,
                    inp.prms as _,
                    1e-5,
                    pw as _,
                    pws as _,
                    scalar as i32,
                    inp.pb as _,
                    inp.pr as _,
                    inp.po as _,
                    n as i32,
                    k as i32,
                    act,
                    st,
                )
            };
            let acc = dot_rows(n, k, &inp.v, |r, c| e4m3(w[r * k + c]));
            let scale = |r: usize| ws[if scalar { 0 } else { r }];
            let got = dev.download(inp.po, n, DT_BF16);
            check_gemv(
                &got,
                &acc,
                &scale,
                &inp,
                true,
                true,
                true,
                &format!("fp8 case {ci}"),
            );
        }

        // MXFP8: E8M0 block scales around 2^0, every eleventh the zero code 255; the second
        // case passes a weight pointer off 16-byte alignment.
        for (ci, &(n, k, act, offset)) in [(37usize, 2080usize, 1, 0usize), (23, 1024, 0, 1)]
            .iter()
            .enumerate()
        {
            let inp = gemv_input(&dev, n, k, act, 400 + 10 * ci as u64);
            let w = fp8(n * k, 401 + ci as u64);
            let sc: Vec<u8> = (0..n * (k / 32))
                .map(|i| {
                    if i % 11 == 5 {
                        255
                    } else {
                        120 + (i * 7 % 12) as u8
                    }
                })
                .collect();
            let mut wb = vec![0u8; offset];
            wb.extend(&w);
            let pw = dev.upload_bytes(&wb) + offset as u64;
            let psc = dev.upload_bytes(&sc);
            unsafe {
                dk_mxfp8_gemv_fused_bf16(
                    inp.px as _,
                    inp.prms as _,
                    1e-5,
                    pw as _,
                    psc as _,
                    inp.pb as _,
                    inp.pr as _,
                    inp.po as _,
                    n as i32,
                    k as i32,
                    act,
                    st,
                )
            };
            let acc = dot_rows(n, k, &inp.v, |r, c| {
                e4m3(w[r * k + c]) * e8m0(sc[r * (k / 32) + c / 32])
            });
            let got = dev.download(inp.po, n, DT_BF16);
            check_gemv(
                &got,
                &acc,
                &one,
                &inp,
                true,
                true,
                false,
                &format!("mxfp8 case {ci}"),
            );
        }

        // NVFP4: (n, k, act, pre-quant/smooth scales and activation copy)
        for (ci, &(n, k, act, extras)) in [(37usize, 2080usize, 2, true), (29, 1040, 0, false)]
            .iter()
            .enumerate()
        {
            let mut inp = gemv_input(&dev, n, k, act, 500 + 10 * ci as u64);
            let w: Vec<u8> = values(n * k / 2, 501 + ci as u64, 1.0)
                .iter()
                .map(|u| ((u + 1.0) * 127.99) as u8)
                .collect();
            let sfb: Vec<u8> = (0..n * (k / 16))
                .map(|i| {
                    if i % 13 == 3 {
                        0
                    } else {
                        0x28 + (i * 5 % 24) as u8
                    }
                })
                .collect();
            let s2: Vec<f32> = values(n, 502, 0.05)
                .iter()
                .map(|v| v.abs() + 0.01)
                .collect();
            let pqs: Vec<f32> = values(k, 503, 0.5).iter().map(|v| v + 1.0).collect();
            let pqs = round(&pqs, DT_BF16);
            let smooth: Vec<f32> = values(k, 504, 2.0)
                .iter()
                .enumerate()
                .map(|(i, v)| if i % 17 == 4 { 0.0 } else { *v })
                .collect();
            let smooth = round(&smooth, DT_BF16);
            let (pw, psfb, ps2) = (
                dev.upload_bytes(&w),
                dev.upload_bytes(&sfb),
                dev.upload(&s2, DT_F32),
            );
            let (ppqs, psm, pact) = (
                dev.upload(&pqs, DT_BF16),
                dev.upload(&smooth, DT_BF16),
                dev.alloc(k * 2),
            );
            unsafe {
                dk_nvfp4_gemv_fused_bf16(
                    inp.px as _,
                    inp.prms as _,
                    1e-5,
                    if extras { ppqs as _ } else { null },
                    if extras { psm as _ } else { null },
                    if extras {
                        pact as _
                    } else {
                        std::ptr::null_mut()
                    },
                    pw as _,
                    psfb as _,
                    ps2 as _,
                    null,
                    inp.pr as _,
                    inp.po as _,
                    n as i32,
                    k as i32,
                    act,
                    st,
                )
            };
            if extras {
                let raw: Vec<f32> = inp.v.iter().zip(&pqs).map(|(v, p)| v * p).collect();
                assert_close(&dev.download(pact, k, DT_BF16), &raw, DT_BF16, 1e-6);
                inp.v = raw
                    .iter()
                    .zip(&smooth)
                    .map(|(v, sm)| rbf(if sm.abs() > 1e-12 { v / sm } else { 0.0 }))
                    .collect();
            }
            let acc = dot_rows(n, k, &inp.v, |r, c| {
                let b = w[(r * k + c) / 2];
                e2m1(if c % 2 == 0 { b & 15 } else { b >> 4 }) * e4m3(sfb[r * (k / 16) + c / 16])
            });
            let got = dev.download(inp.po, n, DT_BF16);
            check_gemv(
                &got,
                &acc,
                &|r| s2[r],
                &inp,
                false,
                true,
                true,
                &format!("nvfp4 case {ci}"),
            );
        }
    }

    /// Codes whose decoded values match the reference, allowing 1% of them to sit one code
    /// step (`rel * |want| + abs`) away: activation roundings may cross a rounding boundary.
    fn assert_codes(
        got: &[u8],
        want: &[u8],
        decode: impl Fn(u8) -> f32,
        (rel, abs): (f32, f32),
        what: &str,
    ) {
        let mut off = 0;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if g != w {
                let (gv, wv) = (decode(g), decode(w));
                let step = rel * wv.abs() + abs;
                assert!(
                    (gv - wv).abs() <= step,
                    "{what}: element {i}: got {g:#x} ({gv}), want {w:#x} ({wv})"
                );
                off += 1;
            }
        }
        assert!(
            off * 100 <= got.len().max(100),
            "{what}: {off} of {} codes differ",
            got.len()
        );
    }

    /// The W4A8 GEMV (exact INT8 products of codebook weights) for two group sizes, the FP8
    /// activation quantizer with static and dynamic scales, and the NVFP4 activation quantizer
    /// with pre-quant/smooth scales, the activation copy and zeroed padding rows.
    #[test]
    fn w4a8_gemv_and_activation_quantizers_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let cb: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) / 7.5).collect();
        let pcb = dev.upload(&cb, DT_F32);
        for (ci, &(n, k, group)) in [(37usize, 2080usize, 16usize), (21, 1056, 32)]
            .iter()
            .enumerate()
        {
            let inp = gemv_input(&dev, n, k, 0, 600 + 10 * ci as u64);
            let qa: Vec<i8> = values(k, 601, 127.0).iter().map(|v| *v as i8).collect();
            let w: Vec<u8> = values(n * k / 2, 602, 1.0)
                .iter()
                .map(|u| ((u + 1.0) * 127.99) as u8)
                .collect();
            // E4M3 group scales between 32 and 144, so some products saturate at +-127.
            let sr: Vec<u8> = (0..n * (k / group))
                .map(|i| 0x68 + (i * 3 % 18) as u8)
                .collect();
            let sch: Vec<f32> = values(n, 603, 1e-3)
                .iter()
                .map(|v| v.abs() + 1e-4)
                .collect();
            let d = [0.02f32];
            let (pqa, pw, psr) = (
                dev.upload_bytes(bytemuck::cast_slice(&qa)),
                dev.upload_bytes(&w),
                dev.upload_bytes(&sr),
            );
            let (psch, pd) = (dev.upload(&sch, DT_F32), dev.upload(&d, DT_F32));
            unsafe {
                dk_w4a8_gemv_i8act_bf16(
                    pqa as _,
                    pd as _,
                    pw as _,
                    psr as _,
                    psch as _,
                    pcb as _,
                    inp.pb as _,
                    inp.pr as _,
                    inp.po as _,
                    n as i32,
                    k as i32,
                    group as i32,
                    st,
                )
            };
            let want: Vec<f32> = (0..n)
                .map(|r| {
                    let dot: i64 = (0..k)
                        .map(|c| {
                            let b = w[(r * k + c) / 2];
                            let nib = if c % 2 == 0 { b & 15 } else { b >> 4 } as usize;
                            let wq = (cb[nib] * e4m3(sr[r * (k / group) + c / group]))
                                .round_ties_even()
                                .clamp(-128.0, 127.0) as i64;
                            wq * qa[c] as i64
                        })
                        .sum();
                    inp.res[r] + rbf(dot as f32 * d[0] * sch[r] + inp.bias[r])
                })
                .collect();
            assert_close(&dev.download(inp.po, n, DT_BF16), &want, DT_BF16, 1e-4);
        }

        // FP8 activations: (type, act, rows, k, static scale)
        for (ci, &(dt, act, m, k, stat)) in [
            (DT_BF16, 3, 3usize, 300usize, true),
            (DT_F16, 2, 4, 260, false),
            (DT_BF16, 1, 2, 333, false),
        ]
        .iter()
        .enumerate()
        {
            let width = if act == 2 { 2 * k } else { k };
            let x = round(&values(m * width, 700 + ci as u64, 3.0), dt);
            let rw = round(&values(k, 701, 1.0), dt);
            let (px, prw) = (dev.upload(&x, dt), dev.upload(&rw, dt));
            let sstat = [0.011f32];
            let psstat = dev.upload(&sstat, DT_F32);
            let (pcache, pq, pscale) = (dev.alloc(m * k * 2), dev.alloc(m * k), dev.alloc(8));
            unsafe {
                dk_fp8_quant_act(
                    px as _,
                    if dt == DT_BF16 { 2 } else { 1 },
                    act,
                    prw as _,
                    1e-5,
                    if stat { psstat as _ } else { std::ptr::null() },
                    pcache as _,
                    pq as _,
                    pscale as _,
                    m as i64,
                    k as i64,
                    st,
                )
            };
            let v: Vec<f32> = (0..m)
                .flat_map(|r| act_q4_ref(&x[r * width..(r + 1) * width], &rw, k, act, dt, 1e-5))
                .collect();
            let sc = if stat {
                sstat[0]
            } else {
                let sc = absmax(&v) / 448.0;
                assert_close(&dev.download(pscale, 1, DT_F32), &[sc], DT_F32, 0.0);
                // A device exp() a few f32 ulp off may round silu(gate) the other way before
                // the multiply, which moves the SwiGLU product by up to two `dt` ulp.
                let cache = dev.download(pcache, m * k, dt);
                for (i, (&g, &w)) in cache.iter().zip(&v).enumerate() {
                    let tol = if act == 2 { 3.0 } else { 1.0 } * w.abs() * ulp(dt) + 1e-6;
                    assert!((g - w).abs() <= tol, "cache {i}: got {g}, want {w}");
                }
                sc
            };
            let want: Vec<u8> = v
                .iter()
                .map(|&a| to_e4m3((a / sc).clamp(-448.0, 448.0)))
                .collect();
            assert_codes(
                &dev.download_bytes(pq, m * k),
                &want,
                e4m3,
                E4M3_STEP,
                &format!("fp8 act case {ci}"),
            );
        }

        // NVFP4 activations: (type, act, real rows, padded rows, k, extras)
        for (ci, &(dt, act, m, m_pad, k, extras)) in [
            (DT_BF16, 3, 3usize, 5usize, 272usize, true),
            (DT_F16, 1, 2, 2, 64, false),
        ]
        .iter()
        .enumerate()
        {
            let x = round(&values(m * k, 800 + ci as u64, 3.0), dt);
            let rw = round(&values(k, 801, 1.0), dt);
            let pqs: Vec<f32> = values(k, 802, 0.5).iter().map(|v| v + 1.0).collect();
            let pqs = round(&pqs, dt);
            let smooth: Vec<f32> = values(k, 803, 2.0)
                .iter()
                .enumerate()
                .map(|(i, v)| if i % 9 == 2 { 0.0 } else { *v })
                .collect();
            let smooth = round(&smooth, dt);
            let (px, prw, ppqs, psm) = (
                dev.upload(&x, dt),
                dev.upload(&rw, dt),
                dev.upload(&pqs, dt),
                dev.upload(&smooth, dt),
            );
            let (pact, pq, psf, ps2) = (
                dev.alloc(m * k * 2),
                dev.alloc(m_pad * k / 2),
                dev.alloc(m_pad * k / 16),
                dev.alloc(m_pad * 4),
            );
            // Padding rows start out nonzero so the zeroing is observable.
            dev.ctx.compute.memset(pq, 0x5a, m_pad * k / 2).unwrap();
            unsafe {
                dk_nvfp4_quant_act(
                    px as _,
                    if dt == DT_BF16 { 2 } else { 1 },
                    act,
                    prw as _,
                    1e-5,
                    if extras { ppqs as _ } else { std::ptr::null() },
                    if extras { psm as _ } else { std::ptr::null() },
                    if extras {
                        pact as _
                    } else {
                        std::ptr::null_mut()
                    },
                    pq as _,
                    psf as _,
                    ps2 as _,
                    m as i64,
                    m_pad as i64,
                    k as i64,
                    st,
                )
            };
            let (q, sf, s2) = (
                dev.download_bytes(pq, m_pad * k / 2),
                dev.download_bytes(psf, m_pad * k / 16),
                dev.download(ps2, m_pad, DT_F32),
            );
            for r in 0..m_pad {
                let (qr, sfr) = (
                    &q[r * k / 2..(r + 1) * k / 2],
                    &sf[r * k / 16..(r + 1) * k / 16],
                );
                if r >= m {
                    assert!(
                        qr.iter().chain(sfr).all(|&b| b == 0) && s2[r] == 0.0,
                        "padding row {r}"
                    );
                    continue;
                }
                let mut raw = act_q4_ref(&x[r * k..(r + 1) * k], &rw, k, act, dt, 1e-5);
                if extras {
                    raw.iter_mut().zip(&pqs).for_each(|(v, p)| *v *= p);
                    assert_close(
                        &dev.download(pact + (r * k * 2) as u64, k, dt),
                        &raw,
                        dt,
                        1e-6,
                    );
                }
                let v: Vec<f32> = raw
                    .iter()
                    .zip(&smooth)
                    .map(|(&v, &sm)| {
                        if !extras {
                            v
                        } else if sm.abs() > 1e-12 {
                            v / sm
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let rs2 = absmax(&v) / 2688.0;
                assert_close(&s2[r..r + 1], &[rs2], DT_F32, 0.0);
                let mut want_sf = Vec::new();
                let mut want_q = Vec::new();
                for blk in v.chunks(16) {
                    let bs = to_e4m3((absmax(blk) / 6.0 / rs2).min(448.0));
                    want_sf.push(bs);
                    let total = e4m3(bs) * rs2;
                    let codes: Vec<u8> = blk
                        .iter()
                        .map(|&a| {
                            to_e2m1(if total > 0.0 {
                                (a / total).clamp(-6.0, 6.0)
                            } else {
                                0.0
                            })
                        })
                        .collect();
                    want_q.extend(codes);
                }
                assert_codes(
                    sfr,
                    &want_sf,
                    e4m3,
                    E4M3_STEP,
                    &format!("nvfp4 act case {ci} row {r} scales"),
                );
                let got_q: Vec<u8> = qr.iter().flat_map(|b| [b & 15, b >> 4]).collect();
                assert_codes(
                    &got_q,
                    &want_q,
                    e2m1,
                    E2M1_STEP,
                    &format!("nvfp4 act case {ci} row {r} codes"),
                );
            }
        }
    }

    /// Two rounds of alternating least squares for one 16-value block: codes nearest to
    /// w / scale, then the least-squares scale for those codes.
    fn als_ref(gw: &[f32], cb: &[f32]) -> (f32, Vec<usize>) {
        let nearest = |t: f32, grid: &[f32]| {
            (1..grid.len()).fold(0, |b, c| {
                if (t - grid[c]).abs() < (t - grid[b]).abs() {
                    c
                } else {
                    b
                }
            })
        };
        let mut gs = absmax(gw).max(1e-8);
        let mut codes = vec![0; 16];
        for _ in 0..2 {
            codes = gw.iter().map(|&w| nearest(w / gs, cb)).collect();
            let num: f32 = gw.iter().zip(&codes).map(|(w, &c)| w * cb[c]).sum();
            let den: f32 = codes.iter().map(|&c| cb[c] * cb[c]).sum();
            gs = (num / den.max(1e-8)).max(1e-8);
        }
        (gs, codes)
    }

    /// The offline NVFP4 quantizer (UE4M3 block scales, E2M1 codes high nibble first) and the
    /// W4A8 ConvRot quantizer (rotation scratch, channel and block scales, grid-matched codes).
    #[test]
    fn offline_weight_quantizers_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (n, k, pts) = (5usize, 96usize, 0.01f32);
        let w = values(n * k, 900, 2.0);
        let pw = dev.upload(&w, DT_F32);
        let (pq, psf) = (dev.alloc(n * k / 2), dev.alloc(n * k / 16));
        unsafe {
            dk_quantize_f32_to_nvfp4_hi_first(
                pw as _, pts, pq as _, psf as _, n as i64, k as i64, st,
            )
        };
        let (q, sf) = (
            dev.download_bytes(pq, n * k / 2),
            dev.download_bytes(psf, n * k / 16),
        );
        let mut want_sf = Vec::new();
        let mut want_q = Vec::new();
        for blk in w.chunks(16) {
            let bs = to_e4m3((absmax(blk) / 6.0 / pts).min(448.0));
            want_sf.push(bs);
            let total = e4m3(bs) * pts;
            want_q.extend(blk.iter().map(|&a| {
                to_e2m1(if total > 0.0 {
                    (a / total).clamp(-6.0, 6.0)
                } else {
                    0.0
                })
            }));
        }
        assert_codes(&sf, &want_sf, e4m3, E4M3_STEP, "nvfp4 weight scales");
        let got_q: Vec<u8> = q.iter().flat_map(|b| [b >> 4, b & 15]).collect();
        assert_codes(&got_q, &want_q, e2m1, E2M1_STEP, "nvfp4 weight codes");

        let (n, k) = (3usize, 512usize);
        let cb: Vec<f32> = (0..16)
            .map(|i| ((i as f32 - 7.5) / 7.5).powi(3) * 0.9 + (i as f32 - 7.5) / 75.0)
            .collect();
        let w = values(n * k, 910, 0.05);
        let (pw, pcb) = (dev.upload(&w, DT_F32), dev.upload(&cb, DT_F32));
        let (pq, psr, psch, prot) = (
            dev.alloc(n * k / 2),
            dev.alloc(n * k / 16),
            dev.alloc(n * 4),
            dev.alloc(n * k * 4),
        );
        unsafe {
            dk_quantize_f32_to_w4a8_convrot256(
                pw as _, pcb as _, pq as _, psr as _, psch as _, prot as _, n as i64, k as i64, st,
            )
        };
        let rot = rotate_groups(&w, 256);
        assert_close(&dev.download(prot, n * k, DT_F32), &rot, DT_F32, 1e-7);
        let (q, sr, sch) = (
            dev.download_bytes(pq, n * k / 2),
            dev.download_bytes(psr, n * k / 16),
            dev.download(psch, n, DT_F32),
        );
        let (mut want_q, mut want_sr) = (Vec::new(), Vec::new());
        for r in 0..n {
            let blocks: Vec<(f32, Vec<usize>)> = rot[r * k..(r + 1) * k]
                .chunks(16)
                .map(|b| als_ref(b, &cb))
                .collect();
            let shifted = blocks
                .iter()
                .flat_map(|(gs, codes)| {
                    codes
                        .iter()
                        .map(|&c| (cb[c] * *gs).abs())
                        .collect::<Vec<_>>()
                })
                .fold(0f32, f32::max);
            let s_chan = (shifted / 127.0).max(1e-8);
            assert_close(&sch[r..r + 1], &[s_chan], DT_F32, 0.0);
            for (bi, (gs, _)) in blocks.iter().enumerate() {
                let code = to_e4m3((gs / s_chan).min(448.0));
                want_sr.push(code);
                let grid: Vec<f32> = cb
                    .iter()
                    .map(|c| (c * e4m3(code)).round_ties_even().clamp(-128.0, 127.0))
                    .collect();
                for &v in &rot[r * k + bi * 16..r * k + bi * 16 + 16] {
                    let t = v / s_chan;
                    want_q.push((1..16).fold(0, |b, c| {
                        if (t - grid[c]).abs() < (t - grid[b]).abs() {
                            c
                        } else {
                            b
                        }
                    }) as u8);
                }
            }
        }
        assert_codes(&sr, &want_sr, e4m3, E4M3_STEP, "w4a8 block scales");
        let got_q: Vec<u8> = q.iter().flat_map(|b| [b & 15, b >> 4]).collect();
        assert_codes(
            &got_q,
            &want_q,
            |c| cb[c as usize],
            (0.0, 0.3),
            "w4a8 codes",
        );
    }
}
