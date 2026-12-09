//! Low-bit weight dequantization (FP8 E4M3, MXFP8, NVFP4, GGUF, INT8 ConvRot), activation
//! quantizers, fused M = 1 GEMVs and embedding gathers.
//!
//! The tile dequantizers expand rows `row_offset..row_offset + row_count` of a quantized
//! weight into the BF16 / FP16 workspace that the HAL GEMM then reads, so checkpoints in these
//! formats run on GPUs without native low-bit matrix units.

use super::runtime::Arg;
use super::{groups_for, program, run, run_1d, run_rows, BF16, F16};
use std::ffi::c_void;

program!(QUANT, "quant.cl");

/// Output rows per GEMV work-group: one 16-wide sub-group per row.
const GEMV_ROWS: i64 = 16;

/// BF16 / FP16 element code for a CUDA `dtype_code`, `None` for any other value.
fn half_code(dtype_code: i32) -> Option<i32> {
    match dtype_code {
        2 => Some(BF16),
        1 => Some(F16),
        _ => None,
    }
}

/// Local memory for a GEMV's staged BF16 input row.
fn staged_row(k: i32) -> Arg {
    Arg::Local(((k.max(1) as usize) * 2 + 15) & !15)
}

#[track_caller]
fn run_gemv(stream: *mut c_void, kernel: &'static str, rows: i64, args: &[Arg]) {
    if rows > 0 {
        let groups = groups_for(rows, GEMV_ROWS as u32);
        run(stream, &QUANT, kernel, [groups, 1, 1], [256, 1, 1], args);
    }
}

/// (elements, bytes) per block of a supported GGUF `ggml_type`.
fn gguf_block_info(ggml_type: u32) -> Option<(i64, i64)> {
    Some(match ggml_type {
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        20 => (32, 18),   // IQ4_NL
        23 => (256, 136), // IQ4_XS
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// Tile dequantizers
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_fp8_dequant_tile(
    w_fp8: *const u8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) {
    let Some(code) = half_code(dtype_code) else {
        return;
    };
    let total = row_count * k;
    run_1d(
        stream,
        &QUANT,
        "fp8_dequant_tile",
        total,
        &[
            Arg::ptr(w_fp8),
            Arg::ptr(w_scales),
            Arg::I32(w_scale_is_scalar),
            Arg::ptr_mut(out_tile),
            Arg::I32(code),
            Arg::I64(row_offset),
            Arg::I64(k),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_mxfp8_dequant_tile(
    w_e4m3: *const u8,
    scale_e8m0: *const u8,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) {
    let Some(code) = half_code(dtype_code) else {
        return;
    };
    let total = row_count * k;
    run_1d(
        stream,
        &QUANT,
        "mxfp8_dequant_tile",
        total,
        &[
            Arg::ptr(w_e4m3),
            Arg::ptr(scale_e8m0),
            Arg::ptr_mut(out_tile),
            Arg::I32(code),
            Arg::I64(row_offset),
            Arg::I64(k),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_nvfp4_dequant_tile(
    w_fp4: *const u8,
    sfb_ue4m3: *const u8,
    w_scale2: *const f32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) {
    let Some(code) = half_code(dtype_code) else {
        return;
    };
    if row_count * (k >> 4) <= 0 {
        return;
    }
    let total = row_count * k;
    run_1d(
        stream,
        &QUANT,
        "nvfp4_dequant_tile",
        total,
        &[
            Arg::ptr(w_fp4),
            Arg::ptr(sfb_ue4m3),
            Arg::ptr(w_scale2),
            Arg::ptr_mut(out_tile),
            Arg::I32(code),
            Arg::I64(row_offset),
            Arg::I64(k),
            Arg::I64(total),
        ],
    );
}

/// Returns false for an unsupported `ggml_type`, a `k` that is not a whole number of blocks,
/// or an output dtype other than BF16 / FP16.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_gguf_dequant_tile(
    raw_blocks: *const u8,
    ggml_type: u32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) -> bool {
    let Some((elems, bytes)) = gguf_block_info(ggml_type) else {
        return false;
    };
    if k % elems != 0 {
        return false;
    }
    if row_count <= 0 || k <= 0 {
        return true;
    }
    let Some(code) = half_code(dtype_code) else {
        return false;
    };
    let total = row_count * k;
    run_1d(
        stream,
        &QUANT,
        "gguf_dequant_tile",
        total,
        &[
            Arg::ptr(raw_blocks),
            Arg::U32(ggml_type),
            Arg::I32(elems as i32),
            Arg::I32(bytes as i32),
            Arg::ptr_mut(out_tile),
            Arg::I32(code),
            Arg::I64(row_offset * (k / elems)),
            Arg::I64(total),
        ],
    );
    true
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_dequant_convrot_i8_to_f32(
    q_weight: *const i8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    out_f32: *mut f32,
    n: i64,
    k: i64,
    group_size: i32,
    stream: *mut c_void,
) {
    run_rows(
        stream,
        &QUANT,
        "dequant_convrot",
        n,
        &[
            Arg::ptr(q_weight),
            Arg::ptr(w_scales),
            Arg::I32(w_scale_is_scalar),
            Arg::ptr_mut(out_f32),
            Arg::I64(k),
            Arg::I32(group_size),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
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
    run_rows(
        stream,
        &QUANT,
        "rotate_quant",
        n,
        &[
            Arg::ptr(w_f32),
            Arg::ptr_mut(q_out),
            Arg::ptr_mut(w_scales),
            Arg::I64(k),
            Arg::I32(group_size),
            Arg::U64(sr_seed),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn hadamard_quant(
    x: *const c_void,
    rms_w: *const c_void,
    q_out: *mut i8,
    row_scales: *mut f32,
    m: i64,
    k: i64,
    group_size: i32,
    act_mode: i32,
    rms_eps: f32,
    code: i32,
    stream: *mut c_void,
) {
    run_rows(
        stream,
        &QUANT,
        "hadamard_quant",
        m,
        &[
            Arg::Ptr(x),
            Arg::Ptr(rms_w),
            Arg::ptr_mut(q_out),
            Arg::ptr_mut(row_scales),
            Arg::I64(k),
            Arg::I32(group_size),
            Arg::I32(act_mode),
            Arg::F32(rms_eps),
            Arg::I32(code),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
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
    hadamard_quant(
        x_bf16, rms_w_bf16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, BF16, stream,
    );
}

#[allow(clippy::too_many_arguments)]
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
    hadamard_quant(
        x_f16, rms_w_f16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, F16, stream,
    );
}

/// ConvRot-256 row quantizer with an optional fused input activation (0 none, 1 GELU-tanh,
/// 2 SwiGLU, 3 RMSNorm, 4 SiTU). Invalid arguments panic, as the CUDA launcher aborts on them.
#[allow(clippy::too_many_arguments)]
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
    if num_rows == 0 || num_cols == 0 {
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
        "convrot64 fused kernel: unsupported input activation code"
    );
    assert!(
        act_code != 3 || !act_weight.is_null(),
        "convrot64 fused kernel: rms_norm activation requires a weight"
    );
    assert!(
        (0..=2).contains(&input_dtype_code),
        "convrot64 fused kernel: unsupported input dtype"
    );
    run_rows(
        stream,
        &QUANT,
        "convrot64_quant",
        num_rows,
        &[
            Arg::Ptr(input),
            Arg::ptr_mut(output),
            Arg::ptr_mut(scales),
            Arg::I64(num_cols),
            Arg::I32(input_dtype_code),
            Arg::I32(stochastic as i32),
            Arg::I32(act_code),
            Arg::U64(seed),
            Arg::Ptr(act_weight),
            Arg::F32(act_eps),
        ],
    );
}

/// M = 1 ConvRot INT8 GEMV with the activation quantizer as its prologue. Returns false where
/// the CUDA launcher rejects the arguments.
#[allow(clippy::too_many_arguments)]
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
    if n > i32::MAX as i64
        || k > i32::MAX as i64
        || k % 256 != 0
        || (weight as usize) % 16 != 0
        || (weight_scale_size != 1 && weight_scale_size != n)
        || !(0..=4).contains(&act_code)
        || (act_code == 3 && act_weight.is_null())
        || !(0..=2).contains(&input_dtype_code)
        || !(0..=2).contains(&output_dtype_code)
    {
        return false;
    }
    let groups = groups_for(n, GEMV_ROWS as u32).min(256);
    run(
        stream,
        &QUANT,
        "int8_gemv_convrot",
        [groups, 1, 1],
        [256, 1, 1],
        &[
            Arg::Ptr(input),
            Arg::I32(input_dtype_code),
            Arg::I32(act_code),
            Arg::Ptr(act_weight),
            Arg::F32(act_eps),
            Arg::Ptr(weight),
            Arg::Ptr(weight_scales),
            Arg::I64(weight_scale_size),
            Arg::Ptr(bias),
            Arg::I32(has_bias as i32),
            Arg::ptr_mut(output),
            Arg::I32(output_dtype_code),
            Arg::I32(n as i32),
            Arg::I32(k as i32),
            Arg::Ptr(residual),
            Arg::Local(k as usize),
        ],
    );
    true
}

#[allow(clippy::too_many_arguments)]
unsafe fn int8_dequant_epilogue(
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
    code: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &QUANT,
        "int8_dequant_epilogue",
        m * n,
        &[
            Arg::ptr(c_i32),
            Arg::ptr(row_scales),
            Arg::ptr(w_scales),
            Arg::I32(w_scale_is_scalar),
            Arg::ptr(bias_f32),
            Arg::Ptr(residual),
            Arg::ptr(gate_or_scale),
            Arg::ptr(seg_ids),
            Arg::ptr_mut(out),
            Arg::I64(m),
            Arg::I64(n),
            Arg::I32(epilogue_mode),
            Arg::I32(code),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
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
    int8_dequant_epilogue(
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
        BF16,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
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
    int8_dequant_epilogue(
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
        F16,
        stream,
    );
}

// ---------------------------------------------------------------------------------------------
// Activation scaling and FP8 activation quantization
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_apply_prequant_or_smooth(
    x_in: *const c_void,
    pre_quant_scale: *const c_void,
    smooth_scale: *const c_void,
    x_out: *mut c_void,
    dtype_code: i32,
    rows: i64,
    k: i64,
    stream: *mut c_void,
) {
    let Some(code) = half_code(dtype_code) else {
        return;
    };
    run_1d(
        stream,
        &QUANT,
        "apply_prequant_or_smooth",
        rows * k,
        &[
            Arg::Ptr(x_in),
            Arg::Ptr(pre_quant_scale),
            Arg::Ptr(smooth_scale),
            Arg::ptr_mut(x_out),
            Arg::I64(rows),
            Arg::I64(k),
            Arg::I32(code),
        ],
    );
}

/// Per-tensor FP8 E4M3 activation quantizer (act_mode: 0 none, 1 GELU-tanh, 2 SwiGLU,
/// 3 RMSNorm). With a static scale it quantizes directly; otherwise it caches the activated
/// rows, reduces their absmax into `d_scale_out[1]` and writes the scale to `d_scale_out[0]`.
#[allow(clippy::too_many_arguments)]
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
    let code = if dtype_code == 2 { BF16 } else { F16 };
    if !d_static_input_scale.is_null() {
        run_rows(
            stream,
            &QUANT,
            "fp8_quant_static",
            m,
            &[
                Arg::Ptr(x),
                Arg::I32(act_mode),
                Arg::Ptr(rms_w),
                Arg::F32(rms_eps),
                Arg::ptr(d_static_input_scale),
                Arg::ptr_mut(q_fp8_out),
                Arg::I64(k),
                Arg::I32(code),
            ],
        );
        return;
    }
    let max_bits = d_scale_out.add(1);
    run(
        stream,
        &QUANT,
        "fp8_reset_max",
        [1, 1, 1],
        [1, 1, 1],
        &[Arg::ptr_mut(max_bits)],
    );
    run_rows(
        stream,
        &QUANT,
        "fp8_absmax",
        m,
        &[
            Arg::Ptr(x),
            Arg::I32(act_mode),
            Arg::Ptr(rms_w),
            Arg::F32(rms_eps),
            Arg::ptr_mut(act_cache_scratch),
            Arg::ptr_mut(max_bits),
            Arg::I64(k),
            Arg::I32(code),
        ],
    );
    run(
        stream,
        &QUANT,
        "fp8_finalize_scale",
        [1, 1, 1],
        [1, 1, 1],
        &[Arg::ptr(max_bits), Arg::ptr_mut(d_scale_out)],
    );
    run_1d(
        stream,
        &QUANT,
        "fp8_quant_scaled",
        m * k,
        &[
            Arg::ptr(act_cache_scratch),
            Arg::ptr(d_scale_out),
            Arg::ptr_mut(q_fp8_out),
            Arg::I64(m * k),
            Arg::I32(code),
        ],
    );
}

// ---------------------------------------------------------------------------------------------
// Fused M = 1 GEMVs (act_mode: 0 none, 1 SwiGLU, 2 RMSNorm, 3 GELU-tanh)
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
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
    run_gemv(
        stream,
        "bf16_gemv",
        n as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::Ptr(rms_w_bf16),
            Arg::F32(rms_eps),
            Arg::Ptr(weight_bf16),
            Arg::Ptr(bias_bf16),
            Arg::Ptr(residual_bf16),
            Arg::ptr_mut(out_bf16),
            Arg::I32(n),
            Arg::I32(k),
            Arg::I32(act_mode),
            staged_row(k),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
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
    run_gemv(
        stream,
        "fp8_gemv",
        n as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::Ptr(rms_w_bf16),
            Arg::F32(rms_eps),
            Arg::ptr(w_fp8),
            Arg::ptr(w_scales),
            Arg::I32(w_scale_is_scalar),
            Arg::Ptr(bias_bf16),
            Arg::Ptr(residual_bf16),
            Arg::ptr_mut(out_bf16),
            Arg::I32(n),
            Arg::I32(k),
            Arg::I32(act_mode),
            staged_row(k),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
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
    // Every row is 16-byte aligned exactly when the base is and K % 16 == 0.
    let vec16 = k % 16 == 0 && (w_e4m3 as usize) % 16 == 0;
    run_gemv(
        stream,
        "mxfp8_gemv",
        n as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::Ptr(rms_w_bf16),
            Arg::F32(rms_eps),
            Arg::ptr(w_e4m3),
            Arg::ptr(scale_e8m0),
            Arg::Ptr(bias_bf16),
            Arg::Ptr(residual_bf16),
            Arg::ptr_mut(out_bf16),
            Arg::I32(n),
            Arg::I32(k),
            Arg::I32(act_mode),
            Arg::I32(vec16 as i32),
            staged_row(k),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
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
    run_gemv(
        stream,
        "nvfp4_gemv",
        n as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::Ptr(rms_w_bf16),
            Arg::F32(rms_eps),
            Arg::Ptr(pre_quant_scale_bf16),
            Arg::Ptr(smooth_scale_bf16),
            Arg::ptr_mut(x_act_out_bf16),
            Arg::ptr(w_fp4),
            Arg::ptr(sfb_ue4m3),
            Arg::ptr(w_scale2),
            Arg::Ptr(bias_bf16),
            Arg::Ptr(residual_bf16),
            Arg::ptr_mut(out_bf16),
            Arg::I32(n),
            Arg::I32(k),
            Arg::I32(act_mode),
            staged_row(k),
        ],
    );
}

/// Returns false for an unsupported `ggml_type`, a `k` that is not a whole number of blocks, or
/// a staged input row above the CUDA kernel's 96 KiB shared-memory limit.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_gguf_gemv_fused_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    raw_blocks: *const u8,
    ggml_type: u32,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    act_mode: i32,
    stream: *mut c_void,
) -> bool {
    let Some((elems, bytes)) = gguf_block_info(ggml_type) else {
        return false;
    };
    if k as i64 % elems != 0 {
        return false;
    }
    if n <= 0 || k <= 0 {
        return true;
    }
    if ((k as usize) * 2 + 15) & !15 > 96 * 1024 {
        return false;
    }
    run_gemv(
        stream,
        "gguf_gemv",
        n as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::Ptr(rms_w_bf16),
            Arg::F32(rms_eps),
            Arg::ptr(raw_blocks),
            Arg::U32(ggml_type),
            Arg::I32(elems as i32),
            Arg::I32(bytes as i32),
            Arg::Ptr(bias_bf16),
            Arg::Ptr(residual_bf16),
            Arg::ptr_mut(out_bf16),
            Arg::I32(n),
            Arg::I32(k),
            Arg::I32(act_mode),
            staged_row(k),
        ],
    );
    true
}

/// `y += up . (down . x)` for one token, with the rank-R midpoint in `mid_f32_scratch`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_svd_residual_m1_bf16(
    x_act_bf16: *const c_void,
    down_bf16: *const c_void,
    up_bf16: *const c_void,
    mid_f32_scratch: *mut f32,
    y_inout_bf16: *mut c_void,
    n: i32,
    k: i32,
    r: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 || r <= 0 {
        return;
    }
    run_gemv(
        stream,
        "svd_down",
        r as i64,
        &[
            Arg::Ptr(x_act_bf16),
            Arg::Ptr(down_bf16),
            Arg::ptr_mut(mid_f32_scratch),
            Arg::I32(r),
            Arg::I32(k),
        ],
    );
    run_1d(
        stream,
        &QUANT,
        "svd_up_add",
        n as i64,
        &[
            Arg::ptr(mid_f32_scratch),
            Arg::Ptr(up_bf16),
            Arg::ptr_mut(y_inout_bf16),
            Arg::I32(n),
            Arg::I32(r),
        ],
    );
}

// ---------------------------------------------------------------------------------------------
// Embedding gathers
// ---------------------------------------------------------------------------------------------

/// BF16 rows, or INT8 rows times their scale with an optional ConvRot-256 un-rotation; token
/// ids are clamped to the vocabulary.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_llm_embed_gather_bf16(
    weight: *const c_void,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    is_int8: i32,
    convrot_group_size: i32,
    token_ids_dev: *const i32,
    out_bf16: *mut c_void,
    num_tokens: i32,
    vocab_size: i32,
    dim: i32,
    stream: *mut c_void,
) {
    if num_tokens <= 0 || dim <= 0 {
        return;
    }
    run(
        stream,
        &QUANT,
        "llm_embed_gather",
        [num_tokens as u32, groups_for(dim as i64, 256), 1],
        [256, 1, 1],
        &[
            Arg::Ptr(weight),
            Arg::ptr(w_scales),
            Arg::I32(w_scale_is_scalar),
            Arg::I32(is_int8),
            Arg::I32(convrot_group_size),
            Arg::ptr(token_ids_dev),
            Arg::ptr_mut(out_bf16),
            Arg::I32(vocab_size),
            Arg::I32(dim),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_llm_embed_gather_fp8_bf16(
    w_fp8: *const u8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    token_ids_dev: *const i32,
    out_bf16: *mut c_void,
    num_tokens: i32,
    vocab_size: i32,
    dim: i32,
    stream: *mut c_void,
) {
    if num_tokens <= 0 || dim <= 0 {
        return;
    }
    let total = num_tokens as i64 * dim as i64;
    run_1d(
        stream,
        &QUANT,
        "fp8_embed_gather",
        total,
        &[
            Arg::ptr(w_fp8),
            Arg::ptr(w_scales),
            Arg::I32(w_scale_is_scalar),
            Arg::ptr(token_ids_dev),
            Arg::ptr_mut(out_bf16),
            Arg::I32(vocab_size),
            Arg::I32(dim),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_int8_embedding_gather_bf16(
    weight: *const i8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    token_ids: *const i64,
    out_bf16: *mut c_void,
    num_tokens: i64,
    dim: i64,
    stream: *mut c_void,
) {
    let total = num_tokens * dim;
    run_1d(
        stream,
        &QUANT,
        "int8_embed_gather",
        total,
        &[
            Arg::ptr(weight),
            Arg::ptr(w_scales),
            Arg::I32(w_scale_is_scalar),
            Arg::ptr(token_ids),
            Arg::ptr_mut(out_bf16),
            Arg::I64(dim),
            Arg::I64(total),
        ],
    );
}

// ---------------------------------------------------------------------------------------------
// Hardware-specific GEMMs without an Intel matrix-engine kernel: they report "not run" and the
// callers take their fallback paths.
// ---------------------------------------------------------------------------------------------

/// `false` makes the caller run the HAL INT8 GEMM plus `dk_int8_dequant_epilogue_*`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_cutlass_int8_dequant(
    _a: *const c_void,
    _b: *const c_void,
    _xs: *const c_void,
    _ws: *const c_void,
    _bias: *const c_void,
    _d: *mut c_void,
    _m: i64,
    _n: i64,
    _k: i64,
    _out_dtype_code: i32,
    _stream: *mut c_void,
) -> bool {
    false
}

/// `false` makes the caller run the HAL INT8 GEMM plus `dk_int8_dequant_epilogue_*`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_cutlass_int8_dequant_residual(
    _a: *const c_void,
    _b: *const c_void,
    _xs: *const c_void,
    _ws: *const c_void,
    _bias: *const c_void,
    _rscale: *const c_void,
    _resid: *const c_void,
    _d: *mut c_void,
    _m: i64,
    _n: i64,
    _k: i64,
    _out_dtype_code: i32,
    _stream: *mut c_void,
) -> bool {
    false
}

/// `false` makes the caller dequantize NVFP4 tiles into the workspace and run the HAL GEMM.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_nvfp4_gemm(
    _a_fp4: *const u8,
    _b_fp4: *const u8,
    _sfa_ue4m3: *const u8,
    _sfb_ue4m3: *const u8,
    _act_scale2: *const f32,
    _w_scale2: *const f32,
    _bias_f32: *const f32,
    _residual: *const c_void,
    _gate_or_scale: *const f32,
    _seg_ids: *const i32,
    _out: *mut c_void,
    _dtype_code: i32,
    _m_real: i64,
    _m_pad: i64,
    _n: i64,
    _k: i64,
    _epilogue_mode: i32,
    _stream: *mut c_void,
) -> bool {
    false
}

/// `false` makes the caller dequantize NVFP4 tiles into the workspace and run the HAL GEMM.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_nvfp4_w4a16_mma_gemm(
    _a: *const c_void,
    _b_fp4: *const u8,
    _sfb: *const u8,
    _w_scale2: *const f32,
    _bias_f32: *const f32,
    _out: *mut c_void,
    _dtype_code: i32,
    _m: i64,
    _n: i64,
    _k: i64,
    _stream: *mut c_void,
) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, close, f16_val, signed, DevBuf, Gpu};

    /// Deterministic bytes.
    fn bytes(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761) | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 11) as u8
            })
            .collect()
    }

    fn bf16r(v: f32) -> f32 {
        bf16_val(bf16_bits(v))
    }

    /// f32 -> FP16 bits, round to nearest even.
    fn f16_rne(v: f32) -> u16 {
        let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
        if v.is_nan() {
            return 0x7e00;
        }
        let a = v.abs() as f64;
        if a >= 65520.0 {
            return sign | 0x7c00;
        }
        if a < 2f64.powi(-14) {
            return sign | (a * 2f64.powi(24)).round_ties_even() as u16;
        }
        let mut e = -14;
        while a >= 2f64.powi(e + 1) {
            e += 1;
        }
        let mut mant = ((a / 2f64.powi(e) - 1.0) * 1024.0).round_ties_even() as u16;
        if mant == 1024 {
            e += 1;
            mant = 0;
        }
        if e > 15 {
            return sign | 0x7c00;
        }
        sign | (((e + 15) as u16) << 10) | mant
    }

    fn f16r(v: f32) -> f32 {
        f16_val(f16_rne(v))
    }

    /// OCP FP8 E4M3FN: bias 7, no infinities, S.1111.111 is NaN.
    fn e4m3_val(b: u8) -> f64 {
        let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
        let e = ((b >> 3) & 15) as i32;
        let m = (b & 7) as f64;
        if b & 0x7f == 0x7f {
            f64::NAN
        } else if e == 0 {
            s * m / 8.0 * 2f64.powi(-6)
        } else {
            s * (1.0 + m / 8.0) * 2f64.powi(e - 7)
        }
    }

    /// Nearest E4M3 code (ties to even), saturating at 448.
    fn e4m3_encode(v: f64) -> u8 {
        let sign = if v.is_sign_negative() { 0x80 } else { 0 };
        let a = v.abs().min(448.0);
        let mut best = 0u8;
        let mut err = f64::INFINITY;
        for c in 0u8..=0x7e {
            let e = (e4m3_val(c) - a).abs();
            if e < err || (e == err && c & 1 == 0) {
                best = c;
                err = e;
            }
        }
        best | sign
    }

    /// E2M1: sign bit 3, two exponent bits with bias 1, one mantissa bit.
    fn e2m1_val(n: u8) -> f64 {
        let s = if n & 8 != 0 { -1.0 } else { 1.0 };
        let e = ((n >> 1) & 3) as i32;
        let m = (n & 1) as f64;
        s * if e == 0 {
            m * 0.5
        } else {
            (1.0 + m / 2.0) * 2f64.powi(e - 1)
        }
    }

    fn e2m1_encode(v: f64) -> u8 {
        let sign = if v < 0.0 { 8 } else { 0 };
        let mut best = 0u8;
        let mut err = f64::INFINITY;
        for c in 0u8..8 {
            let e = (e2m1_val(c) - v.abs()).abs();
            if e < err || (e == err && c & 1 == 0) {
                best = c;
                err = e;
            }
        }
        best | sign
    }

    fn up_bf16(gpu: &Gpu, v: &[f32]) -> DevBuf<u16> {
        gpu.upload(&v.iter().map(|&x| bf16_bits(x)).collect::<Vec<_>>())
    }

    #[track_caller]
    fn assert_bits(got: u16, want: f64, half: bool, what: &str) {
        if want.is_nan() {
            let g = if half { f16_val(got) } else { bf16_val(got) };
            assert!(g.is_nan(), "{what}: got {g}, want NaN");
        } else {
            let w = if half {
                f16_rne(want as f32)
            } else {
                bf16_bits(want as f32)
            };
            assert_eq!(got, w, "{what}: got {got:#06x}, want {w:#06x} ({want})");
        }
    }

    #[test]
    fn test_xpu_quant_fp8_mxfp8_nvfp4_tiles_are_exact() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();

        // Every E4M3 code at scale 1, including subnormals and NaN.
        let codes: Vec<u8> = (0..=255).collect();
        let dcodes = gpu.upload(&codes);
        let one = gpu.upload(&[1.0f32]);
        let out = gpu.alloc::<u16>(256);
        unsafe {
            dk_fp8_dequant_tile(
                dcodes.ptr().cast(),
                one.ptr().cast(),
                1,
                out.ptr_mut(),
                2,
                0,
                1,
                256,
                s,
            )
        };
        for (c, &g) in gpu.download(&out).iter().enumerate() {
            assert_bits(g, e4m3_val(c as u8), false, "fp8 code");
        }

        // Per-row scaled FP8 weights; FP16 tile of rows 1..4.
        let (rows, k) = (5usize, 37usize);
        let w = signed(rows * k, 3, 2.5);
        let mut scales = vec![0f32; rows];
        let mut q = vec![0u8; rows * k];
        for r in 0..rows {
            let amax = w[r * k..(r + 1) * k]
                .iter()
                .fold(0f32, |a, v| a.max(v.abs()));
            scales[r] = amax / 448.0 * (r + 1) as f32;
            for c in 0..k {
                q[r * k + c] = e4m3_encode(w[r * k + c] as f64 / scales[r] as f64);
            }
        }
        let (dq, ds) = (gpu.upload(&q), gpu.upload(&scales));
        let out = gpu.alloc::<u16>(3 * k);
        unsafe {
            dk_fp8_dequant_tile(
                dq.ptr().cast(),
                ds.ptr().cast(),
                0,
                out.ptr_mut(),
                1,
                1,
                3,
                k as i64,
                s,
            )
        };
        for (i, &g) in gpu.download(&out).iter().enumerate() {
            let r = 1 + i / k;
            let want = (e4m3_val(q[r * k + i % k]) * scales[r] as f64) as f32;
            assert_bits(g, want as f64, true, "fp8 tile");
        }

        // MXFP8: E4M3 elements with one E8M0 exponent per 32; 0xff reads as zero.
        let (rows, k) = (3usize, 96usize);
        let w = signed(rows * k, 5, 40.0);
        let exps: Vec<u8> = (0..rows * k / 32)
            .map(|i| {
                if i == 4 {
                    255
                } else {
                    118 + (i as u8 * 3) % 17
                }
            })
            .collect();
        let q: Vec<u8> = (0..rows * k)
            .map(|i| {
                let e = exps[i / 32];
                e4m3_encode(if e == 255 {
                    w[i] as f64
                } else {
                    w[i] as f64 / 2f64.powi(e as i32 - 127)
                })
            })
            .collect();
        let (dq, de) = (gpu.upload(&q), gpu.upload(&exps));
        let out = gpu.alloc::<u16>(2 * k);
        for half in [false, true] {
            unsafe {
                dk_mxfp8_dequant_tile(
                    dq.ptr().cast(),
                    de.ptr().cast(),
                    out.ptr_mut(),
                    if half { 1 } else { 2 },
                    1,
                    2,
                    k as i64,
                    s,
                )
            };
            for (i, &g) in gpu.download(&out).iter().enumerate() {
                let e = exps[(k + i) / 32];
                let scale = if e == 255 {
                    0.0
                } else {
                    2f64.powi(e as i32 - 127)
                };
                assert_bits(
                    g,
                    (e4m3_val(q[k + i]) * scale) as f32 as f64,
                    half,
                    "mxfp8 tile",
                );
            }
        }

        // NVFP4: E2M1 pairs (low nibble first), a UE4M3 scale per 16 and an FP32 scale per row.
        let (rows, k) = (4usize, 48usize);
        let w = signed(rows * k, 7, 3.0);
        let mut ws2 = vec![0f32; rows];
        let mut sfb = vec![0u8; rows * k / 16];
        let mut nib = vec![0u8; rows * k];
        for r in 0..rows {
            let amax = w[r * k..(r + 1) * k]
                .iter()
                .fold(0f32, |a, v| a.max(v.abs()));
            ws2[r] = amax / (448.0 * 6.0);
            for b in 0..k / 16 {
                let blk = &w[r * k + b * 16..r * k + b * 16 + 16];
                let bmax = blk.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
                let sb = e4m3_encode(bmax / 6.0 / ws2[r] as f64) & 0x7f;
                sfb[r * k / 16 + b] = sb;
                let dec = (e4m3_val(sb) * ws2[r] as f64) as f32 as f64;
                for (j, &v) in blk.iter().enumerate() {
                    nib[r * k + b * 16 + j] = if dec > 0.0 {
                        e2m1_encode(v as f64 / dec)
                    } else {
                        0
                    };
                }
            }
        }
        let packed: Vec<u8> = nib.chunks(2).map(|p| p[0] | (p[1] << 4)).collect();
        let (dw, dsf, ds2) = (gpu.upload(&packed), gpu.upload(&sfb), gpu.upload(&ws2));
        let out = gpu.alloc::<u16>(3 * k);
        for half in [false, true] {
            unsafe {
                dk_nvfp4_dequant_tile(
                    dw.ptr().cast(),
                    dsf.ptr().cast(),
                    ds2.ptr().cast(),
                    out.ptr_mut(),
                    if half { 1 } else { 2 },
                    1,
                    3,
                    k as i64,
                    s,
                )
            };
            for (i, &g) in gpu.download(&out).iter().enumerate() {
                let (r, c) = (1 + i / k, i % k);
                let sc = (e4m3_val(sfb[r * k / 16 + c / 16]) * ws2[r] as f64) as f32;
                let want = (e2m1_val(nib[r * k + c]) * sc as f64) as f32;
                assert_bits(g, want as f64, half, "nvfp4 tile");
            }
        }
    }

    const IQ4NL: [f64; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];

    /// Positions of the FP16 scale fields in each block, by ggml_type.
    fn gguf_half_fields(t: u32) -> &'static [usize] {
        match t {
            2 | 6 | 8 | 20 | 23 => &[0],
            3 | 7 | 12 | 13 => &[0, 2],
            10 => &[80, 82],
            11 => &[108],
            14 => &[208],
            _ => unreachable!(),
        }
    }

    fn gguf_get_scale_min_k4(j: usize, q: &[u8]) -> (f64, f64) {
        if j < 4 {
            ((q[j] & 63) as f64, (q[j + 4] & 63) as f64)
        } else {
            (
                ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4)) as f64,
                ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f64,
            )
        }
    }

    /// One block dequantized as ggml's dequantize_row_* loops do, exactly in f64.
    fn ggml_decode(t: u32, b: &[u8]) -> Vec<f64> {
        let h = |o: usize| f16_val(u16::from_le_bytes([b[o], b[o + 1]])) as f64;
        let mut y = Vec::new();
        match t {
            2 | 3 | 20 => {
                let (d, qs) = (h(0), if t == 3 { &b[4..20] } else { &b[2..18] });
                let m = if t == 3 { h(2) } else { 0.0 };
                let f = |n: u8| match t {
                    2 => (n as f64 - 8.0) * d,
                    3 => n as f64 * d + m,
                    _ => d * IQ4NL[n as usize],
                };
                y.extend(qs.iter().map(|&q| f(q & 15)));
                y.extend(qs.iter().map(|&q| f(q >> 4)));
            }
            6 | 7 => {
                let o = if t == 6 { 2 } else { 4 };
                let (d, m) = (h(0), if t == 7 { h(2) } else { 0.0 });
                let qh = u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
                let qs = &b[o + 4..o + 20];
                let mut hi = vec![0.0; 16];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = ((qs[j] as u32 & 15) | xh0) as f64;
                    let x1 = ((qs[j] as u32 >> 4) | xh1) as f64;
                    if t == 6 {
                        y.push((x0 - 16.0) * d);
                        hi[j] = (x1 - 16.0) * d;
                    } else {
                        y.push(x0 * d + m);
                        hi[j] = x1 * d + m;
                    }
                }
                y.extend(hi);
            }
            8 => y.extend(b[2..34].iter().map(|&q| q as i8 as f64 * h(0))),
            10 => {
                let (scales, d, dmin) = (&b[0..16], h(80), h(82));
                let mut is = 0;
                for n in 0..2 {
                    let q = &b[16 + n * 32..48 + n * 32];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let sc = scales[is];
                            is += 1;
                            let (dl, ml) = (d * (sc & 15) as f64, dmin * (sc >> 4) as f64);
                            for l in 0..16 {
                                y.push(dl * ((q[l + 16 * half] >> shift) & 3) as f64 - ml);
                            }
                        }
                    }
                }
            }
            11 => {
                let (hm, d) = (&b[0..32], h(108));
                let raw = &b[96..108];
                let w = |i: usize| {
                    u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])
                };
                let (kmask1, kmask2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
                let (a0, a1, tmp) = (w(0), w(1), w(2));
                let aux = [
                    (a0 & kmask2) | ((tmp & kmask1) << 4),
                    (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
                    ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
                    ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
                ];
                let scales: Vec<i8> = aux
                    .iter()
                    .flat_map(|a| a.to_le_bytes())
                    .map(|v| v as i8)
                    .collect();
                let (mut is, mut m) = (0, 1u8);
                for n in 0..2 {
                    let q = &b[32 + n * 32..64 + n * 32];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let dl = d * (scales[is] as f64 - 32.0);
                            is += 1;
                            for l in 16 * half..16 * half + 16 {
                                let sub = if hm[l] & m != 0 { 0.0 } else { 4.0 };
                                y.push(dl * (((q[l] >> shift) & 3) as f64 - sub));
                            }
                        }
                        m <<= 1;
                    }
                }
            }
            12 | 13 => {
                let (d, dmin, scales) = (h(0), h(2), &b[4..16]);
                let (qh, qs) = if t == 13 {
                    (&b[16..48], &b[48..176])
                } else {
                    (&b[0..0], &b[16..144])
                };
                let (mut u1, mut u2) = (1u8, 2u8);
                for (is, j) in (0..256).step_by(64).enumerate() {
                    let q = &qs[j / 2..j / 2 + 32];
                    let (sc1, m1) = gguf_get_scale_min_k4(2 * is, scales);
                    let (sc2, m2) = gguf_get_scale_min_k4(2 * is + 1, scales);
                    let hb = |l: usize, u: u8| if t == 13 && qh[l] & u != 0 { 16.0 } else { 0.0 };
                    for l in 0..32 {
                        y.push(d * sc1 * ((q[l] & 15) as f64 + hb(l, u1)) - dmin * m1);
                    }
                    for l in 0..32 {
                        y.push(d * sc2 * ((q[l] >> 4) as f64 + hb(l, u2)) - dmin * m2);
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            14 => {
                let d = h(208);
                for n in 0..2 {
                    let (ql, qh, sc) = (&b[n * 64..], &b[128 + n * 32..], &b[192 + n * 8..]);
                    let mut yy = [0.0; 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) as f64 - 32.0;
                        let q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) as f64 - 32.0;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as f64 - 32.0;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as f64 - 32.0;
                        yy[l] = d * sc[is] as i8 as f64 * q1;
                        yy[l + 32] = d * sc[is + 2] as i8 as f64 * q2;
                        yy[l + 64] = d * sc[is + 4] as i8 as f64 * q3;
                        yy[l + 96] = d * sc[is + 6] as i8 as f64 * q4;
                    }
                    y.extend(yy);
                }
            }
            23 => {
                let (d, sh) = (h(0), u16::from_le_bytes([b[2], b[3]]));
                for ib in 0..8 {
                    let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) as u16
                        | (((sh >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls as f64 - 32.0);
                    let qs = &b[8 + 16 * ib..24 + 16 * ib];
                    y.extend(qs.iter().map(|&q| dl * IQ4NL[(q & 15) as usize]));
                    y.extend(qs.iter().map(|&q| dl * IQ4NL[(q >> 4) as usize]));
                }
            }
            _ => unreachable!(),
        }
        y
    }

    /// `rows` rows of `blocks` random blocks of type `t` with finite FP16 scales, and their values.
    fn gguf_weights(t: u32, rows: usize, blocks: usize, seed: u32) -> (Vec<u8>, Vec<f64>) {
        let (_, bb) = gguf_block_info(t).unwrap();
        let bb = bb as usize;
        let mut raw = bytes(rows * blocks * bb, seed);
        let hs = bytes(rows * blocks * 4, seed + 1);
        for (i, blk) in raw.chunks_mut(bb).enumerate() {
            for (f, &o) in gguf_half_fields(t).iter().enumerate() {
                let r = hs[i * 4 + f * 2] as u16 | ((hs[i * 4 + f * 2 + 1] as u16) << 8);
                // Exponent 8..=18 (2^-7 .. 2^3), either sign for d, positive for min.
                let bits =
                    ((r & 0x8000) * (f == 0) as u16) | ((8 + (r >> 10) % 11) << 10) | (r & 0x3ff);
                blk[o..o + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let vals = raw.chunks(bb).flat_map(|blk| ggml_decode(t, blk)).collect();
        (raw, vals)
    }

    #[test]
    fn test_xpu_quant_gguf_tiles_match_ggml_dequantization() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        for t in [2u32, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23] {
            let (elems, _) = gguf_block_info(t).unwrap();
            let (rows, k) = (3usize, 2 * elems as usize);
            let (raw, vals) = gguf_weights(t, rows, 2, t);
            let draw = gpu.upload(&raw);
            let out = gpu.alloc::<u16>(2 * k);
            for half in [false, true] {
                let ok = unsafe {
                    dk_gguf_dequant_tile(
                        draw.ptr().cast(),
                        t,
                        out.ptr_mut(),
                        if half { 1 } else { 2 },
                        1,
                        2,
                        k as i64,
                        s,
                    )
                };
                assert!(ok, "type {t}");
                for (i, &g) in gpu.download(&out).iter().enumerate() {
                    assert_bits(
                        g,
                        vals[k + i] as f32 as f64,
                        half,
                        &format!("gguf type {t} elem {i}"),
                    );
                }
            }
        }
        // Types, shapes and output dtypes the CUDA kernel declines.
        let raw = gpu.alloc::<u8>(1024);
        let out = gpu.alloc::<u16>(512);
        unsafe {
            assert!(!dk_gguf_dequant_tile(
                raw.ptr().cast(),
                9,
                out.ptr_mut(),
                2,
                0,
                1,
                32,
                s
            ));
            assert!(!dk_gguf_dequant_tile(
                raw.ptr().cast(),
                2,
                out.ptr_mut(),
                2,
                0,
                1,
                48,
                s
            ));
            assert!(!dk_gguf_dequant_tile(
                raw.ptr().cast(),
                2,
                out.ptr_mut(),
                0,
                0,
                1,
                32,
                s
            ));
            assert!(dk_gguf_dequant_tile(
                raw.ptr().cast(),
                2,
                out.ptr_mut(),
                0,
                0,
                0,
                32,
                s
            ));
        }
    }

    fn silu(v: f32) -> f32 {
        v / (1.0 + (-v).exp())
    }

    fn gelu_tanh(v: f32) -> f32 {
        0.5 * v * (1.0 + (0.797_884_6_f32 * (v + 0.044715 * v * v * v)).tanh())
    }

    fn rstd_ref(x: &[f32], eps: f32) -> f32 {
        let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
        (1.0 / (ms + eps as f64).sqrt()) as f32
    }

    /// The BF16 GEMVs' activated input row (act: 0 none, 1 SwiGLU, 2 RMSNorm, 3 GELU-tanh).
    fn gemv_act_ref(x: &[f32], k: usize, act: i32, rms_w: Option<&[f32]>, eps: f32) -> Vec<f32> {
        match act {
            2 => {
                let rstd = rstd_ref(&x[..k], eps);
                (0..k)
                    .map(|c| bf16r(bf16r(x[c] * rstd) * rms_w.map_or(1.0, |w| w[c])))
                    .collect()
            }
            1 => (0..k)
                .map(|c| bf16r(bf16r(silu(x[c])) * x[k + c]))
                .collect(),
            3 => (0..k).map(|c| bf16r(gelu_tanh(x[c]))).collect(),
            _ => x[..k].to_vec(),
        }
    }

    /// BF16-valued test data.
    fn bf16_data(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        signed(len, seed, scale).into_iter().map(bf16r).collect()
    }

    /// Dot products in f64 with their magnitude (sum of |w x|) for the tolerance.
    fn dots(w: &[f64], x: &[f32], n: usize, k: usize) -> Vec<(f64, f64)> {
        (0..n)
            .map(|r| {
                let row = &w[r * k..(r + 1) * k];
                let d = row.iter().zip(x).map(|(a, &b)| a * b as f64).sum::<f64>();
                let m = row
                    .iter()
                    .zip(x)
                    .map(|(a, &b)| (a * b as f64).abs())
                    .sum::<f64>();
                (d, m)
            })
            .collect()
    }

    #[track_caller]
    fn check_rows(got: &[f32], want: &[f64], mag: &[f64], what: &str) {
        for i in 0..want.len() {
            close(
                got[i] as f64,
                want[i],
                1.0 / 128.0,
                mag[i] / 128.0 + 1e-6,
                &format!("{what} row {i}"),
            );
        }
    }

    fn fp8_codes(len: usize, seed: u32) -> Vec<u8> {
        bytes(len, seed)
            .into_iter()
            .map(|b| if b & 0x7f == 0x7f { b & 0xf7 } else { b })
            .collect()
    }

    #[test]
    fn test_xpu_quant_gemvs_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let null = std::ptr::null::<c_void>();
        let eps = 1e-6f32;

        // BF16 weights, RMSNorm with a weight, bias and residual; K not a multiple of 8.
        let (n, k) = (37usize, 203usize);
        let x = bf16_data(2 * k, 11, 2.0);
        let w = bf16_data(n * k, 12, 0.5);
        let rw = bf16_data(k, 13, 1.0);
        let bias = bf16_data(n, 14, 1.0);
        let res = bf16_data(n, 15, 4.0);
        let (dx, dw, drw, db, dr) = (
            up_bf16(&gpu, &x),
            up_bf16(&gpu, &w),
            up_bf16(&gpu, &rw),
            up_bf16(&gpu, &bias),
            up_bf16(&gpu, &res),
        );
        let out = gpu.alloc::<u16>(n);
        let w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();
        for (act, with_epilogue) in [(2, true), (1, false)] {
            unsafe {
                dk_bf16_gemv_fused(
                    dx.ptr(),
                    drw.ptr(),
                    eps,
                    dw.ptr(),
                    if with_epilogue { db.ptr() } else { null },
                    if with_epilogue { dr.ptr() } else { null },
                    out.ptr_mut(),
                    n as i32,
                    k as i32,
                    act,
                    s,
                )
            };
            let xa = gemv_act_ref(&x, k, act, Some(&rw), eps);
            let d = dots(&w64, &xa, n, k);
            let want: Vec<f64> = (0..n)
                .map(|i| {
                    if with_epilogue {
                        res[i] as f64 + bf16r((d[i].0 + bias[i] as f64) as f32) as f64
                    } else {
                        d[i].0
                    }
                })
                .collect();
            let mag: Vec<f64> = (0..n).map(|i| d[i].1 + bias[i].abs() as f64).collect();
            check_rows(
                &gpu.download_bf16(&out),
                &want,
                &mag,
                &format!("bf16 gemv act {act}"),
            );
        }

        // FP8 E4M3 weights with per-row scales.
        let (n, k) = (21usize, 96usize);
        let q = fp8_codes(n * k, 21);
        let ws: Vec<f32> = (0..n).map(|r| 0.01 * (r + 1) as f32).collect();
        let (dq, dws) = (gpu.upload(&q), gpu.upload(&ws));
        let out = gpu.alloc::<u16>(n);
        unsafe {
            dk_fp8_gemv_fused_bf16(
                dx.ptr(),
                null,
                eps,
                dq.ptr().cast(),
                dws.ptr().cast(),
                0,
                db.ptr(),
                dr.ptr(),
                out.ptr_mut(),
                n as i32,
                k as i32,
                0,
                s,
            )
        };
        let w64: Vec<f64> = q
            .iter()
            .enumerate()
            .map(|(i, &c)| e4m3_val(c) * ws[i / k] as f64)
            .collect();
        let d = dots(&w64, &x[..k], n, k);
        let want: Vec<f64> = (0..n)
            .map(|i| res[i] as f64 + bf16r((d[i].0 + bias[i] as f64) as f32) as f64)
            .collect();
        let mag: Vec<f64> = (0..n).map(|i| d[i].1 + bias[i].abs() as f64).collect();
        check_rows(&gpu.download_bf16(&out), &want, &mag, "fp8 gemv");

        // MXFP8 with RMSNorm and no norm weight; residual added in FP32.
        let (n, k) = (19usize, 64usize);
        let q = fp8_codes(n * k, 31);
        let exps: Vec<u8> = bytes(n * k / 32, 32)
            .into_iter()
            .map(|b| 120 + b % 10)
            .collect();
        let (dq, de) = (gpu.upload(&q), gpu.upload(&exps));
        let out = gpu.alloc::<u16>(n);
        unsafe {
            dk_mxfp8_gemv_fused_bf16(
                dx.ptr(),
                null,
                eps,
                dq.ptr().cast(),
                de.ptr().cast(),
                null,
                dr.ptr(),
                out.ptr_mut(),
                n as i32,
                k as i32,
                2,
                s,
            )
        };
        let w64: Vec<f64> = (0..n * k)
            .map(|i| e4m3_val(q[i]) * 2f64.powi(exps[i / 32] as i32 - 127))
            .collect();
        let d = dots(&w64, &gemv_act_ref(&x, k, 2, None, eps), n, k);
        let want: Vec<f64> = (0..n).map(|i| d[i].0 + res[i] as f64).collect();
        let mag: Vec<f64> = d.iter().map(|v| v.1).collect();
        check_rows(&gpu.download_bf16(&out), &want, &mag, "mxfp8 gemv");

        // NVFP4 with GELU-tanh, pre-quant and smooth scales (one smooth entry zero) and the
        // activated row written back.
        let (n, k) = (18usize, 64usize);
        let nib = bytes(n * k, 41);
        let packed: Vec<u8> = nib
            .chunks(2)
            .map(|p| (p[0] & 15) | ((p[1] & 15) << 4))
            .collect();
        let sfb: Vec<u8> = bytes(n * k / 16, 42)
            .into_iter()
            .map(|b| 0x30 + b % 16)
            .collect();
        let ws2: Vec<f32> = (0..n).map(|r| 0.02 + 0.001 * r as f32).collect();
        let pqs = bf16_data(k, 43, 1.5);
        let mut sm: Vec<f32> = bf16_data(k, 44, 2.0)
            .into_iter()
            .map(|v| v.abs() + 0.25)
            .collect();
        sm[5] = 0.0;
        let (dw, dsf, ds2, dp, dsm) = (
            gpu.upload(&packed),
            gpu.upload(&sfb),
            gpu.upload(&ws2),
            up_bf16(&gpu, &pqs),
            up_bf16(&gpu, &sm),
        );
        let act_out = gpu.alloc::<u16>(k);
        let out = gpu.alloc::<u16>(n);
        unsafe {
            dk_nvfp4_gemv_fused_bf16(
                dx.ptr(),
                null,
                eps,
                dp.ptr(),
                dsm.ptr(),
                act_out.ptr_mut(),
                dw.ptr().cast(),
                dsf.ptr().cast(),
                ds2.ptr().cast(),
                db.ptr(),
                dr.ptr(),
                out.ptr_mut(),
                n as i32,
                k as i32,
                3,
                s,
            )
        };
        let xa: Vec<f32> = gemv_act_ref(&x, k, 3, None, eps)
            .iter()
            .zip(&pqs)
            .map(|(a, p)| a * p)
            .collect();
        let got_act = gpu.download_bf16(&act_out);
        for c in 0..k {
            close(
                got_act[c] as f64,
                xa[c] as f64,
                1.0 / 128.0,
                1e-3,
                "nvfp4 x_act_out",
            );
        }
        let xs: Vec<f32> = xa
            .iter()
            .zip(&sm)
            .map(|(&a, &m)| if m.abs() > 1e-12 { bf16r(a / m) } else { 0.0 })
            .collect();
        let w64: Vec<f64> = (0..n * k)
            .map(|i| e2m1_val(nib[i] & 15) * e4m3_val(sfb[i / 16]) * ws2[i / k] as f64)
            .collect();
        let d = dots(&w64, &xs, n, k);
        let want: Vec<f64> = (0..n)
            .map(|i| res[i] as f64 + bf16r((d[i].0 + bias[i] as f64) as f32) as f64)
            .collect();
        let mag: Vec<f64> = (0..n).map(|i| d[i].1 + bias[i].abs() as f64).collect();
        check_rows(&gpu.download_bf16(&out), &want, &mag, "nvfp4 gemv");

        // GGUF: Q5_K with SwiGLU, Q8_0 with bias; unsupported type and oversized K decline.
        for (t, act, n, blocks) in [(13u32, 1, 17usize, 2usize), (8, 0, 9, 3)] {
            let (elems, _) = gguf_block_info(t).unwrap();
            let k = blocks * elems as usize;
            let xg = bf16_data(2 * k, 50 + t, 2.0);
            let (raw, vals) = gguf_weights(t, n, blocks, 60 + t);
            let (dxg, draw) = (up_bf16(&gpu, &xg), gpu.upload(&raw));
            let out = gpu.alloc::<u16>(n);
            let bias_ptr = if act == 0 { db.ptr() } else { null };
            let ok = unsafe {
                dk_gguf_gemv_fused_bf16(
                    dxg.ptr(),
                    null,
                    eps,
                    draw.ptr().cast(),
                    t,
                    bias_ptr,
                    null,
                    out.ptr_mut(),
                    n as i32,
                    k as i32,
                    act,
                    s,
                )
            };
            assert!(ok);
            let d = dots(&vals, &gemv_act_ref(&xg, k, act, None, eps), n, k);
            let want: Vec<f64> = (0..n)
                .map(|i| d[i].0 + if act == 0 { bias[i] as f64 } else { 0.0 })
                .collect();
            let mag: Vec<f64> = d.iter().map(|v| v.1).collect();
            check_rows(
                &gpu.download_bf16(&out),
                &want,
                &mag,
                &format!("gguf {t} gemv"),
            );
        }
        unsafe {
            assert!(!dk_gguf_gemv_fused_bf16(
                null,
                null,
                eps,
                std::ptr::null(),
                1,
                null,
                null,
                std::ptr::null_mut(),
                4,
                32,
                0,
                s
            ));
            assert!(!dk_gguf_gemv_fused_bf16(
                null,
                null,
                eps,
                std::ptr::null(),
                8,
                null,
                null,
                std::ptr::null_mut(),
                4,
                49_184,
                0,
                s
            ));
        }

        // SVDQuant rank-5 residual for one token.
        let (n, k, r) = (40usize, 70usize, 5usize);
        let down = bf16_data(r * k, 71, 0.5);
        let upw = bf16_data(n * r, 72, 0.5);
        let y0 = bf16_data(n, 73, 3.0);
        let (dd, du, dy) = (
            up_bf16(&gpu, &down),
            up_bf16(&gpu, &upw),
            up_bf16(&gpu, &y0),
        );
        let mid = gpu.alloc::<f32>(r);
        unsafe {
            dk_svd_residual_m1_bf16(
                dx.ptr(),
                dd.ptr(),
                du.ptr(),
                mid.ptr_mut().cast(),
                dy.ptr_mut(),
                n as i32,
                k as i32,
                r as i32,
                s,
            )
        };
        let down64: Vec<f64> = down.iter().map(|&v| v as f64).collect();
        let m = dots(&down64, &x[..k], r, k);
        let got_mid = gpu.download(&mid);
        for i in 0..r {
            close(got_mid[i] as f64, m[i].0, 1e-5, m[i].1 * 1e-6, "svd mid");
        }
        let got = gpu.download_bf16(&dy);
        for i in 0..n {
            let a: f64 = (0..r).map(|j| m[j].0 * upw[i * r + j] as f64).sum();
            close(got[i] as f64, y0[i] as f64 + a, 1.0 / 128.0, 1e-3, "svd y");
        }
    }

    /// Applies the normalized regular Hadamard transform H4 x ... x H4 (`digits` factors, so
    /// groups of 4^digits) to each aligned group of `v`, zero-padding a partial last group.
    /// H4 is 0.5 * (all-ones with the anti-diagonal negated); it is symmetric and orthogonal.
    fn hadamard_groups(v: &[f64], digits: u32) -> Vec<f64> {
        let g = 4usize.pow(digits);
        let h4 = |a: usize, b: usize| if b == 3 - a { -0.5 } else { 0.5 };
        let h = |i: usize, j: usize| {
            (0..digits)
                .map(|t| h4((i >> (2 * t)) & 3, (j >> (2 * t)) & 3))
                .product::<f64>()
        };
        let mut out = vec![0.0; v.len()];
        for (gi, chunk) in v.chunks(g).enumerate() {
            for i in 0..chunk.len() {
                out[gi * g + i] = chunk.iter().enumerate().map(|(j, &x)| h(i, j) * x).sum();
            }
        }
        out
    }

    #[test]
    fn test_xpu_quant_convrot_weights_round_trip_through_the_hadamard_rotation() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();

        // Dequantize: rotated INT8 * scale, rotated back. Group 256 over whole groups rounds
        // through FP16; group 256 with a partial group and group 64 stay in FP32.
        for (k, group, digits, tol) in [
            (512usize, 256, 4, 1.0 / 1024.0),
            (300, 256, 4, 1e-6),
            (200, 64, 3, 1e-6),
        ] {
            let n = 3usize;
            let q: Vec<i8> = bytes(n * k, k as u32)
                .into_iter()
                .map(|b| b as i8)
                .collect();
            let ws = [0.003f32, 0.02, 0.5];
            let (dq, dws) = (gpu.upload(&q), gpu.upload(&ws));
            let out = gpu.alloc::<f32>(n * k);
            unsafe {
                dk_dequant_convrot_i8_to_f32(
                    dq.ptr().cast(),
                    dws.ptr().cast(),
                    0,
                    out.ptr_mut().cast(),
                    n as i64,
                    k as i64,
                    group,
                    s,
                )
            };
            let got = gpu.download(&out);
            for r in 0..n {
                let row: Vec<f64> = q[r * k..(r + 1) * k]
                    .iter()
                    .map(|&v| v as f64 * ws[r] as f64)
                    .collect();
                let want = hadamard_groups(&row, digits);
                for c in 0..k {
                    close(
                        got[r * k + c] as f64,
                        want[c],
                        tol,
                        1e-6,
                        &format!("dequant_convrot k {k} g {group}"),
                    );
                }
            }
        }
        // Any other group size is a plain scaled copy.
        let q: Vec<i8> = (0..40).map(|i| i as i8 - 20).collect();
        let (dq, dws) = (gpu.upload(&q), gpu.upload(&[0.25f32]));
        let out = gpu.alloc::<f32>(40);
        unsafe {
            dk_dequant_convrot_i8_to_f32(
                dq.ptr().cast(),
                dws.ptr().cast(),
                1,
                out.ptr_mut().cast(),
                1,
                40,
                128,
                s,
            )
        };
        for (i, &g) in gpu.download(&out).iter().enumerate() {
            assert_eq!(g, (i as f32 - 20.0) * 0.25);
        }

        // Quantize FP32 weights: the row scale is absmax(H w) / 127 and the codes follow the FP16
        // rounding of (H w) / scale; stochastic rounding is unbiased.
        for (k, group, digits) in [(512usize, 256, 4u32), (320, 64, 3)] {
            let n = 4usize;
            let w = signed(n * k, k as u32 + 1, 1.0);
            let dw = gpu.upload(&w);
            let (q, sc) = (gpu.alloc::<i8>(n * k), gpu.alloc::<f32>(n));
            for seed in [0u64, 12345] {
                unsafe {
                    dk_rotate_quant_f32_to_i8(
                        dw.ptr().cast(),
                        q.ptr_mut().cast(),
                        sc.ptr_mut().cast(),
                        n as i64,
                        k as i64,
                        group,
                        seed,
                        s,
                    )
                };
                let (gq, gs) = (gpu.download(&q), gpu.download(&sc));
                for r in 0..n {
                    let row: Vec<f64> = w[r * k..(r + 1) * k]
                        .iter()
                        .map(|&v| f16r(v) as f64)
                        .collect();
                    let rot = hadamard_groups(&row, digits);
                    let amax = rot.iter().fold(0f64, |a, v| a.max(v.abs()));
                    close(gs[r] as f64, amax / 127.0, 2e-3, 0.0, "rotate_quant scale");
                    let got = &gq[r * k..(r + 1) * k];
                    if seed == 0 {
                        check_codes(
                            got,
                            &quant_codes(&rot, gs[r], f16r),
                            &format!("rotate_quant k {k}"),
                        );
                    } else {
                        let v: Vec<f64> = rot.iter().map(|y| y / gs[r] as f64).collect();
                        check_stochastic(got, &v, "rotate_quant sr");
                    }
                }
            }
        }

        // Embedding gather: BF16 rows copied, INT8 rows un-rotated per 256 columns; token ids
        // are clamped to the vocabulary.
        let (vocab, dim) = (5usize, 300usize);
        let qe: Vec<i8> = bytes(vocab * dim, 81)
            .into_iter()
            .map(|b| b as i8)
            .collect();
        let wse: Vec<f32> = (0..vocab).map(|t| 0.01 * (t + 1) as f32).collect();
        let toks = [3i32, -4, 9, 0];
        let (dq, dws, dt) = (gpu.upload(&qe), gpu.upload(&wse), gpu.upload(&toks));
        let out = gpu.alloc::<u16>(toks.len() * dim);
        unsafe {
            dk_llm_embed_gather_bf16(
                dq.ptr(),
                dws.ptr().cast(),
                0,
                1,
                256,
                dt.ptr().cast(),
                out.ptr_mut(),
                toks.len() as i32,
                vocab as i32,
                dim as i32,
                s,
            )
        };
        let got = gpu.download_bf16(&out);
        for (i, &t) in toks.iter().enumerate() {
            let tok = t.clamp(0, vocab as i32 - 1) as usize;
            let row: Vec<f64> = qe[tok * dim..(tok + 1) * dim]
                .iter()
                .map(|&v| v as f64 * wse[tok] as f64)
                .collect();
            let want = hadamard_groups(&row, 4);
            for c in 0..dim {
                close(
                    got[i * dim + c] as f64,
                    want[c],
                    1.0 / 256.0,
                    1e-6,
                    "llm_embed_gather int8",
                );
            }
        }
        let wb = bf16_data(vocab * dim, 82, 1.0);
        let dwb = up_bf16(&gpu, &wb);
        unsafe {
            dk_llm_embed_gather_bf16(
                dwb.ptr(),
                std::ptr::null(),
                0,
                0,
                0,
                dt.ptr().cast(),
                out.ptr_mut(),
                toks.len() as i32,
                vocab as i32,
                dim as i32,
                s,
            )
        };
        let got = gpu.download_bf16(&out);
        for (i, &t) in toks.iter().enumerate() {
            let tok = t.clamp(0, vocab as i32 - 1) as usize;
            assert_eq!(
                &got[i * dim..(i + 1) * dim],
                &wb[tok * dim..(tok + 1) * dim]
            );
        }
    }

    /// Reference INT8 codes of a rotated row as the CUDA quantizers produce them: the rotated
    /// value and the scale rounded through the activation dtype, their quotient rounded again,
    /// then to nearest.
    fn quant_codes(rot: &[f64], scale: f32, round: fn(f32) -> f32) -> Vec<i32> {
        rot.iter()
            .map(|&y| {
                (round(round(y as f32) / round(scale)) as f64)
                    .round_ties_even()
                    .clamp(-128.0, 127.0) as i32
            })
            .collect()
    }

    #[track_caller]
    fn check_codes(got: &[i8], want: &[i32], what: &str) {
        let mut off = 0;
        for (g, w) in got.iter().zip(want) {
            assert!((*g as i32 - w).abs() <= 1, "{what}: code {g}, want {w}");
            off += (*g as i32 != *w) as usize;
        }
        assert!(
            off * 20 <= want.len(),
            "{what}: {off} of {} codes differ",
            want.len()
        );
    }

    /// Stochastic rounding: every code within the dtype-rounded neighbourhood of its value,
    /// unbiased on average, and not simply round-to-nearest.
    #[track_caller]
    fn check_stochastic(got: &[i8], v: &[f64], what: &str) {
        let mut bias = 0.0;
        let mut not_nearest = 0;
        for (&g, &x) in got.iter().zip(v) {
            assert!((g as f64 - x).abs() < 2.0, "{what}: code {g} for {x}");
            bias += g as f64 - x;
            not_nearest += (g as f64 != x.round_ties_even()) as usize;
        }
        assert!(
            (bias / v.len() as f64).abs() < 0.15,
            "{what}: mean error {}",
            bias / v.len() as f64
        );
        assert!(
            not_nearest * 10 > v.len(),
            "{what}: only {not_nearest} codes rounded away from nearest"
        );
    }

    #[test]
    fn test_xpu_quant_activation_quantizers_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let null = std::ptr::null::<c_void>();
        let eps = 1e-6f32;

        // Hadamard INT8 activation quantizer: BF16 RMSNorm over groups of 256, and FP16 SwiGLU
        // over groups of 64 with a partial last group.
        let (m, k) = (3usize, 512usize);
        let x = bf16_data(m * k, 91, 3.0);
        let rw = bf16_data(k, 92, 1.0);
        let (dx, drw) = (up_bf16(&gpu, &x), up_bf16(&gpu, &rw));
        let (q, sc) = (gpu.alloc::<i8>(m * k), gpu.alloc::<f32>(m));
        unsafe {
            dk_hadamard_quant_int8_bf16(
                dx.ptr(),
                drw.ptr(),
                q.ptr_mut().cast(),
                sc.ptr_mut().cast(),
                m as i64,
                k as i64,
                256,
                2,
                eps,
                s,
            )
        };
        let (gq, gs) = (gpu.download(&q), gpu.download(&sc));
        for r in 0..m {
            let row = &x[r * k..(r + 1) * k];
            let rstd = rstd_ref(row, eps);
            let act: Vec<f64> = (0..k)
                .map(|c| bf16r(row[c] * rstd * rw[c]) as f64)
                .collect();
            let rot = hadamard_groups(&act, 4);
            let amax = rot.iter().fold(0f64, |a, v| a.max(v.abs()));
            close(
                gs[r] as f64,
                amax / 127.0,
                1e-3,
                0.0,
                "hadamard_quant bf16 scale",
            );
            check_codes(
                &gq[r * k..(r + 1) * k],
                &quant_codes(&rot, gs[r], bf16r),
                "hadamard_quant bf16",
            );
        }
        let (m, k) = (2usize, 200usize);
        let xh: Vec<f32> = signed(2 * m * k, 93, 3.0).into_iter().map(f16r).collect();
        let dxh = gpu.upload(&xh.iter().map(|&v| f16_rne(v)).collect::<Vec<_>>());
        unsafe {
            dk_hadamard_quant_int8_f16(
                dxh.ptr(),
                null,
                q.ptr_mut().cast(),
                sc.ptr_mut().cast(),
                m as i64,
                k as i64,
                64,
                1,
                eps,
                s,
            )
        };
        let (gq, gs) = (gpu.download(&q), gpu.download(&sc));
        for r in 0..m {
            let row = &xh[r * 2 * k..(r + 1) * 2 * k];
            let act: Vec<f64> = (0..k)
                .map(|c| f16r(silu(row[c]) * row[k + c]) as f64)
                .collect();
            let rot = hadamard_groups(&act, 3);
            let amax = rot.iter().fold(0f64, |a, v| a.max(v.abs()));
            close(
                gs[r] as f64,
                amax / 127.0,
                1e-3,
                0.0,
                "hadamard_quant f16 scale",
            );
            check_codes(
                &gq[r * k..r * k + k],
                &quant_codes(&rot, gs[r], f16r),
                "hadamard_quant f16",
            );
        }

        // ConvRot-256 quantizer (comfy-kitchen activation codes): none and SwiGLU in BF16,
        // RMSNorm in FP32, and stochastic rounding.
        let (m, k) = (2usize, 512usize);
        let xs = bf16_data(2 * m * k, 94, 2.0);
        let dxs = up_bf16(&gpu, &xs);
        let xf = signed(m * k, 95, 2.0);
        let rwf = signed(k, 96, 1.0);
        let (dxf, drwf) = (gpu.upload(&xf), gpu.upload(&rwf));
        for (act, code, stochastic) in [(0, 2, false), (2, 2, false), (3, 0, false), (0, 2, true)] {
            let (input, aw) = if code == 0 {
                (dxf.ptr(), drwf.ptr())
            } else {
                (dxs.ptr(), null)
            };
            unsafe {
                launch_quantize_int8_rowwise_convrot64_kernel(
                    input,
                    q.ptr_mut(),
                    sc.ptr_mut(),
                    m as i64,
                    k as i64,
                    256,
                    code,
                    stochastic,
                    act,
                    77,
                    aw,
                    eps,
                    s,
                )
            };
            let (gq, gs) = (gpu.download(&q), gpu.download(&sc));
            for r in 0..m {
                let act_row: Vec<f64> = match act {
                    2 => {
                        let row = &xs[r * 2 * k..(r + 1) * 2 * k];
                        (0..k)
                            .map(|c| silu(row[c]) as f64 * row[k + c] as f64)
                            .collect()
                    }
                    3 => {
                        let row = &xf[r * k..(r + 1) * k];
                        let rstd = rstd_ref(row, eps) as f64;
                        (0..k)
                            .map(|c| row[c] as f64 * rstd * rwf[c] as f64)
                            .collect()
                    }
                    _ => xs[r * k..(r + 1) * k].iter().map(|&v| v as f64).collect(),
                };
                let rot = hadamard_groups(&act_row, 4);
                let amax = rot.iter().fold(0f64, |a, v| a.max(v.abs()));
                close(gs[r] as f64, amax / 127.0, 1e-3, 0.0, "convrot64 scale");
                let got = &gq[r * k..(r + 1) * k];
                if stochastic {
                    let v: Vec<f64> = rot.iter().map(|y| y / gs[r] as f64).collect();
                    check_stochastic(got, &v, "convrot64 sr");
                } else {
                    let round: fn(f32) -> f32 = if code == 0 { |v| v } else { bf16r };
                    check_codes(
                        got,
                        &quant_codes(&rot, gs[r], round),
                        &format!("convrot64 act {act}"),
                    );
                }
            }
        }

        // Fused M = 1 ConvRot GEMV: its INT8 operands equal the standalone quantizer's, so the
        // output is exact against an INT32 dot of those; a bias is checked against FP64.
        let (n, k) = (37usize, 512usize);
        let wq: Vec<i8> = bytes(n * k, 97).into_iter().map(|b| b as i8).collect();
        let wsc: Vec<f32> = (0..n).map(|i| 0.001 * (i + 1) as f32).collect();
        let res = bf16_data(n, 98, 4.0);
        let bias = bf16_data(n, 99, 1.0);
        let (dwq, dwsc, dres, dbias) = (
            gpu.upload(&wq),
            gpu.upload(&wsc),
            up_bf16(&gpu, &res),
            up_bf16(&gpu, &bias),
        );
        let x1 = &xs[..k];
        let out = gpu.alloc::<u16>(n);
        let ok = unsafe {
            dk_int8_gemv_convrot_fused(
                dxs.ptr(),
                2,
                3,
                drw.ptr(),
                eps,
                dwq.ptr(),
                dwsc.ptr(),
                null,
                false,
                out.ptr_mut(),
                2,
                n as i64,
                k as i64,
                n as i64,
                dres.ptr(),
                s,
            )
        };
        assert!(ok);
        unsafe {
            launch_quantize_int8_rowwise_convrot64_kernel(
                dxs.ptr(),
                q.ptr_mut(),
                sc.ptr_mut(),
                1,
                k as i64,
                256,
                2,
                false,
                3,
                0,
                drw.ptr(),
                eps,
                s,
            )
        };
        let (qx, xsc) = (gpu.download(&q), gpu.download(&sc)[0]);
        let got = gpu.download(&out);
        for i in 0..n {
            let acc: i32 = (0..k).map(|c| wq[i * k + c] as i32 * qx[c] as i32).sum();
            let lin = bf16r(acc as f32 * xsc * wsc[i]);
            assert_eq!(got[i], bf16_bits(res[i] + lin), "int8 gemv convrot row {i}");
        }
        let ok = unsafe {
            dk_int8_gemv_convrot_fused(
                dxs.ptr(),
                2,
                0,
                null,
                eps,
                dwq.ptr(),
                dwsc.ptr(),
                dbias.ptr(),
                true,
                out.ptr_mut(),
                2,
                n as i64,
                k as i64,
                n as i64,
                null,
                s,
            )
        };
        assert!(ok);
        let rot = hadamard_groups(&x1.iter().map(|&v| v as f64).collect::<Vec<_>>(), 4);
        let got = gpu.download_bf16(&out);
        for i in 0..n {
            let row = &wq[i * k..(i + 1) * k];
            let want: f64 = row
                .iter()
                .zip(&rot)
                .map(|(&a, b)| a as f64 * b)
                .sum::<f64>()
                * wsc[i] as f64
                + bias[i] as f64;
            let amax = rot.iter().fold(0f64, |a, v| a.max(v.abs()));
            // Each INT8 activation code is off by at most about half a step of amax / 127.
            let tol = row.iter().map(|&a| (a as f64).abs()).sum::<f64>() * wsc[i] as f64 * amax
                / 127.0
                * 0.6;
            close(
                got[i] as f64,
                want,
                1.0 / 128.0,
                tol,
                "int8 gemv convrot with bias",
            );
        }
        unsafe {
            assert!(!dk_int8_gemv_convrot_fused(
                dxs.ptr(),
                2,
                0,
                null,
                eps,
                dwq.ptr(),
                dwsc.ptr(),
                null,
                false,
                out.ptr_mut(),
                2,
                n as i64,
                300,
                n as i64,
                null,
                s
            ));
            let misaligned = (dwq.ptr() as *const u8).add(1).cast();
            assert!(!dk_int8_gemv_convrot_fused(
                dxs.ptr(),
                2,
                0,
                null,
                eps,
                misaligned,
                dwsc.ptr(),
                null,
                false,
                out.ptr_mut(),
                2,
                n as i64,
                k as i64,
                n as i64,
                null,
                s
            ));
        }

        // FP8 activation quantizer: a static scale with RMSNorm, then a dynamic per-tensor
        // scale with SwiGLU (comfy-kitchen activation codes).
        let (m, k) = (3usize, 100usize);
        let xq = bf16_data(2 * m * k, 101, 3.0);
        let rwq = bf16_data(k, 102, 1.0);
        let (dxq, drwq) = (up_bf16(&gpu, &xq), up_bf16(&gpu, &rwq));
        let static_scale = gpu.upload(&[0.01f32]);
        let q8 = gpu.alloc::<u8>(m * k);
        let cache = gpu.alloc::<u16>(m * k);
        let scale_out = gpu.alloc::<f32>(2);
        unsafe {
            dk_fp8_quant_act(
                dxq.ptr(),
                2,
                3,
                drwq.ptr(),
                eps,
                static_scale.ptr().cast(),
                std::ptr::null_mut(),
                q8.ptr_mut().cast(),
                scale_out.ptr_mut().cast(),
                m as i64,
                k as i64,
                s,
            )
        };
        let got = gpu.download(&q8);
        for r in 0..m {
            let row = &xq[r * k..(r + 1) * k];
            let rstd = rstd_ref(row, eps);
            for c in 0..k {
                let v = (bf16r(bf16r(row[c] * rstd) * rwq[c]) / 0.01).clamp(-448.0, 448.0) as f64;
                close(
                    e4m3_val(got[r * k + c]),
                    v,
                    1.0 / 8.0,
                    1.0 / 512.0,
                    "fp8_quant_act static",
                );
            }
        }
        unsafe {
            dk_fp8_quant_act(
                dxq.ptr(),
                2,
                2,
                null,
                eps,
                std::ptr::null(),
                cache.ptr_mut(),
                q8.ptr_mut().cast(),
                scale_out.ptr_mut().cast(),
                m as i64,
                k as i64,
                s,
            )
        };
        let (got, gcache, gscale) = (
            gpu.download(&q8),
            gpu.download_bf16(&cache),
            gpu.download(&scale_out)[0],
        );
        let act: Vec<f32> = (0..m * k)
            .map(|i| {
                let row = &xq[(i / k) * 2 * k..];
                bf16r(bf16r(silu(row[i % k])) * row[k + i % k])
            })
            .collect();
        let amax = act.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
        close(
            gscale as f64,
            amax / 448.0,
            1.0 / 128.0,
            0.0,
            "fp8_quant_act dynamic scale",
        );
        for i in 0..m * k {
            close(
                gcache[i] as f64,
                act[i] as f64,
                1.0 / 128.0,
                1e-4,
                "fp8_quant_act cache",
            );
            close(
                e4m3_val(got[i]),
                gcache[i] as f64 / gscale as f64,
                1.0 / 16.0,
                1.0 / 1024.0,
                "fp8_quant_act dynamic",
            );
        }

        // Pre-quant and smooth scales: FP16 multiply is exact; BF16 divide, with a zero
        // smooth entry giving zero.
        let (rows, k) = (3usize, 50usize);
        let xp: Vec<f32> = signed(rows * k, 103, 2.0).into_iter().map(f16r).collect();
        let pq: Vec<f32> = signed(k, 104, 2.0).into_iter().map(f16r).collect();
        let to16 = |v: &[f32]| v.iter().map(|&a| f16_rne(a)).collect::<Vec<_>>();
        let (dxp, dpq) = (gpu.upload(&to16(&xp)), gpu.upload(&to16(&pq)));
        let outp = gpu.alloc::<u16>(rows * k);
        unsafe {
            dk_apply_prequant_or_smooth(
                dxp.ptr(),
                dpq.ptr(),
                null,
                outp.ptr_mut(),
                1,
                rows as i64,
                k as i64,
                s,
            )
        };
        for (i, &g) in gpu.download(&outp).iter().enumerate() {
            assert_eq!(g, f16_rne(xp[i] * pq[i % k]), "prequant f16");
        }
        let xb = bf16_data(rows * k, 105, 2.0);
        let mut smv = bf16_data(k, 106, 2.0);
        smv[7] = 0.0;
        let (dxb, dsm) = (up_bf16(&gpu, &xb), up_bf16(&gpu, &smv));
        unsafe {
            dk_apply_prequant_or_smooth(
                dxb.ptr(),
                null,
                dsm.ptr(),
                outp.ptr_mut(),
                2,
                rows as i64,
                k as i64,
                s,
            )
        };
        let got = gpu.download_bf16(&outp);
        for i in 0..rows * k {
            let d = smv[i % k];
            let want = if d.abs() > 1e-12 {
                xb[i] as f64 / d as f64
            } else {
                0.0
            };
            close(got[i] as f64, want, 1.0 / 128.0, 0.0, "smooth bf16");
        }
    }

    #[test]
    fn test_xpu_quant_int8_epilogue_and_embedding_gathers() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let null = std::ptr::null::<c_void>();

        // INT32 GEMM epilogue: every mode, with and without bias, scalar and per-channel scales.
        let (m, n) = (3usize, 50usize);
        let c: Vec<i32> = bytes(m * n * 2, 111)
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as i32)
            .collect();
        let rs = [0.002f32, 0.01, 0.0005];
        let ws: Vec<f32> = (0..n).map(|i| 0.01 + 0.0003 * i as f32).collect();
        let bias = signed(n, 112, 2.0);
        let res = bf16_data(m * n, 113, 4.0);
        let gate = signed(2 * n, 114, 1.5);
        let gate_bf16 = bf16_data(n, 115, 1.5);
        let seg = [1i32, 0, 1];
        let (dc, drs, dws, dbias, dres) = (
            gpu.upload(&c),
            gpu.upload(&rs),
            gpu.upload(&ws),
            gpu.upload(&bias),
            up_bf16(&gpu, &res),
        );
        let (dgate, dgb, dseg) = (
            gpu.upload(&gate),
            up_bf16(&gpu, &gate_bf16),
            gpu.upload(&seg),
        );
        let out = gpu.alloc::<u16>(m * n);
        for mode in 0..5 {
            let scalar = mode == 3;
            let with_bias = mode != 2;
            let gate_ptr = if mode == 4 { dgb.ptr() } else { dgate.ptr() };
            unsafe {
                dk_int8_dequant_epilogue_bf16(
                    dc.ptr().cast(),
                    drs.ptr().cast(),
                    dws.ptr().cast(),
                    scalar as i32,
                    if with_bias {
                        dbias.ptr().cast()
                    } else {
                        std::ptr::null()
                    },
                    dres.ptr(),
                    gate_ptr.cast(),
                    dseg.ptr().cast(),
                    out.ptr_mut(),
                    m as i64,
                    n as i64,
                    mode,
                    s,
                )
            };
            let got = gpu.download_bf16(&out);
            for i in 0..m * n {
                let (r, j) = (i / n, i % n);
                let mut v = c[i] as f32 * rs[r] * if scalar { ws[0] } else { ws[j] };
                if with_bias {
                    v += bf16r(bias[j]);
                }
                let v = bf16r(v) as f64;
                let want = match mode {
                    1 => res[i] as f64 + bf16r(gate[seg[r] as usize * n + j]) as f64 * v,
                    2 => res[i] as f64 + bf16r(gate[j]) as f64 * v,
                    3 => res[i] as f64 + v,
                    4 => res[i] as f64 + gate_bf16[j] as f64 * v,
                    _ => v,
                };
                close(
                    got[i] as f64,
                    want,
                    1.0 / 128.0,
                    1e-3,
                    &format!("int8 epilogue mode {mode}"),
                );
            }
        }
        let out16 = gpu.alloc::<u16>(m * n);
        unsafe {
            dk_int8_dequant_epilogue_f16(
                dc.ptr().cast(),
                drs.ptr().cast(),
                dws.ptr().cast(),
                0,
                std::ptr::null(),
                null,
                std::ptr::null(),
                std::ptr::null(),
                out16.ptr_mut(),
                m as i64,
                n as i64,
                0,
                s,
            )
        };
        for (i, &g) in gpu.download(&out16).iter().enumerate() {
            assert_eq!(
                g,
                f16_rne(c[i] as f32 * rs[i / n] * ws[i % n]),
                "int8 epilogue f16"
            );
        }

        // INT8 rows times their scale (64-bit token ids) and FP8 rows with clamped token ids.
        let (vocab, dim) = (6usize, 70usize);
        let w8: Vec<i8> = bytes(vocab * dim, 116)
            .into_iter()
            .map(|b| b as i8)
            .collect();
        let tscale: Vec<f32> = (0..vocab).map(|t| 0.013 * (t + 1) as f32).collect();
        let toks = [5i64, 0, 2];
        let (dw8, dts, dtok) = (gpu.upload(&w8), gpu.upload(&tscale), gpu.upload(&toks));
        let out = gpu.alloc::<u16>(toks.len() * dim);
        unsafe {
            dk_int8_embedding_gather_bf16(
                dw8.ptr().cast(),
                dts.ptr().cast(),
                0,
                dtok.ptr().cast(),
                out.ptr_mut(),
                toks.len() as i64,
                dim as i64,
                s,
            )
        };
        for (i, &g) in gpu.download(&out).iter().enumerate() {
            let t = toks[i / dim] as usize;
            assert_eq!(
                g,
                bf16_bits(w8[t * dim + i % dim] as f32 * tscale[t]),
                "int8 embedding gather"
            );
        }
        let f8 = fp8_codes(vocab * dim, 117);
        let toks32 = [4i32, -1, 17];
        let (df8, dtok32) = (gpu.upload(&f8), gpu.upload(&toks32));
        unsafe {
            dk_llm_embed_gather_fp8_bf16(
                df8.ptr().cast(),
                dts.ptr().cast(),
                1,
                dtok32.ptr().cast(),
                out.ptr_mut(),
                toks32.len() as i32,
                vocab as i32,
                dim as i32,
                s,
            )
        };
        for (i, &g) in gpu.download(&out).iter().enumerate() {
            let t = toks32[i / dim].clamp(0, vocab as i32 - 1) as usize;
            let want = (e4m3_val(f8[t * dim + i % dim]) * tscale[0] as f64) as f32;
            assert_eq!(g, bf16_bits(want), "fp8 embedding gather");
        }
    }

    #[test]
    fn test_xpu_quant_matrix_engine_gemms_decline() {
        let Some(_gpu) = Gpu::open() else { return };
        let (p, m) = (std::ptr::null::<c_void>(), std::ptr::null_mut::<c_void>());
        let (b, f, i) = (
            std::ptr::null::<u8>(),
            std::ptr::null::<f32>(),
            std::ptr::null::<i32>(),
        );
        unsafe {
            assert!(!launch_cutlass_int8_dequant(
                p, p, p, p, p, m, 64, 64, 64, 2, m
            ));
            assert!(!launch_cutlass_int8_dequant_residual(
                p, p, p, p, p, p, p, m, 64, 64, 64, 2, m
            ));
            assert!(!dk_nvfp4_gemm(
                b, b, b, b, f, f, f, p, f, i, m, 2, 64, 64, 64, 64, 0, m
            ));
            assert!(!dk_nvfp4_w4a16_mma_gemm(p, b, b, f, f, m, 2, 64, 64, 64, m));
        }
    }
}
