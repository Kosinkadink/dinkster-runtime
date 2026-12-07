//! C-ABI Bridge (`libdinkster_ffi.so` / `dinkster_ffi.dll`) for `python/dinkster_runtime`.
//!
//! Enables unmodified `dinkster-inference` and `dinkster-nodes` workflows (`CFGGuider`, `KSampler`,
//! `EasyCache`, `LazyCache`, `BlockSparseAttention`, `ContextWindowsManual`, `MiniMaxH3ImageToVideo`,
//! `MiniMaxH3AddGuide`, `MiniMaxH3ReferenceToVideo`, and `LTXAVModel`) to execute directly on
//! `dinkster-runtime` across any Python 3.10+ interpreter via zero-dependency `ctypes`.

use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType};
use dinkster_models::{
    llm::{LlmLoadOptions, LlmSamplingParams, Qwen3LlmModel},
    ltx2::{preprocess_ltx2_text_embeds, Ltx2AvModel},
    minimax_h3::{
        refine_minimax_h3_text_embeds, H3Conditioning, H3Keyframe, H3RefBlock, H3RefKind,
        MiniMaxH3Model,
    },
};
use dinkster_nn::runtime_ext::{
    AttentionConfig, ContextFuseKind, ContextScheduleKind, ContextWindowConfig, DenseAttentionKind,
    SinkConditioning, SolSparseConfig,
};
use serde::Deserialize;
use std::cell::RefCell;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::sync::Arc;

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_err(e: &anyhow::Error) {
    let msg = format!("{e:#}").replace('\0', " ");
    if let Ok(cs) = CString::new(msg) {
        LAST_ERR.with(|cell| *cell.borrow_mut() = cs);
    }
}

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Result<&'a str> {
    if p.is_null() {
        bail!("Null C string pointer");
    }
    Ok(CStr::from_ptr(p).to_str()?)
}

pub struct DkBackendHandle {
    pub backend: Arc<CudaBackend>,
}

pub struct DkH3EngineHandle {
    pub engine: MiniMaxH3Model,
}

pub struct DkLtx2EngineHandle {
    pub engine: Ltx2AvModel,
}

pub struct DkLlmEngineHandle {
    pub engine: Qwen3LlmModel,
}

fn dtype_from_ffi_code(code: i32) -> Result<DType> {
    match code {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::BF16),
        other => bail!("Unsupported FFI dtype_code {other} (expected 0=F32, 1=F16, 2=BF16)"),
    }
}

#[derive(Deserialize, Default)]
struct FfiKeyframeDesc {
    resolved_frame_index: f64,
    #[serde(default = "neg_one")]
    video_buf: isize,
    #[serde(default)]
    vt: usize,
    #[serde(default)]
    lat_h: usize,
    #[serde(default)]
    lat_w: usize,
    #[serde(default = "neg_one")]
    audio_buf: isize,
    #[serde(default)]
    rt: usize,
}

#[derive(Deserialize)]
struct FfiRefDesc {
    kind: String,
    #[serde(default = "neg_one")]
    video_buf: isize,
    #[serde(default)]
    latent_t: usize,
    #[serde(default)]
    latent_h: usize,
    #[serde(default)]
    latent_w: usize,
    #[serde(default = "neg_one")]
    audio_buf: isize,
    #[serde(default)]
    ref_audio_t: usize,
}

fn neg_one() -> isize {
    -1
}

fn default_vis_aug() -> f32 {
    0.999
}

fn default_aud_aug() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct FfiCondMeta {
    #[serde(default = "default_vis_aug")]
    visual_cond_noise_aug: f32,
    #[serde(default = "default_aud_aug")]
    audio_cond_noise_aug: f32,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    keyframes: Vec<FfiKeyframeDesc>,
    #[serde(default)]
    refs: Vec<FfiRefDesc>,
    #[serde(default = "neg_one")]
    denoise_mask_buf: isize,
    #[serde(default)]
    denoise_mask_h: usize,
    #[serde(default)]
    denoise_mask_w: usize,
    #[serde(default = "neg_one")]
    audio_denoise_mask_buf: isize,
}

#[derive(Deserialize, Default)]
struct FfiAttnMeta {
    #[serde(default)]
    dense: String, // "flash" | "ck_int8"
    #[serde(default)]
    use_sol: bool,
    #[serde(default = "default_one_f32")]
    sol_tau: f32,
    #[serde(default)]
    sol_topk: f32,
    #[serde(default)]
    sol_start: f32,
    #[serde(default = "default_one_f32")]
    sol_end: f32,
    #[serde(default = "default_min_tok")]
    sol_min_tokens: usize,
    #[serde(default)]
    sol_dense_blocks: String,
    #[serde(default = "default_sink_mode")]
    sol_sink_mode: String,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_min_tok() -> usize {
    1024
}

fn default_sink_mode() -> String {
    "exact_kv_and_rows".to_string()
}

impl FfiAttnMeta {
    fn to_config(&self) -> Result<AttentionConfig> {
        let dense = match self.dense.as_str() {
            "" | "flash" | "sdpa" => DenseAttentionKind::FlashBf16,
            "ck_int8" | "comfy_kitchen_int8" => DenseAttentionKind::ComfyKitchenInt8,
            other => bail!("Unknown FFI dense attention mode '{other}'"),
        };
        let sol_sparse = if self.use_sol {
            let sink_conditioning = match self.sol_sink_mode.as_str() {
                "off" | "none" => SinkConditioning::Off,
                "exact_kv" | "kv" => SinkConditioning::ExactKv,
                _ => SinkConditioning::ExactKvAndRows,
            };
            Some(SolSparseConfig {
                tau: self.sol_tau,
                topk_ratio: self.sol_topk,
                start_percent: self.sol_start,
                end_percent: self.sol_end,
                min_tokens: self.sol_min_tokens.max(64),
                dense_blocks: SolSparseConfig::parse_dense_blocks(&self.sol_dense_blocks),
                sink_conditioning,
                extra_tokens: 0,
                tail_mode: 1,
            })
        } else {
            None
        };
        Ok(AttentionConfig { dense, sol_sparse })
    }
}

#[derive(Deserialize)]
struct FfiWindowMeta {
    schedule: String,
    fuse_method: String,
    context_length: usize,
    context_overlap: usize,
    #[serde(default = "default_stride")]
    context_stride: usize,
    #[serde(default)]
    closed_loop: bool,
    #[serde(default = "default_true")]
    causal_window_fix: bool,
}

fn default_stride() -> usize {
    1
}

fn default_true() -> bool {
    true
}

impl FfiWindowMeta {
    fn to_config(&self) -> Result<ContextWindowConfig> {
        Ok(ContextWindowConfig {
            schedule: ContextScheduleKind::from_name(&self.schedule)?,
            fuse_method: ContextFuseKind::from_name(&self.fuse_method)?,
            context_length: self.context_length,
            context_overlap: self.context_overlap,
            context_stride: self.context_stride.max(1),
            closed_loop: self.closed_loop,
            causal_window_fix: self.causal_window_fix,
        })
    }
}

unsafe fn read_buf_opt(
    idx: isize,
    buf_ptrs: *const *const f32,
    buf_lens: *const usize,
    num_bufs: usize,
) -> Result<Option<Vec<f32>>> {
    if idx < 0 {
        return Ok(None);
    }
    let u = idx as usize;
    if u >= num_bufs || buf_ptrs.is_null() || buf_lens.is_null() {
        bail!("FFI tensor buffer index {u} out of bounds (num_bufs={num_bufs})");
    }
    let p = *buf_ptrs.add(u);
    let len = *buf_lens.add(u);
    if len == 0 {
        return Ok(Some(Vec::new()));
    }
    if p.is_null() {
        bail!("Null FFI tensor pointer at buffer index {u}");
    }
    Ok(Some(std::slice::from_raw_parts(p, len).to_vec()))
}

#[no_mangle]
pub extern "C" fn dk_last_error_message() -> *const c_char {
    LAST_ERR.with(|cell| cell.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn dk_backend_create(budget_bytes: usize) -> *mut DkBackendHandle {
    match CudaBackend::new(budget_bytes) {
        Ok(backend) => Box::into_raw(Box::new(DkBackendHandle { backend })),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_destroy(h: *mut DkBackendHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_peak_vram_bytes(h: *const DkBackendHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).backend.peak_vram_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_hardware_delta_bytes(h: *const DkBackendHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).backend.hardware_used_delta_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_reset_peak_stats(h: *const DkBackendHandle) {
    if !h.is_null() {
        (*h).backend.reset_peak_stats();
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_h3_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    lora_path_or_null: *const c_char,
    lora_strength: f32,
    init_cap_s_len: usize,
    init_max_embed_rows: usize,
    init_max_t_slots: usize,
    attn_json: *const c_char,
    prehoist_ts_ptr: *const f32,
    prehoist_ts_len: usize,
    extra_vmm_headroom_bytes: usize,
) -> *mut DkH3EngineHandle {
    let res = (|| -> Result<DkH3EngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = &(*backend_h).backend;
        let ckpt = cstr_to_str(ckpt_path)?;
        let lora_opt = if lora_path_or_null.is_null() {
            None
        } else {
            let s = cstr_to_str(lora_path_or_null)?;
            if s.is_empty() {
                None
            } else {
                Some(Path::new(s))
            }
        };
        let attn_meta: FfiAttnMeta = if attn_json.is_null() {
            FfiAttnMeta::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                FfiAttnMeta::default()
            } else {
                serde_json::from_str(js).context("Invalid attn_json")?
            }
        };
        let attn_cfg = attn_meta.to_config()?;
        let prehoist = if !prehoist_ts_ptr.is_null() && prehoist_ts_len > 0 {
            Some(std::slice::from_raw_parts(prehoist_ts_ptr, prehoist_ts_len))
        } else {
            None
        };
        let engine = MiniMaxH3Model::load(
            backend,
            ckpt,
            lora_opt,
            lora_strength,
            init_cap_s_len,
            init_max_embed_rows,
            init_max_t_slots,
            &attn_cfg,
            prehoist,
            extra_vmm_headroom_bytes,
        )?;
        Ok(DkH3EngineHandle { engine })
    })();

    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_engine_destroy(h: *mut DkH3EngineHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_engine_num_resident(h: *const DkH3EngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).engine.num_resident_blocks()
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_refine_text(
    h: *const DkH3EngineHandle,
    qwen_f32_ptr: *const f32,
    text_len: usize,
    out_bf16_u8_ptr: *mut u8,
) -> i32 {
    let res = (|| -> Result<()> {
        if h.is_null() || qwen_f32_ptr.is_null() || out_bf16_u8_ptr.is_null() {
            bail!("Null pointer passed to dk_h3_refine_text");
        }
        let qwen = std::slice::from_raw_parts(qwen_f32_ptr, text_len * 5120);
        let refined = (*h).engine.refine_text_embeds(qwen, text_len)?;
        std::ptr::copy_nonoverlapping(refined.as_ptr(), out_bf16_u8_ptr, refined.len());
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_refine_text_standalone(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    lora_path_or_null: *const c_char,
    lora_strength: f32,
    qwen_f32_ptr: *const f32,
    text_len: usize,
    out_bf16_u8_ptr: *mut u8,
) -> i32 {
    let res = (|| -> Result<()> {
        if backend_h.is_null() || qwen_f32_ptr.is_null() || out_bf16_u8_ptr.is_null() {
            bail!("Null pointer passed to dk_h3_refine_text_standalone");
        }
        let ckpt = Path::new(cstr_to_str(ckpt_path)?);
        let lora_opt = if lora_path_or_null.is_null() {
            None
        } else {
            let s = cstr_to_str(lora_path_or_null)?;
            if s.is_empty() {
                None
            } else {
                Some(Path::new(s))
            }
        };
        let qwen = std::slice::from_raw_parts(qwen_f32_ptr, text_len * 5120);
        let refined = refine_minimax_h3_text_embeds(
            &(*backend_h).backend,
            ckpt,
            lora_opt,
            lora_strength,
            qwen,
            text_len,
        )?;
        std::ptr::copy_nonoverlapping(refined.as_ptr(), out_bf16_u8_ptr, refined.len());
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_h3_forward_velocity(
    h: *mut DkH3EngineHandle,
    refined_bf16_ptr: *const u8,
    refined_bytes_len: usize,
    token_tags_ptr: *const i64,
    text_len: usize,
    video_x_ptr: *const f32,
    audio_carried_ptr: *const f32,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    sigma: f32,
    step_idx: usize,
    cond_json: *const c_char,
    buf_ptrs: *const *const f32,
    buf_lens: *const usize,
    num_bufs: usize,
    attn_json: *const c_char,
    window_json_or_null: *const c_char,
    out_vel_v_ptr: *mut f32,
    out_vel_a_ptr: *mut f32,
) -> i32 {
    let res = (|| -> Result<()> {
        if h.is_null()
            || refined_bf16_ptr.is_null()
            || token_tags_ptr.is_null()
            || video_x_ptr.is_null()
            || out_vel_v_ptr.is_null()
        {
            bail!("Null pointer passed to dk_h3_forward_velocity");
        }
        let refined = std::slice::from_raw_parts(refined_bf16_ptr, refined_bytes_len);
        let tags = std::slice::from_raw_parts(token_tags_ptr, text_len);
        let v_len = 24 * vid_t * orig_h * orig_w;
        let a_len = 64 * aud_t;
        let video_x = std::slice::from_raw_parts(video_x_ptr, v_len);
        let audio_carried = if aud_t > 0 && !audio_carried_ptr.is_null() {
            std::slice::from_raw_parts(audio_carried_ptr, a_len)
        } else {
            &[]
        };

        let cond = if cond_json.is_null() {
            H3Conditioning::default()
        } else {
            let cs = cstr_to_str(cond_json)?;
            if cs.is_empty() {
                H3Conditioning::default()
            } else {
                let cm: FfiCondMeta = serde_json::from_str(cs).context("Invalid cond_json")?;
                let mut keyframes = Vec::with_capacity(cm.keyframes.len());
                for kd in cm.keyframes {
                    keyframes.push(H3Keyframe {
                        resolved_frame_index: kd.resolved_frame_index,
                        video_latent: read_buf_opt(kd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        vt: kd.vt,
                        lat_h: kd.lat_h,
                        lat_w: kd.lat_w,
                        audio_latent: read_buf_opt(kd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        rt: kd.rt,
                    });
                }
                let mut refs = Vec::with_capacity(cm.refs.len());
                for rd in cm.refs {
                    refs.push(H3RefBlock {
                        kind: H3RefKind::from_name(&rd.kind)?,
                        video_latent: read_buf_opt(rd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        latent_t: rd.latent_t,
                        latent_h: rd.latent_h,
                        latent_w: rd.latent_w,
                        audio_latent: read_buf_opt(rd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        ref_audio_t: rd.ref_audio_t,
                    });
                }
                H3Conditioning {
                    keyframes,
                    refs,
                    visual_cond_noise_aug: cm.visual_cond_noise_aug,
                    audio_cond_noise_aug: cm.audio_cond_noise_aug,
                    seed: cm.seed,
                    denoise_mask: read_buf_opt(cm.denoise_mask_buf, buf_ptrs, buf_lens, num_bufs)?,
                    denoise_mask_h: cm.denoise_mask_h,
                    denoise_mask_w: cm.denoise_mask_w,
                    audio_denoise_mask: read_buf_opt(cm.audio_denoise_mask_buf, buf_ptrs, buf_lens, num_bufs)?,
                }
            }
        };

        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };

        let (vel_v, vel_a) = if !window_json_or_null.is_null() {
            let ws_str = cstr_to_str(window_json_or_null)?;
            if !ws_str.is_empty() {
                let wm: FfiWindowMeta = serde_json::from_str(ws_str).context("Invalid window_json")?;
                let cw_cfg = wm.to_config()?;
                (*h).engine.forward_windowed_velocity(
                    refined,
                    tags,
                    video_x,
                    audio_carried,
                    vid_t,
                    orig_h,
                    orig_w,
                    aud_t,
                    sigma,
                    step_idx,
                    &cond,
                    &cw_cfg,
                    &attn_cfg,
                )?
            } else {
                (*h).engine.forward_raw_velocity(
                    refined,
                    tags,
                    video_x,
                    audio_carried,
                    vid_t,
                    orig_h,
                    orig_w,
                    aud_t,
                    sigma,
                    &cond,
                    &attn_cfg,
                )?
            }
        } else {
            (*h).engine.forward_raw_velocity(
                refined,
                tags,
                video_x,
                audio_carried,
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                &cond,
                &attn_cfg,
            )?
        };

        std::ptr::copy_nonoverlapping(vel_v.as_ptr(), out_vel_v_ptr, vel_v.len());
        if aud_t > 0 && !out_vel_a_ptr.is_null() {
            std::ptr::copy_nonoverlapping(vel_a.as_ptr(), out_vel_a_ptr, vel_a.len());
        }
        Ok(())
    })();

    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_h3_forward_velocity_device(
    h: *mut DkH3EngineHandle,
    refined_bf16_ptr: *const u8,
    refined_bytes_len: usize,
    token_tags_ptr: *const i64,
    text_len: usize,
    vx_dev_ptr: *const c_void,
    ax_dev_ptr: *const c_void,
    in_dtype_code: i32,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    sigma: f32,
    cond_json: *const c_char,
    buf_ptrs: *const *const f32,
    buf_lens: *const usize,
    num_bufs: usize,
    attn_json: *const c_char,
    out_vel_v_dev_ptr: *mut c_void,
    out_vel_a_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    cuda_stream: *mut c_void,
) -> i32 {
    let res = (|| -> Result<()> {
        if h.is_null()
            || refined_bf16_ptr.is_null()
            || token_tags_ptr.is_null()
            || vx_dev_ptr.is_null()
            || out_vel_v_dev_ptr.is_null()
        {
            bail!("Null pointer passed to dk_h3_forward_velocity_device");
        }
        let refined = std::slice::from_raw_parts(refined_bf16_ptr, refined_bytes_len);
        let tags = std::slice::from_raw_parts(token_tags_ptr, text_len);
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;

        let cond = if cond_json.is_null() {
            H3Conditioning::default()
        } else {
            let cs = cstr_to_str(cond_json)?;
            if cs.is_empty() {
                H3Conditioning::default()
            } else {
                let cm: FfiCondMeta = serde_json::from_str(cs).context("Invalid cond_json")?;
                let mut keyframes = Vec::with_capacity(cm.keyframes.len());
                for kd in cm.keyframes {
                    keyframes.push(H3Keyframe {
                        resolved_frame_index: kd.resolved_frame_index,
                        video_latent: read_buf_opt(kd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        vt: kd.vt,
                        lat_h: kd.lat_h,
                        lat_w: kd.lat_w,
                        audio_latent: read_buf_opt(kd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        rt: kd.rt,
                    });
                }
                let mut refs = Vec::with_capacity(cm.refs.len());
                for rd in cm.refs {
                    refs.push(H3RefBlock {
                        kind: H3RefKind::from_name(&rd.kind)?,
                        video_latent: read_buf_opt(rd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        latent_t: rd.latent_t,
                        latent_h: rd.latent_h,
                        latent_w: rd.latent_w,
                        audio_latent: read_buf_opt(rd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        ref_audio_t: rd.ref_audio_t,
                    });
                }
                H3Conditioning {
                    keyframes,
                    refs,
                    visual_cond_noise_aug: cm.visual_cond_noise_aug,
                    audio_cond_noise_aug: cm.audio_cond_noise_aug,
                    seed: cm.seed,
                    denoise_mask: read_buf_opt(cm.denoise_mask_buf, buf_ptrs, buf_lens, num_bufs)?,
                    denoise_mask_h: cm.denoise_mask_h,
                    denoise_mask_w: cm.denoise_mask_w,
                    audio_denoise_mask: read_buf_opt(cm.audio_denoise_mask_buf, buf_ptrs, buf_lens, num_bufs)?,
                }
            }
        };

        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };

        (*h).engine.forward_raw_velocity_device(
            refined,
            tags,
            vx_dev_ptr,
            ax_dev_ptr,
            in_dt,
            out_vel_v_dev_ptr,
            out_vel_a_dev_ptr,
            out_dt,
            vid_t,
            orig_h,
            orig_w,
            aud_t,
            sigma,
            &cond,
            &attn_cfg,
            cuda_stream,
        )
    })();

    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    init_v_tok: usize,
    init_a_tok: usize,
    init_ctx_tok: usize,
    attn_json: *const c_char,
) -> *mut DkLtx2EngineHandle {
    let res = (|| -> Result<DkLtx2EngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = &(*backend_h).backend;
        let ckpt = cstr_to_str(ckpt_path)?;
        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };
        let engine = Ltx2AvModel::load(backend, ckpt, init_v_tok, init_a_tok, init_ctx_tok, &attn_cfg)?;
        Ok(DkLtx2EngineHandle { engine })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_engine_destroy(h: *mut DkLtx2EngineHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_engine_num_resident(h: *const DkLtx2EngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).engine.num_resident_blocks()
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_prehoist_sigmas(
    h: *mut DkLtx2EngineHandle,
    sigmas_ptr: *const f32,
    sigmas_len: usize,
) -> i32 {
    if h.is_null() || sigmas_ptr.is_null() || sigmas_len == 0 {
        return 0;
    }
    let sigmas = std::slice::from_raw_parts(sigmas_ptr, sigmas_len);
    (*h).engine.prehoist_sigmas(sigmas);
    0
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_preprocess_text(
    h: *const DkLtx2EngineHandle,
    raw_ctx_f32_ptr: *const f32,
    t_in: usize,
    out_v_bf16_u8: *mut u8,
    out_a_bf16_u8: *mut u8,
    out_s_conn: *mut usize,
) -> i32 {
    let res = (|| -> Result<()> {
        if h.is_null() || raw_ctx_f32_ptr.is_null() || out_v_bf16_u8.is_null() || out_a_bf16_u8.is_null() {
            bail!("Null pointer passed to dk_ltx2_preprocess_text");
        }
        let raw = std::slice::from_raw_parts(raw_ctx_f32_ptr, t_in * 6144);
        let (vb, ab, s_conn) = (*h).engine.preprocess_text(raw, t_in)?;
        std::ptr::copy_nonoverlapping(vb.as_ptr(), out_v_bf16_u8, vb.len());
        std::ptr::copy_nonoverlapping(ab.as_ptr(), out_a_bf16_u8, ab.len());
        if !out_s_conn.is_null() {
            *out_s_conn = s_conn;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_preprocess_text_standalone(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    raw_ctx_f32_ptr: *const f32,
    t_in: usize,
    out_v_bf16_u8: *mut u8,
    out_a_bf16_u8: *mut u8,
    out_s_conn: *mut usize,
) -> i32 {
    let res = (|| -> Result<()> {
        if backend_h.is_null() || raw_ctx_f32_ptr.is_null() || out_v_bf16_u8.is_null() || out_a_bf16_u8.is_null() {
            bail!("Null pointer passed to dk_ltx2_preprocess_text_standalone");
        }
        let ckpt = Path::new(cstr_to_str(ckpt_path)?);
        let raw = std::slice::from_raw_parts(raw_ctx_f32_ptr, t_in * 6144);
        let (vb, ab, s_conn) = preprocess_ltx2_text_embeds(&(*backend_h).backend, ckpt, raw, t_in)?;
        std::ptr::copy_nonoverlapping(vb.as_ptr(), out_v_bf16_u8, vb.len());
        std::ptr::copy_nonoverlapping(ab.as_ptr(), out_a_bf16_u8, ab.len());
        if !out_s_conn.is_null() {
            *out_s_conn = s_conn;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_ltx2_forward_velocity(
    h: *mut DkLtx2EngineHandle,
    v_ctx_bf16_ptr: *const u8,
    a_ctx_bf16_ptr: *const u8,
    ctx_tok: usize,
    vx_f32_ptr: *const f32,
    ax_f32_ptr: *const f32,
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    aud_t: usize,
    v_sigma: f32,
    a_sigma: f32,
    frame_rate: f32,
    attn_json: *const c_char,
    out_vel_v_ptr: *mut f32,
    out_vel_a_ptr: *mut f32,
) -> i32 {
    let res = (|| -> Result<()> {
        if h.is_null() || v_ctx_bf16_ptr.is_null() || vx_f32_ptr.is_null() || out_vel_v_ptr.is_null() {
            bail!("Null pointer passed to dk_ltx2_forward_velocity");
        }
        let v_ctx = std::slice::from_raw_parts(v_ctx_bf16_ptr, ctx_tok * 4096 * 2);
        let a_ctx = if !a_ctx_bf16_ptr.is_null() {
            std::slice::from_raw_parts(a_ctx_bf16_ptr, ctx_tok * 2048 * 2)
        } else {
            &[]
        };
        let vx = std::slice::from_raw_parts(vx_f32_ptr, 128 * vid_f * vid_h * vid_w);
        let ax = if aud_t > 0 && !ax_f32_ptr.is_null() {
            std::slice::from_raw_parts(ax_f32_ptr, 128 * aud_t)
        } else {
            &[]
        };
        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };
        let (vv, va) = (*h).engine.forward_velocity(
            v_ctx,
            a_ctx,
            ctx_tok,
            vx,
            ax,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            frame_rate,
            &attn_cfg,
        )?;
        std::ptr::copy_nonoverlapping(vv.as_ptr(), out_vel_v_ptr, vv.len());
        if aud_t > 0 && !out_vel_a_ptr.is_null() {
            std::ptr::copy_nonoverlapping(va.as_ptr(), out_vel_a_ptr, va.len());
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_ltx2_forward_velocity_device(
    h: *mut DkLtx2EngineHandle,
    v_ctx_bf16_ptr: *const u8,
    a_ctx_bf16_ptr: *const u8,
    ctx_tok: usize,
    vx_dev_ptr: *const c_void,
    ax_dev_ptr: *const c_void,
    in_dtype_code: i32,
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    aud_t: usize,
    v_sigma: f32,
    a_sigma: f32,
    frame_rate: f32,
    attn_json: *const c_char,
    out_vel_v_dev_ptr: *mut c_void,
    out_vel_a_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    cuda_stream: *mut c_void,
) -> i32 {
    let res = (|| -> Result<()> {
        if h.is_null()
            || v_ctx_bf16_ptr.is_null()
            || vx_dev_ptr.is_null()
            || out_vel_v_dev_ptr.is_null()
        {
            bail!("Null pointer passed to dk_ltx2_forward_velocity_device");
        }
        let v_ctx = std::slice::from_raw_parts(v_ctx_bf16_ptr, ctx_tok * 4096 * 2);
        let a_ctx = if !a_ctx_bf16_ptr.is_null() {
            std::slice::from_raw_parts(a_ctx_bf16_ptr, ctx_tok * 2048 * 2)
        } else {
            &[]
        };
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };
        (*h).engine.forward_velocity_device(
            v_ctx,
            a_ctx,
            ctx_tok,
            vx_dev_ptr,
            ax_dev_ptr,
            in_dt,
            out_vel_v_dev_ptr,
            out_vel_a_dev_ptr,
            out_dt,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            frame_rate,
            &attn_cfg,
            cuda_stream,
        )
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_llm_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    max_seq_len: usize,
    max_prefill_len: usize,
    rope_theta_override: f32,
) -> *mut DkLlmEngineHandle {
    let res = (|| -> Result<DkLlmEngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let ckpt = cstr_to_str(ckpt_path)?;
        let opts = LlmLoadOptions {
            max_seq_len: max_seq_len.max(256),
            max_prefill_len: max_prefill_len.max(64),
            rope_theta_override: if rope_theta_override > 0.0 {
                Some(rope_theta_override)
            } else {
                None
            },
            rms_norm_eps_override: None,
        };
        let engine = Qwen3LlmModel::load(&(*backend_h).backend, ckpt, &opts)?;
        Ok(DkLlmEngineHandle { engine })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_llm_engine_destroy(h: *mut DkLlmEngineHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_llm_generate(
    h: *mut DkLlmEngineHandle,
    prompt_ids_ptr: *const i32,
    prompt_len: usize,
    max_new_tokens: usize,
    do_sample: i32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_gen_ids_ptr: *mut i32,
    out_metrics_f64_8: *mut f64, // [load_s, prefill_ms, decode_ms, prefill_tok_s, decode_tok_s, ms_per_tok, eff_gb_s, whole_graph_flag]
) -> i32 {
    let res = (|| -> Result<()> {
        if h.is_null() || prompt_ids_ptr.is_null() || out_gen_ids_ptr.is_null() {
            bail!("Null pointer passed to dk_llm_generate");
        }
        let prompt = std::slice::from_raw_parts(prompt_ids_ptr, prompt_len);
        let sp = LlmSamplingParams {
            max_new_tokens,
            do_sample: do_sample != 0,
            temperature,
            top_k,
            top_p,
            seed,
            stop_tokens: Vec::new(),
            truncate_at_eos: false,
        };
        let r = (*h).engine.generate(prompt, &sp)?;
        std::ptr::copy_nonoverlapping(r.generated_ids.as_ptr(), out_gen_ids_ptr, r.generated_ids.len());
        if !out_metrics_f64_8.is_null() {
            let m = [
                r.load_s,
                r.prefill_ms,
                r.decode_ms,
                r.prefill_tok_per_s,
                r.decode_tok_per_s,
                r.decode_ms_per_tok,
                r.effective_gb_per_s,
                if r.whole_model_cuda_graph { 1.0 } else { 0.0 },
            ];
            std::ptr::copy_nonoverlapping(m.as_ptr(), out_metrics_f64_8, 8);
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}
