//! The exports that open weights, with no grant and under one, for the tests that hold
//! each of them to managed execution and the tests that look for one these lists do not
//! name.

/// What a managed call loads in place of an export that opens weights with no grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagedForm {
    /// The named export, which loads the same stage under the call's grant.
    Export(&'static str),
    /// The managed stages of the family: this is an older way into Flux.1, MiniMax H3,
    /// Wan or Qwen-Image, or another way to load a Qwen3 language model that generates.
    NewerStages,
    /// Nothing: the family has no managed form, and no managed call loads it.
    Unported,
}

use ManagedForm::{Export, NewerStages, Unported};

/// Every export that opens a weight file with no grant, with what a managed call loads in
/// its place. Each is refused on a device a managed call was given, and on every device
/// while a managed call is open; `managed_execution.rs` calls each one to see that it is.
pub const LOADS_WITHOUT_A_GRANT: &[(&str, ManagedForm)] = &[
    ("dk_vae_engine_create", Export("dk_managed_vae_engine_create")),
    ("dk_qwen3vl_encoder_create", Export("dk_managed_qwen3vl_encoder_create")),
    ("dk_minimax_audio_vae_create", Export("dk_managed_minimax_audio_vae_create")),
    ("dk_minimax_video_vae_create", Export("dk_managed_minimax_video_vae_create")),
    ("dk_h3_frame_encoder_create", Export("dk_managed_h3_frame_encoder_create")),
    ("dk_flux_sampler_create", Export("dk_managed_flux_sampler_create")),
    ("dk_flux_text_encoder_create", Export("dk_managed_flux_text_encoder_create")),
    ("dk_wan_sampler_create", Export("dk_managed_wan_sampler_create")),
    ("dk_wan_text_encoder_create", Export("dk_managed_wan_text_encoder_create")),
    ("dk_wan_video_vae_create", Export("dk_managed_wan_video_vae_create")),
    ("dk_mgpu_diffusion_engine_create_with_adapters", Export("dk_managed_h3_sampler_create")),
    ("dk_flux_engine_create", NewerStages),
    ("dk_flux_attach_adapter_hooks", NewerStages),
    ("dk_mgpu_flux_engine_create", NewerStages),
    ("dk_mgpu_flux_engine_create_on_backends", NewerStages),
    ("dk_clip_text_engine_create", NewerStages),
    ("dk_t5_encoder_create", NewerStages),
    ("dk_h3_engine_create", NewerStages),
    ("dk_h3_attach_adapter_hooks", NewerStages),
    ("dk_h3_set_static_lora_merge", NewerStages),
    ("dk_h3_clear_static_lora_merge", NewerStages),
    ("dk_h3_refine_text_standalone", NewerStages),
    ("dk_h3_refine_text_with_hooks", NewerStages),
    ("dk_minimax_image_vae_decode_f32", NewerStages),
    ("dk_wan_engine_create", NewerStages),
    ("dk_wan_attach_adapter_hooks", NewerStages),
    ("dk_mgpu_wan_engine_create", NewerStages),
    ("dk_mgpu_wan_engine_create_on_backends", NewerStages),
    ("dk_wan_vae_engine_create", NewerStages),
    ("dk_qwen_image_engine_create", NewerStages),
    ("dk_block_graph_create", Unported),
    ("dk_unet_engine_create", Unported),
    ("dk_unet_attach_adapter_hooks", Unported),
    ("dk_unet_attach_animatediff", Unported),
    ("dk_ltx2_engine_create", Unported),
    ("dk_ltx2_preprocess_text_standalone", Unported),
    ("dk_llm_engine_create", Export("dk_managed_llm_engine_create")),
    ("dk_llm_engine_create_on_backends", NewerStages),
    ("dk_mgpu_llm_engine_create", NewerStages),
    ("dk_nextdit_engine_create", Unported),
];

/// Every export that loads a stage under a grant and stands in place of no load without
/// one: the stages of Qwen-Image load under a grant alone. With the `Export` forms above
/// these are all the loads under a grant; `managed_execution.rs` calls each one.
pub const LOADS_UNDER_A_GRANT_ALONE: &[&str] =
    &["dk_managed_qwen_image_sampler_create", "dk_managed_qwen_image_text_encoder_create"];
