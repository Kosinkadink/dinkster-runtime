//! Compute kernels: SPIR-V modules compiled at build time, turned into pipelines once per
//! device and dispatched in stream order.
//!
//! Every kernel uses one pipeline layout with no descriptor sets and a 128-byte push-constant
//! range (the minimum every Vulkan device supports). Kernel arguments, including device
//! pointers as 64-bit buffer device addresses, travel in push constants, so a recorded dispatch
//! is self-contained and replays correctly from a captured graph.

use super::context::DeviceShared;
use super::stream::Stream;
use anyhow::{anyhow, bail, Result};
use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;

/// Bytes of push constants available to every kernel.
pub const PUSH_BYTES: usize = 128;
/// Largest workgroup count per grid dimension that every device supports.
pub const MAX_GROUPS: u32 = 65535;

/// A compute shader compiled to SPIR-V at build time.
pub struct Kernel {
    pub name: &'static str,
    pub spirv: &'static [u32],
}

/// Shader features a device enabled, which decide the kernels it can run.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShaderCaps {
    pub int64: bool,
    pub int16: bool,
    pub storage16: bool,
    pub storage8: bool,
    pub float16: bool,
    pub int8: bool,
    pub subgroup_size: u32,
    /// Compute shaders have clustered subgroup reductions and every subgroup holds at least
    /// 8 invocations, so clusters of up to 8 adjacent invocations reduce in registers.
    pub subgroup_clustered: bool,
    /// 16x16x16 subgroup cooperative matrices with FP32 accumulation are enabled for FP16
    /// operands and for BF16 operands.
    pub coop_f16: bool,
    pub coop_bf16: bool,
}

impl ShaderCaps {
    /// The baseline every kernel relies on: 64-bit addresses and 8/16-bit storage loads.
    pub fn runs_kernels(&self) -> bool {
        self.int64 && self.storage16 && self.storage8
    }
}

pub(crate) struct Pipelines {
    layout: vk::PipelineLayout,
    cache: Mutex<HashMap<usize, vk::Pipeline>>,
}

impl Pipelines {
    pub(crate) fn new(device: &ash::Device) -> Result<Self> {
        let range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(PUSH_BYTES as u32)];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
                None,
            )
        }?;
        Ok(Self {
            layout,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// Destroys every pipeline; called before the device is destroyed.
    pub(crate) fn destroy(&self, device: &ash::Device) {
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        unsafe {
            for (_, p) in cache.drain() {
                device.destroy_pipeline(p, None);
            }
            device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

impl DeviceShared {
    fn pipeline(&self, k: &'static Kernel) -> Result<vk::Pipeline> {
        let key = k as *const Kernel as usize;
        let mut cache = self
            .pipelines
            .cache
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(&p) = cache.get(&key) {
            return Ok(p);
        }
        if !self.caps.runs_kernels() {
            bail!(
                "Vulkan device '{}' lacks shaderInt64 or 8/16-bit storage buffer access, which compute kernels need",
                self.info.name
            );
        }
        let d = &self.device;
        let module = unsafe {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(k.spirv), None)
        }
        .map_err(|e| anyhow!("vkCreateShaderModule failed for kernel {}: {e}", k.name))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipelines.layout);
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe { d.destroy_shader_module(module, None) };
        let p = made.map_err(|(_, e)| {
            anyhow!("vkCreateComputePipelines failed for kernel {}: {e}", k.name)
        })?[0];
        cache.insert(key, p);
        Ok(p)
    }
}

/// Splits `groups` workgroups into an `(x, y)` grid within the per-dimension limit. Shaders
/// flatten it back with `gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x` and loop
/// with a grid stride, so a capped grid still covers every element.
pub fn grid(groups: u64) -> [u32; 3] {
    let g = groups.max(1);
    if g <= MAX_GROUPS as u64 {
        return [g as u32, 1, 1];
    }
    let y = g.div_ceil(MAX_GROUPS as u64).min(MAX_GROUPS as u64);
    [MAX_GROUPS, y as u32, 1]
}

impl Stream {
    pub fn shader_caps(&self) -> ShaderCaps {
        self.shared().caps
    }

    /// Whether `len` bytes at device address `address` lie inside one live allocation (or
    /// imported pinned host range) of this stream's device.
    pub fn owns_range(&self, address: u64, len: usize) -> bool {
        self.shared().segment(address, len).is_some()
    }

    /// `p`, or the device's zeroed null page when `p` is null (see `IF_SET` in `common.glsl`).
    pub fn or_null_page(&self, p: u64) -> u64 {
        if p == 0 {
            self.shared().null_page
        } else {
            p
        }
    }

    /// Records `k` with `push` as its push constants over `groups` workgroups, in stream order.
    pub fn dispatch(&self, k: &'static Kernel, push: &[u8], groups: [u32; 3]) -> Result<()> {
        if push.len() > PUSH_BYTES {
            bail!(
                "kernel {} passes {} bytes of arguments (limit {PUSH_BYTES})",
                k.name,
                push.len()
            );
        }
        if groups.contains(&0) {
            return Ok(());
        }
        let shared = self.shared();
        let pipeline = shared.pipeline(k)?;
        let layout = shared.pipelines.layout;
        self.record(|d, cmd| unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            if !push.is_empty() {
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        })
    }

    /// Dispatches `k` with a plain-old-data argument struct.
    pub fn run<T: bytemuck::Pod>(
        &self,
        k: &'static Kernel,
        args: &T,
        groups: [u32; 3],
    ) -> Result<()> {
        self.dispatch(k, bytemuck::bytes_of(args), groups)
    }
}
