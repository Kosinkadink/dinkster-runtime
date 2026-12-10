//! Process-wide Vulkan loader, instance and ordered physical-device list.

use anyhow::{anyhow, bail, Result};
use ash::vk;
use std::ffi::{c_void, CStr};
use std::sync::OnceLock;

/// `VK_KHR_shader_bfloat16`, newer than the Vulkan headers `ash` is generated from.
pub const BFLOAT16_EXTENSION: &CStr = c"VK_KHR_shader_bfloat16";
const STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR: i32 = 1_000_141_000;
const COMPONENT_TYPE_BFLOAT16_KHR: i32 = 1_000_141_000;

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR`.
#[repr(C)]
pub struct Bfloat16Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_bfloat16_type: vk::Bool32,
    pub shader_bfloat16_dot_product: vk::Bool32,
    pub shader_bfloat16_cooperative_matrix: vk::Bool32,
}

impl Default for Bfloat16Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(
                STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
            ),
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: 0,
            shader_bfloat16_dot_product: 0,
            shader_bfloat16_cooperative_matrix: 0,
        }
    }
}

/// Subgroup-scope `VK_KHR_cooperative_matrix` shapes the GEMM kernels use: 16x16x16 with
/// FP32 accumulation, from FP16 or BF16 operands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoopMatrixSupport {
    pub f16: bool,
    pub bf16: bool,
}

/// Static description of one usable physical device.
pub struct PhysicalDeviceInfo {
    pub handle: vk::PhysicalDevice,
    pub name: String,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub limits: vk::PhysicalDeviceLimits,
    pub max_buffer_size: u64,
    pub max_memory_allocation_size: u64,
    pub device_uuid: [u8; 16],
    pub luid: Option<[u8; 8]>,
    /// `(domain, bus, device, function)` from `VK_EXT_pci_bus_info`.
    pub pci: Option<(u32, u32, u32, u32)>,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub queue_families: Vec<vk::QueueFamilyProperties>,
    pub extensions: Vec<String>,
    pub has_memory_budget: bool,
    pub has_external_memory_host: bool,
    pub min_imported_host_pointer_alignment: u64,
    pub coop_matrix: CoopMatrixSupport,
}

impl PhysicalDeviceInfo {
    pub fn has_extension(&self, name: &CStr) -> bool {
        let n = name.to_string_lossy();
        self.extensions.iter().any(|e| *e == n)
    }

    /// CPU implementations (Mesa lavapipe, SwiftShader) and integrated GPUs share host DRAM.
    pub fn is_unified_memory(&self) -> bool {
        matches!(
            self.device_type,
            vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
        )
    }
}

pub struct VulkanInstance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub api_version: u32,
    pub devices: Vec<PhysicalDeviceInfo>,
}

// SAFETY: `ash::Entry` and `ash::Instance` hold function-pointer tables and a dispatchable
// handle that Vulkan allows to be used from any thread for the calls made here.
unsafe impl Send for VulkanInstance {}
unsafe impl Sync for VulkanInstance {}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Returns the process-wide Vulkan instance, or the reason Vulkan is unavailable.
pub fn instance() -> Result<&'static VulkanInstance> {
    static INSTANCE: OnceLock<std::result::Result<VulkanInstance, String>> = OnceLock::new();
    INSTANCE
        .get_or_init(|| create().map_err(|e| format!("{e:#}")))
        .as_ref()
        .map_err(|e| anyhow!("Vulkan is unavailable: {e}"))
}

fn rank(t: vk::PhysicalDeviceType) -> u32 {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::OTHER => 3,
        _ => 4,
    }
}

fn parse_gpu_uuid_token(token: &str) -> Option<[u8; 16]> {
    let rest = token.trim().strip_prefix("GPU-")?;
    let hex: String = rest.chars().filter(|&c| c != '-').collect();
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Filters NVIDIA (`0x10de`) physical devices against `CUDA_VISIBLE_DEVICES` when set so
/// GPU-lease harnesses (`CUDA_VISIBLE_DEVICES=GPU-...` or integer ordinals) isolate Vulkan
/// devices identically to CUDA.
fn filter_cuda_visible_nvidia_devices(devices: &mut Vec<PhysicalDeviceInfo>) {
    let Ok(raw) = std::env::var("CUDA_VISIBLE_DEVICES") else {
        return;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "-1" {
        devices.retain(|d| d.vendor_id != 0x10de);
        return;
    }
    let tokens: Vec<&str> = trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return;
    }
    let uuids: Vec<[u8; 16]> = tokens
        .iter()
        .filter_map(|t| parse_gpu_uuid_token(t))
        .collect();
    let ordinals: Vec<usize> = tokens
        .iter()
        .filter_map(|t| t.parse::<usize>().ok())
        .collect();
    if uuids.is_empty() && ordinals.is_empty() {
        return;
    }
    let mut nv_ord = 0usize;
    devices.retain(|d| {
        if d.vendor_id != 0x10de {
            return true;
        }
        let my_ord = nv_ord;
        nv_ord += 1;
        uuids.contains(&d.device_uuid) || ordinals.contains(&my_ord)
    });
}

fn create() -> Result<VulkanInstance> {
    if std::env::var("DK_DISABLE_VULKAN").as_deref() == Ok("1") {
        bail!("disabled by DK_DISABLE_VULKAN=1");
    }
    let entry = unsafe { ash::Entry::load() }.map_err(|e| anyhow!("loader not found: {e}"))?;
    let loader_version =
        unsafe { entry.try_enumerate_instance_version() }?.unwrap_or(vk::API_VERSION_1_0);
    if loader_version < vk::API_VERSION_1_2 {
        bail!(
            "Vulkan loader reports {}.{}; 1.2 or newer is required",
            vk::api_version_major(loader_version),
            vk::api_version_minor(loader_version)
        );
    }
    let api_version = loader_version.min(vk::API_VERSION_1_3);
    let app = vk::ApplicationInfo::default()
        .application_name(c"dinkster-runtime")
        .engine_name(c"dinkster-hal")
        .api_version(api_version);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| anyhow!("vkCreateInstance failed: {e}"))?;

    let mut devices = Vec::new();
    let handles = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
    for handle in handles {
        if let Some(info) = unsafe { describe(&entry, &instance, handle) } {
            devices.push(info);
        }
    }
    let explicit_cpu_icd = ["VK_ICD_FILENAMES", "VK_DRIVER_FILES"].iter().any(|k| {
        std::env::var(k)
            .ok()
            .is_some_and(|v| {
                let low = v.to_ascii_lowercase();
                low.contains("lvp") || low.contains("lavapipe") || low.contains("swiftshader")
            })
    });
    let allow_cpu =
        std::env::var("DK_VULKAN_ALLOW_CPU").as_deref() == Ok("1") || explicit_cpu_icd;
    devices.retain(|d| allow_cpu || d.device_type != vk::PhysicalDeviceType::CPU);
    filter_cuda_visible_nvidia_devices(&mut devices);
    devices.sort_by_key(|d| rank(d.device_type));

    Ok(VulkanInstance {
        entry,
        instance,
        api_version,
        devices,
    })
}

/// Returns `None` for devices below Vulkan 1.2 or without buffer device address and timeline
/// semaphores, which every kernel and stream in this backend relies on.
unsafe fn describe(
    entry: &ash::Entry,
    instance: &ash::Instance,
    handle: vk::PhysicalDevice,
) -> Option<PhysicalDeviceInfo> {
    let base = instance.get_physical_device_properties(handle);
    if base.api_version < vk::API_VERSION_1_2 {
        return None;
    }
    let extensions: Vec<String> = instance
        .enumerate_device_extension_properties(handle)
        .unwrap_or_default()
        .iter()
        .filter_map(|e| e.extension_name_as_c_str().ok())
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    let has = |n: &CStr| {
        let n = n.to_string_lossy();
        extensions.iter().any(|e| *e == n)
    };

    let has_coop = has(ash::khr::cooperative_matrix::NAME);
    let has_bf16 = has(BFLOAT16_EXTENSION);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut coop_f = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut bf16_f = Bfloat16Features::default();
    let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
    if has_coop {
        feats = feats.push_next(&mut coop_f);
        if has_bf16 {
            bf16_f.p_next = feats.p_next;
            feats.p_next = &mut bf16_f as *mut Bfloat16Features as *mut c_void;
        }
    }
    instance.get_physical_device_features2(handle, &mut feats);
    if f12.buffer_device_address == 0 || f12.timeline_semaphore == 0 {
        return None;
    }
    let coop_matrix = if has_coop && coop_f.cooperative_matrix != 0 {
        let bf16_ok = has_bf16
            && bf16_f.shader_bfloat16_type != 0
            && bf16_f.shader_bfloat16_cooperative_matrix != 0;
        coop_shapes(entry, instance, handle, bf16_ok)
    } else {
        CoopMatrixSupport::default()
    };

    let has_pci = has(ash::ext::pci_bus_info::NAME);
    let has_host = has(ash::ext::external_memory_host::NAME);
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut maint3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut maint4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut id)
        .push_next(&mut maint3);
    if base.api_version >= vk::API_VERSION_1_3 {
        props = props.push_next(&mut maint4);
    }
    if has_pci {
        props = props.push_next(&mut pci);
    }
    if has_host {
        props = props.push_next(&mut host);
    }
    instance.get_physical_device_properties2(handle, &mut props);
    let limits = props.properties.limits;
    let device_type = props.properties.device_type;
    let name = props
        .properties
        .device_name_as_c_str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let memory = instance.get_physical_device_memory_properties(handle);
    let queue_families = instance.get_physical_device_queue_family_properties(handle);
    let max_memory_allocation_size = maint3.max_memory_allocation_size;
    let max_buffer_size = if base.api_version >= vk::API_VERSION_1_3 {
        maint4.max_buffer_size
    } else {
        max_memory_allocation_size
    };

    Some(PhysicalDeviceInfo {
        handle,
        name,
        device_type,
        api_version: base.api_version,
        vendor_id: base.vendor_id,
        device_id: base.device_id,
        limits,
        max_buffer_size,
        max_memory_allocation_size,
        device_uuid: id.device_uuid,
        luid: (id.device_luid_valid != 0).then_some(id.device_luid),
        pci: has_pci.then_some((
            pci.pci_domain,
            pci.pci_bus,
            pci.pci_device,
            pci.pci_function,
        )),
        memory,
        queue_families,
        has_memory_budget: has(ash::ext::memory_budget::NAME),
        has_external_memory_host: has_host,
        min_imported_host_pointer_alignment: host.min_imported_host_pointer_alignment.max(4096),
        coop_matrix,
        extensions,
    })
}

/// Which of the kernels' cooperative-matrix shapes the device lists for compute shaders.
unsafe fn coop_shapes(
    entry: &ash::Entry,
    instance: &ash::Instance,
    handle: vk::PhysicalDevice,
    bf16_ok: bool,
) -> CoopMatrixSupport {
    let mut props = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    instance.get_physical_device_properties2(handle, &mut p2);
    if !props
        .cooperative_matrix_supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
    {
        return CoopMatrixSupport::default();
    }
    let ext = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let shapes = ext
        .get_physical_device_cooperative_matrix_properties(handle)
        .unwrap_or_default();
    let lists = |ab: vk::ComponentTypeKHR| {
        shapes.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && p.a_type == ab
                && p.b_type == ab
                && p.c_type == vk::ComponentTypeKHR::FLOAT32
                && p.result_type == vk::ComponentTypeKHR::FLOAT32
                && p.scope == vk::ScopeKHR::SUBGROUP
        })
    };
    CoopMatrixSupport {
        f16: lists(vk::ComponentTypeKHR::FLOAT16),
        bf16: bf16_ok && lists(vk::ComponentTypeKHR::from_raw(COMPONENT_TYPE_BFLOAT16_KHR)),
    }
}

/// Number of usable Vulkan devices; `0` when the loader or a capable driver is missing.
pub fn device_count() -> usize {
    instance().map(|i| i.devices.len()).unwrap_or(0)
}
