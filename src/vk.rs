//! Minimal Vulkan 1.1 compute binding, loaded at run time (no import library, no crates).
//! vulkan-1.dll is opened with LoadLibraryW and every entry point is resolved through vkGetInstanceProcAddr /
//! vkGetDeviceProcAddr, volk style. Struct layouts were checked against vulkan_core.h (SDK 1.4.363) with offsetof.
#![allow(non_snake_case, non_camel_case_types, dead_code)]
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};

pub type Handle = u64;
pub type VkResult = i32;

#[cfg(windows)]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(windows)]
unsafe fn open_vulkan_loader() -> Result<(*mut c_void, *const c_void), String> {
    let wname: Vec<u16> = "vulkan-1.dll\0".encode_utf16().collect();
    let lib = LoadLibraryW(wname.as_ptr());
    if lib.is_null() {
        return Err("vulkan-1.dll not found: install a Vulkan driver".into());
    }
    let p = GetProcAddress(lib, c"vkGetInstanceProcAddr".as_ptr());
    if p.is_null() {
        return Err("vkGetInstanceProcAddr missing".into());
    }
    Ok((lib, p))
}

#[cfg(unix)]
unsafe fn open_vulkan_loader() -> Result<(*mut c_void, *const c_void), String> {
    const RTLD_NOW: i32 = 2;
    let candidates: &[&CStr] = if cfg!(target_os = "macos") {
        &[c"libvulkan.1.dylib", c"libvulkan.dylib", c"libMoltenVK.dylib"]
    } else {
        &[c"libvulkan.so.1", c"libvulkan.so"]
    };
    let mut lib = null_mut();
    for cand in candidates {
        lib = dlopen(cand.as_ptr(), RTLD_NOW);
        if !lib.is_null() {
            break;
        }
    }
    if lib.is_null() {
        return Err("libvulkan not found: install a Vulkan loader/driver (e.g. libvulkan1 / mesa-vulkan-drivers)".into());
    }
    let p = dlsym(lib, c"vkGetInstanceProcAddr".as_ptr());
    if p.is_null() {
        return Err("vkGetInstanceProcAddr missing from libvulkan".into());
    }
    Ok((lib, p))
}

pub const SUCCESS: i32 = 0;
pub const ST_APPLICATION_INFO: u32 = 0;
pub const ST_INSTANCE_CREATE_INFO: u32 = 1;
pub const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const ST_DEVICE_CREATE_INFO: u32 = 3;
pub const ST_SUBMIT_INFO: u32 = 4;
pub const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const ST_MAPPED_MEMORY_RANGE: u32 = 6;
pub const ST_FENCE_CREATE_INFO: u32 = 8;
pub const ST_BUFFER_CREATE_INFO: u32 = 12;
pub const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const ST_MEMORY_BARRIER: u32 = 46;
pub const ST_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
pub const ST_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES: u32 = 1000168000;

pub const BUF_STORAGE: u32 = 0x20;
pub const BUF_TRANSFER_SRC: u32 = 0x1;
pub const BUF_TRANSFER_DST: u32 = 0x2;
pub const MEM_DEVICE_LOCAL: u32 = 0x1;
pub const MEM_HOST_VISIBLE: u32 = 0x2;
pub const MEM_HOST_COHERENT: u32 = 0x4;
pub const MEM_HOST_CACHED: u32 = 0x8;
pub const STAGE_COMPUTE: u32 = 0x800;
pub const STAGE_TRANSFER: u32 = 0x1000;
pub const STAGE_HOST: u32 = 0x4000;
pub const ACCESS_SHADER_READ: u32 = 0x20;
pub const ACCESS_SHADER_WRITE: u32 = 0x40;
pub const ACCESS_TRANSFER_READ: u32 = 0x800;
pub const ACCESS_TRANSFER_WRITE: u32 = 0x1000;
pub const ACCESS_HOST_READ: u32 = 0x2000;
pub const ACCESS_HOST_WRITE: u32 = 0x4000;

#[repr(C)]
pub struct ApplicationInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}
#[repr(C)]
pub struct InstanceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pApplicationInfo: *const ApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}
#[repr(C)]
pub struct QueueFamilyProperties {
    pub queueFlags: u32,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: [u32; 3],
}
#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}
#[repr(C)]
pub struct DeviceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const DeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const c_void,
}
#[repr(C)]
pub struct BufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memoryTypeBits: u32,
}
#[repr(C)]
pub struct MemoryAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub allocationSize: u64,
    pub memoryTypeIndex: u32,
}
#[repr(C)]
pub struct MappedMemoryRange {
    pub sType: u32,
    pub pNext: *const c_void,
    pub memory: Handle,
    pub offset: u64,
    pub size: u64,
}
#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub codeSize: usize,
    pub pCode: *const u32,
}
#[repr(C)]
pub struct DescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptorType: u32,
    pub descriptorCount: u32,
    pub stageFlags: u32,
    pub pImmutableSamplers: *const Handle,
}
#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub bindingCount: u32,
    pub pBindings: *const DescriptorSetLayoutBinding,
}
#[repr(C)]
pub struct PushConstantRange {
    pub stageFlags: u32,
    pub offset: u32,
    pub size: u32,
}
#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const Handle,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const PushConstantRange,
}
#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: Handle,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}
#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: Handle,
    pub basePipelineHandle: Handle,
    pub basePipelineIndex: i32,
}
#[repr(C)]
pub struct DescriptorPoolSize {
    pub ty: u32,
    pub descriptorCount: u32,
}
#[repr(C)]
pub struct DescriptorPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub maxSets: u32,
    pub poolSizeCount: u32,
    pub pPoolSizes: *const DescriptorPoolSize,
}
#[repr(C)]
pub struct DescriptorSetAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub descriptorPool: Handle,
    pub descriptorSetCount: u32,
    pub pSetLayouts: *const Handle,
}
#[repr(C)]
pub struct DescriptorBufferInfo {
    pub buffer: Handle,
    pub offset: u64,
    pub range: u64,
}
#[repr(C)]
pub struct WriteDescriptorSet {
    pub sType: u32,
    pub pNext: *const c_void,
    pub dstSet: Handle,
    pub dstBinding: u32,
    pub dstArrayElement: u32,
    pub descriptorCount: u32,
    pub descriptorType: u32,
    pub pImageInfo: *const c_void,
    pub pBufferInfo: *const DescriptorBufferInfo,
    pub pTexelBufferView: *const c_void,
}
#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
}
#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub commandPool: Handle,
    pub level: u32,
    pub commandBufferCount: u32,
}
#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pInheritanceInfo: *const c_void,
}
#[repr(C)]
pub struct SubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const Handle,
    pub pWaitDstStageMask: *const u32,
    pub commandBufferCount: u32,
    pub pCommandBuffers: *const usize,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const Handle,
}
#[repr(C)]
pub struct FenceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
}
#[repr(C)]
pub struct MemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: u32,
    pub dstAccessMask: u32,
}
#[repr(C)]
pub struct BufferCopy {
    pub srcOffset: u64,
    pub dstOffset: u64,
    pub size: u64,
}
#[repr(C)]
struct MaintenanceProps3 {
    sType: u32,
    pNext: *mut c_void,
    maxPerSetDescriptors: u32,
    maxMemoryAllocationSize: u64,
}
#[repr(C)]
struct SubgroupProps {
    sType: u32,
    pNext: *mut c_void,
    subgroupSize: u32,
    supportedStages: u32,
    supportedOperations: u32,
    quadOperationsInAllStages: u32,
}
const ST_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;
#[repr(C)]
pub struct PhysProps2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub props: [u8; 824],
}

#[repr(C)]
pub struct QueryPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queryType: u32,
    pub queryCount: u32,
    pub pipelineStatistics: u32,
}

macro_rules! device_fns {
    ($( $name:ident : fn($($an:ident : $at:ty),*) -> $ret:ty ),* $(,)?) => {
        pub struct DevFns { $( pub $name: unsafe extern "system" fn($($at),*) -> $ret, )* }
        impl DevFns {
            unsafe fn load(gdpa: unsafe extern "system" fn(usize, *const c_char) -> *const c_void, dev: usize) -> Result<DevFns, String> {
                Ok(DevFns { $( $name: {
                    let n = CString::new(concat!("vk", stringify!($name))).unwrap();
                    let p = gdpa(dev, n.as_ptr());
                    if p.is_null() { return Err(format!("missing Vulkan device function vk{}", stringify!($name))); }
                    std::mem::transmute::<*const c_void, unsafe extern "system" fn($($at),*) -> $ret>(p)
                }, )* })
            }
        }
    };
}
device_fns! {
    GetDeviceQueue: fn(d: usize, fam: u32, idx: u32, q: *mut usize) -> (),
    CreateBuffer: fn(d: usize, ci: *const BufferCreateInfo, a: *const c_void, b: *mut Handle) -> VkResult,
    DestroyBuffer: fn(d: usize, b: Handle, a: *const c_void) -> (),
    GetBufferMemoryRequirements: fn(d: usize, b: Handle, r: *mut MemoryRequirements) -> (),
    AllocateMemory: fn(d: usize, ai: *const MemoryAllocateInfo, a: *const c_void, m: *mut Handle) -> VkResult,
    FreeMemory: fn(d: usize, m: Handle, a: *const c_void) -> (),
    BindBufferMemory: fn(d: usize, b: Handle, m: Handle, off: u64) -> VkResult,
    MapMemory: fn(d: usize, m: Handle, off: u64, size: u64, flags: u32, pp: *mut *mut c_void) -> VkResult,
    UnmapMemory: fn(d: usize, m: Handle) -> (),
    FlushMappedMemoryRanges: fn(d: usize, n: u32, r: *const MappedMemoryRange) -> VkResult,
    InvalidateMappedMemoryRanges: fn(d: usize, n: u32, r: *const MappedMemoryRange) -> VkResult,
    CreateShaderModule: fn(d: usize, ci: *const ShaderModuleCreateInfo, a: *const c_void, m: *mut Handle) -> VkResult,
    DestroyShaderModule: fn(d: usize, m: Handle, a: *const c_void) -> (),
    CreateDescriptorSetLayout: fn(d: usize, ci: *const DescriptorSetLayoutCreateInfo, a: *const c_void, l: *mut Handle) -> VkResult,
    DestroyDescriptorSetLayout: fn(d: usize, l: Handle, a: *const c_void) -> (),
    CreatePipelineLayout: fn(d: usize, ci: *const PipelineLayoutCreateInfo, a: *const c_void, l: *mut Handle) -> VkResult,
    DestroyPipelineLayout: fn(d: usize, l: Handle, a: *const c_void) -> (),
    CreateComputePipelines: fn(d: usize, cache: Handle, n: u32, ci: *const ComputePipelineCreateInfo, a: *const c_void, p: *mut Handle) -> VkResult,
    DestroyPipeline: fn(d: usize, p: Handle, a: *const c_void) -> (),
    CreateDescriptorPool: fn(d: usize, ci: *const DescriptorPoolCreateInfo, a: *const c_void, p: *mut Handle) -> VkResult,
    AllocateDescriptorSets: fn(d: usize, ai: *const DescriptorSetAllocateInfo, s: *mut Handle) -> VkResult,
    UpdateDescriptorSets: fn(d: usize, nw: u32, w: *const WriteDescriptorSet, nc: u32, c: *const c_void) -> (),
    CreateCommandPool: fn(d: usize, ci: *const CommandPoolCreateInfo, a: *const c_void, p: *mut Handle) -> VkResult,
    AllocateCommandBuffers: fn(d: usize, ai: *const CommandBufferAllocateInfo, cb: *mut usize) -> VkResult,
    ResetCommandBuffer: fn(cb: usize, flags: u32) -> VkResult,
    BeginCommandBuffer: fn(cb: usize, bi: *const CommandBufferBeginInfo) -> VkResult,
    EndCommandBuffer: fn(cb: usize) -> VkResult,
    CmdBindPipeline: fn(cb: usize, bp: u32, p: Handle) -> (),
    CmdBindDescriptorSets: fn(cb: usize, bp: u32, layout: Handle, first: u32, n: u32, sets: *const Handle, nd: u32, dyn_off: *const u32) -> (),
    CmdPushConstants: fn(cb: usize, layout: Handle, stages: u32, off: u32, size: u32, data: *const c_void) -> (),
    CmdDispatch: fn(cb: usize, x: u32, y: u32, z: u32) -> (),
    CmdFillBuffer: fn(cb: usize, b: Handle, off: u64, size: u64, data: u32) -> (),
    CmdCopyBuffer: fn(cb: usize, s: Handle, d: Handle, n: u32, r: *const BufferCopy) -> (),
    CmdPipelineBarrier: fn(cb: usize, src: u32, dst: u32, dep: u32, nm: u32, m: *const MemoryBarrier, nb: u32, b: *const c_void, ni: u32, i: *const c_void) -> (),
    CreateFence: fn(d: usize, ci: *const FenceCreateInfo, a: *const c_void, f: *mut Handle) -> VkResult,
    WaitForFences: fn(d: usize, n: u32, f: *const Handle, all: u32, timeout: u64) -> VkResult,
    ResetFences: fn(d: usize, n: u32, f: *const Handle) -> VkResult,
    QueueSubmit: fn(q: usize, n: u32, si: *const SubmitInfo, f: Handle) -> VkResult,
    QueueWaitIdle: fn(q: usize) -> VkResult,
    DeviceWaitIdle: fn(d: usize) -> VkResult,
    CreateQueryPool: fn(d: usize, ci: *const QueryPoolCreateInfo, a: *const c_void, p: *mut Handle) -> VkResult,
    CmdResetQueryPool: fn(cb: usize, p: Handle, first: u32, n: u32) -> (),
    CmdWriteTimestamp: fn(cb: usize, stage: u32, p: Handle, q: u32) -> (),
    GetQueryPoolResults: fn(d: usize, p: Handle, first: u32, n: u32, size: usize, data: *mut c_void, stride: u64, flags: u32) -> VkResult,
}

pub struct MemType {
    pub flags: u32,
    pub heap: u32,
}
pub struct Heap {
    pub size: u64,
    pub flags: u32,
}

pub struct DeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_type: u32,
    pub api_version: u32,
    pub max_storage_buffer_range: u32,
    pub max_compute_shared: u32,
    pub max_wg_invocations: u32,
    pub max_wg_size: [u32; 3],
    pub max_push_constants: u32,
    pub max_alloc_size: u64,
    pub mem_types: Vec<MemType>,
    pub heaps: Vec<Heap>,
    pub timestamp_period: f32,
    pub subgroup_size: u32,
    pub subgroup_shuffle: bool,
}

pub struct Buf {
    pub buf: Handle,
    pub mem: Handle,
    pub size: u64,
    pub ptr: *mut u8,
}
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

pub struct Vk {
    _lib: *mut c_void,
    instance: usize,
    pub phys: usize,
    pub device: usize,
    pub queue: usize,
    pub qfam: u32,
    /// valid bits of timestamp queries on the compute queue (0 = unsupported)
    pub ts_bits: u32,
    pub f: DevFns,
    pub info: DeviceInfo,
    gipa: unsafe extern "system" fn(usize, *const c_char) -> *const c_void,
}
unsafe impl Send for Vk {}
unsafe impl Sync for Vk {}

pub fn check(r: VkResult, what: &str) -> Result<(), String> {
    if r == SUCCESS { Ok(()) } else { Err(format!("{} failed: VkResult {}", what, r)) }
}
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

impl Vk {
    /// Open the Vulkan loader and create a compute device on physical device number `want` (0 = first).
    pub fn new(want: usize) -> Result<Vk, String> {
        unsafe {
            let (lib, p) = open_vulkan_loader()?;
            let gipa: unsafe extern "system" fn(usize, *const c_char) -> *const c_void = std::mem::transmute(p);
            macro_rules! g {
                ($inst:expr, $name:expr, $t:ty) => {{
                    let n = CString::new($name).unwrap();
                    let p = gipa($inst, n.as_ptr());
                    if p.is_null() { return Err(format!("missing {}", $name)); }
                    std::mem::transmute::<*const c_void, $t>(p)
                }};
            }
            let create_instance = g!(0usize, "vkCreateInstance", unsafe extern "system" fn(*const InstanceCreateInfo, *const c_void, *mut usize) -> i32);
            let app = ApplicationInfo {
                sType: ST_APPLICATION_INFO,
                pNext: null(),
                pApplicationName: c"hartii-kawpow".as_ptr(),
                applicationVersion: 1,
                pEngineName: c"hartii".as_ptr(),
                engineVersion: 1,
                apiVersion: (1 << 22) | (1 << 12), // 1.1
            };
            let ici = InstanceCreateInfo {
                sType: ST_INSTANCE_CREATE_INFO,
                pNext: null(),
                flags: 0,
                pApplicationInfo: &app,
                enabledLayerCount: 0,
                ppEnabledLayerNames: null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: null(),
            };
            let mut instance = 0usize;
            check(create_instance(&ici, null(), &mut instance), "vkCreateInstance")?;
            let enum_pd = g!(instance, "vkEnumeratePhysicalDevices", unsafe extern "system" fn(usize, *mut u32, *mut usize) -> i32);
            let get_props = g!(instance, "vkGetPhysicalDeviceProperties", unsafe extern "system" fn(usize, *mut u8));
            let get_props2 = g!(instance, "vkGetPhysicalDeviceProperties2", unsafe extern "system" fn(usize, *mut PhysProps2));
            let get_memprops = g!(instance, "vkGetPhysicalDeviceMemoryProperties", unsafe extern "system" fn(usize, *mut u8));
            let get_qfp = g!(instance, "vkGetPhysicalDeviceQueueFamilyProperties", unsafe extern "system" fn(usize, *mut u32, *mut QueueFamilyProperties));
            let create_device = g!(instance, "vkCreateDevice", unsafe extern "system" fn(usize, *const DeviceCreateInfo, *const c_void, *mut usize) -> i32);
            let gdpa = g!(instance, "vkGetDeviceProcAddr", unsafe extern "system" fn(usize, *const c_char) -> *const c_void);

            let mut n = 0u32;
            check(enum_pd(instance, &mut n, null_mut()), "vkEnumeratePhysicalDevices")?;
            if n == 0 {
                return Err("no Vulkan physical device".into());
            }
            let mut pds = vec![0usize; n as usize];
            check(enum_pd(instance, &mut n, pds.as_mut_ptr()), "vkEnumeratePhysicalDevices")?;
            let phys = *pds.get(want).ok_or_else(|| format!("GPU index {} out of range ({} devices)", want, n))?;

            let mut props = [0u8; 824];
            get_props(phys, props.as_mut_ptr());
            let name_bytes = &props[20..276];
            let name = CStr::from_bytes_until_nul(name_bytes).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            let lim = 296usize;
            let mut m3 = MaintenanceProps3 { sType: ST_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, pNext: null_mut(), maxPerSetDescriptors: 0, maxMemoryAllocationSize: 0 };
            let mut sg = SubgroupProps { sType: ST_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, pNext: &mut m3 as *mut _ as *mut c_void, subgroupSize: 0, supportedStages: 0, supportedOperations: 0, quadOperationsInAllStages: 0 };
            let mut p2 = PhysProps2 { sType: ST_PHYSICAL_DEVICE_PROPERTIES_2, pNext: &mut sg as *mut _ as *mut c_void, props: [0; 824] };
            get_props2(phys, &mut p2);
            let mut mp = [0u8; 520];
            get_memprops(phys, mp.as_mut_ptr());
            let ntypes = u32_at(&mp, 0) as usize;
            let nheaps = u32_at(&mp, 260) as usize;
            let mem_types = (0..ntypes).map(|i| MemType { flags: u32_at(&mp, 4 + i * 8), heap: u32_at(&mp, 8 + i * 8) }).collect();
            let heaps = (0..nheaps).map(|i| Heap { size: u64_at(&mp, 264 + i * 16), flags: u32_at(&mp, 272 + i * 16) }).collect();
            // VK_SHADER_STAGE_COMPUTE_BIT = 0x20, VK_SUBGROUP_FEATURE_SHUFFLE_BIT = 0x10, VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT = 0x20.
            // NVIDIA (0x10de, fixed warp=32) and AMD (0x1002, fixed wave=32/64) guarantee all 16 KawPoW lanes share one subgroup;
            // Intel (0x8086) can dynamically spill high-register shaders down to SIMD8, so keep shared-mem broadcast on Intel.
            let vendor_id = u32_at(&props, 8);
            let subgroup_shuffle = sg.subgroupSize >= 16 && (sg.supportedStages & 0x20) != 0 && (sg.supportedOperations & 0x30) == 0x30 && vendor_id != 0x8086;
            let info = DeviceInfo {
                name,
                vendor_id: u32_at(&props, 8),
                device_type: u32_at(&props, 16),
                api_version: u32_at(&props, 0),
                max_storage_buffer_range: u32_at(&props, lim + 28),
                max_compute_shared: u32_at(&props, lim + 216),
                max_wg_invocations: u32_at(&props, lim + 232),
                max_wg_size: [u32_at(&props, lim + 236), u32_at(&props, lim + 240), u32_at(&props, lim + 244)],
                max_push_constants: u32_at(&props, lim + 32),
                max_alloc_size: m3.maxMemoryAllocationSize,
                mem_types,
                heaps,
                timestamp_period: f32::from_bits(u32_at(&props, lim + 424)),
                subgroup_size: sg.subgroupSize,
                subgroup_shuffle,
            };

            let mut nq = 0u32;
            get_qfp(phys, &mut nq, null_mut());
            let mut qf: Vec<QueueFamilyProperties> = (0..nq).map(|_| QueueFamilyProperties { queueFlags: 0, queueCount: 0, timestampValidBits: 0, minImageTransferGranularity: [0; 3] }).collect();
            get_qfp(phys, &mut nq, qf.as_mut_ptr());
            // prefer a compute-only family (async compute) else any compute family
            let fam = qf.iter().position(|q| q.queueFlags & 2 != 0 && q.queueFlags & 1 == 0).or_else(|| qf.iter().position(|q| q.queueFlags & 2 != 0)).ok_or("no compute queue family")? as u32;
            let prio = 1.0f32;
            let qci = DeviceQueueCreateInfo { sType: ST_DEVICE_QUEUE_CREATE_INFO, pNext: null(), flags: 0, queueFamilyIndex: fam, queueCount: 1, pQueuePriorities: &prio };
            let dci = DeviceCreateInfo {
                sType: ST_DEVICE_CREATE_INFO,
                pNext: null(),
                flags: 0,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &qci,
                enabledLayerCount: 0,
                ppEnabledLayerNames: null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: null(),
                pEnabledFeatures: null(),
            };
            let mut device = 0usize;
            check(create_device(phys, &dci, null(), &mut device), "vkCreateDevice")?;
            let f = DevFns::load(gdpa, device)?;
            let mut queue = 0usize;
            (f.GetDeviceQueue)(device, fam, 0, &mut queue);
            let ts_bits = qf[fam as usize].timestampValidBits;
            Ok(Vk { _lib: lib, instance, phys, device, queue, qfam: fam, ts_bits, f, info, gipa })
        }
    }

    pub fn find_mem(&self, type_bits: u32, want: u32, avoid: u32) -> Option<u32> {
        let mut best: Option<u32> = None;
        for (i, t) in self.info.mem_types.iter().enumerate() {
            if type_bits & (1 << i) != 0 && t.flags & want == want {
                if t.flags & avoid == 0 {
                    return Some(i as u32);
                }
                best.get_or_insert(i as u32);
            }
        }
        best
    }

    /// Create a buffer with its own memory allocation. `want` are required memory property flags.
    pub fn buffer(&self, size: u64, usage: u32, want: u32, map: bool) -> Result<Buf, String> {
        self.buffer_ex(size, usage, want, 0, map)
    }
    /// `avoid`: memory property flags to avoid when another type satisfies `want` (e.g. host-visible for the DAG).
    pub fn buffer_ex(&self, size: u64, usage: u32, want: u32, avoid: u32, map: bool) -> Result<Buf, String> {
        unsafe {
            let bci = BufferCreateInfo { sType: ST_BUFFER_CREATE_INFO, pNext: null(), flags: 0, size, usage, sharingMode: 0, queueFamilyIndexCount: 0, pQueueFamilyIndices: null() };
            let mut b = 0;
            check((self.f.CreateBuffer)(self.device, &bci, null(), &mut b), "vkCreateBuffer")?;
            let mut req = MemoryRequirements::default();
            (self.f.GetBufferMemoryRequirements)(self.device, b, &mut req);
            let ti = self.find_mem(req.memoryTypeBits, want, avoid).ok_or("no suitable memory type")?;
            let ai = MemoryAllocateInfo { sType: ST_MEMORY_ALLOCATE_INFO, pNext: null(), allocationSize: req.size, memoryTypeIndex: ti };
            let mut m = 0;
            check((self.f.AllocateMemory)(self.device, &ai, null(), &mut m), &format!("vkAllocateMemory({} MiB)", req.size >> 20))?;
            check((self.f.BindBufferMemory)(self.device, b, m, 0), "vkBindBufferMemory")?;
            let mut ptr = null_mut();
            if map {
                check((self.f.MapMemory)(self.device, m, 0, size, 0, &mut ptr), "vkMapMemory")?;
            }
            Ok(Buf { buf: b, mem: m, size, ptr: ptr as *mut u8 })
        }
    }
    pub fn free_buffer(&self, b: &Buf) {
        unsafe {
            if !b.ptr.is_null() {
                (self.f.UnmapMemory)(self.device, b.mem);
            }
            (self.f.DestroyBuffer)(self.device, b.buf, null());
            (self.f.FreeMemory)(self.device, b.mem, null());
        }
    }

    pub fn shader_module(&self, spirv: &[u8]) -> Result<Handle, String> {
        if spirv.len() % 4 != 0 {
            return Err("SPIR-V size not a multiple of 4".into());
        }
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let ci = ShaderModuleCreateInfo { sType: ST_SHADER_MODULE_CREATE_INFO, pNext: null(), flags: 0, codeSize: spirv.len(), pCode: words.as_ptr() };
        let mut m = 0;
        unsafe { check((self.f.CreateShaderModule)(self.device, &ci, null(), &mut m), "vkCreateShaderModule")? };
        Ok(m)
    }

    pub fn wait_idle(&self) {
        unsafe { (self.f.DeviceWaitIdle)(self.device) };
    }
    pub fn gipa_ptr(&self) -> usize {
        self.gipa as usize
    }
    pub fn instance(&self) -> usize {
        self.instance
    }
}
