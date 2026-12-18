//! GPU engine: DAG generation, per-period search kernels, double-buffered dispatch.
use crate::compile;
use crate::glsl::{self, Layout, SearchParams, MAX_RESULTS, RESULT_WORDS};
use crate::kawpow::Program;
use crate::vk::*;
use std::path::PathBuf;
use std::ptr::null;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const PC_SIZE: u32 = 48;
const STORAGE: u32 = 7;
const COMPUTE: u32 = 0x20;
pub const DEFAULT_FENCE_TIMEOUT: Duration = Duration::from_secs(15);

pub const SUBGROUP_AUTO: u8 = 0;
pub const SUBGROUP_OFF: u8 = 1;
pub const SUBGROUP_ON: u8 = 2;

pub fn subgroup_mode_from_opt(ov: Option<bool>) -> u8 {
    match ov {
        None => SUBGROUP_AUTO,
        Some(false) => SUBGROUP_OFF,
        Some(true) => SUBGROUP_ON,
    }
}

pub fn shared_mem_needed(local: u32, subgroup_shuffle: bool) -> u32 {
    if subgroup_shuffle {
        16384
    } else {
        16384 + 8 * (local / 16) + 12 * local
    }
}

pub fn should_require_subgroup_size_16(subgroup_shuffle: bool, info: &DeviceInfo, local: u32) -> bool {
    subgroup_shuffle
        && (info.subgroup_size < 16 || info.vendor_id == 0x8086)
        && info.subgroup_size_control
        && info.min_subgroup_size <= 16
        && info.max_subgroup_size >= 16
        && local % 16 == 0
}

pub fn effective_subgroup_shuffle_for_device(mode: u8, info: &DeviceInfo, local: u32) -> bool {
    match mode {
        SUBGROUP_OFF => false,
        SUBGROUP_ON => true,
        _ => info.subgroup_shuffle && info.subgroup_size > 0 && local % info.subgroup_size == 0,
    }
}

fn is_gpu_hang_err(e: &str) -> bool {
    e.contains("timed out") || e.contains("device lost")
}

/// A compiled search pipeline for one period.
#[derive(Clone, Copy)]
pub struct Kernel {
    pub period: u64,
    pub pipeline: Handle,
    pub module: Handle,
    pub compile_ms: u128,
    pub cached_spv: bool,
    pub subgroup_shuffle: bool,
}

/// Everything needed to build period kernels. Cheap to clone; usable from a background thread
/// (vkCreateShaderModule / vkCreateComputePipelines are free-threaded on the device).
#[derive(Clone)]
pub struct KernelFactory {
    pub vk: Arc<Vk>,
    pub pipe_layout: Handle,
    pub glslc: PathBuf,
    pub cache_dir: PathBuf,
    pub local: u32,
    pub layout: Layout,
    pub opt: bool,
    pub subgroup_mode: Arc<AtomicU8>,
}
impl KernelFactory {
    pub fn effective_subgroup_shuffle(&self) -> bool {
        effective_subgroup_shuffle_for_device(self.subgroup_mode.load(Ordering::SeqCst), &self.vk.info, self.local)
    }
    pub fn build(&self, period: u64) -> Result<Kernel, String> {
        self.build_with_shuffle(period, self.effective_subgroup_shuffle())
    }
    pub fn build_with_shuffle(&self, period: u64, subgroup_shuffle: bool) -> Result<Kernel, String> {
        let t = Instant::now();
        let prog = Program::generate(period);
        let src = glsl::search_shader(&prog, &SearchParams { local_size: self.local, layout: self.layout, subgroup_shuffle });
        let key = format!(
            "search-p{}-l{}-d{}-c{}-sg{}",
            period,
            self.local,
            self.layout.dataset_bytes,
            self.layout.chunk_shift,
            u8::from(subgroup_shuffle)
        );
        let (spv, cached) = compile::compile(&self.glslc, &src, &key, &self.cache_dir, self.opt)?;
        match self.vk.shader_module(&spv).and_then(|m| match make_pipeline_search(&self.vk, m, self.pipe_layout, subgroup_shuffle, self.local) {
            Ok(p) => Ok((m, p)),
            Err(e) => {
                unsafe { (self.vk.f.DestroyShaderModule)(self.vk.device, m, null()) };
                Err(e)
            }
        }) {
            Ok((module, pipeline)) => Ok(Kernel {
                period,
                pipeline,
                module,
                compile_ms: t.elapsed().as_millis(),
                cached_spv: cached,
                subgroup_shuffle,
            }),
            Err(_) if cached => {
                // Corrupt cached SPIR-V payload: clear matching cache files and recompile once from GLSL.
                if let Ok(rd) = std::fs::read_dir(&self.cache_dir) {
                    for e in rd.flatten() {
                        if e.file_name().to_string_lossy().starts_with(&key) {
                            let _ = std::fs::remove_file(e.path());
                        }
                    }
                }
                let (spv2, _) = compile::compile(&self.glslc, &src, &key, &self.cache_dir, self.opt)?;
                let module = self.vk.shader_module(&spv2)?;
                let pipeline = match make_pipeline_search(&self.vk, module, self.pipe_layout, subgroup_shuffle, self.local) {
                    Ok(p) => p,
                    Err(e) => {
                        unsafe { (self.vk.f.DestroyShaderModule)(self.vk.device, module, null()) };
                        return Err(e);
                    }
                };
                Ok(Kernel {
                    period,
                    pipeline,
                    module,
                    compile_ms: t.elapsed().as_millis(),
                    cached_spv: false,
                    subgroup_shuffle,
                })
            }
            Err(e) => Err(e),
        }
    }
    pub fn destroy(&self, k: &Kernel) {
        unsafe {
            (self.vk.f.DestroyPipeline)(self.vk.device, k.pipeline, null());
            (self.vk.f.DestroyShaderModule)(self.vk.device, k.module, null());
        }
    }
}

fn make_pipeline(vk: &Vk, module: Handle, layout: Handle) -> Result<Handle, String> {
    make_pipeline_search(vk, module, layout, false, 64)
}

fn make_pipeline_search(vk: &Vk, module: Handle, layout: Handle, subgroup_shuffle: bool, local: u32) -> Result<Handle, String> {
    let req16 = should_require_subgroup_size_16(subgroup_shuffle, &vk.info, local);
    let req_sg = PipelineShaderStageRequiredSubgroupSizeCreateInfo {
        sType: ST_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        pNext: null(),
        requiredSubgroupSize: 16,
    };
    let full_sg = subgroup_shuffle
        && vk.info.subgroup_size_control
        && (req16 || (vk.info.subgroup_size >= 16 && local % vk.info.subgroup_size == 0));
    let stage_flags = if full_sg { PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT } else { 0 };
    let stage_pnext = if req16 { &req_sg as *const _ as *const std::ffi::c_void } else { null() };
    let ci = ComputePipelineCreateInfo {
        sType: ST_COMPUTE_PIPELINE_CREATE_INFO,
        pNext: null(),
        flags: 0,
        stage: PipelineShaderStageCreateInfo {
            sType: ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: stage_pnext,
            flags: stage_flags,
            stage: COMPUTE,
            module,
            pName: c"main".as_ptr(),
            pSpecializationInfo: null(),
        },
        layout,
        basePipelineHandle: 0,
        basePipelineIndex: -1,
    };
    let mut p = 0;
    unsafe { check((vk.f.CreateComputePipelines)(vk.device, 0, 1, &ci, null(), &mut p), "vkCreateComputePipelines")? };
    Ok(p)
}

pub struct SearchJob {
    pub header_words: [u32; 8],
    /// top 64 bits of the target, big-endian words
    pub t0: u32,
    pub t1: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub nonce: u64,
    pub mix: [u8; 32],
}

struct Slot {
    out: Buf,
    cb: usize,
    fence: Handle,
    set: Handle,
    in_flight: bool,
    pub tag: u64,
    pub period: u64,
    pub nonce_start: u64,
    pub hashes: u32,
    pub submitted: Instant,
}

#[allow(dead_code)]
pub struct Engine {
    pub vk: Arc<Vk>,
    pub layout: Layout,
    pub local: u32,
    pub glslc: PathBuf,
    pub cache_dir: PathBuf,
    pub opt: bool,
    pub subgroup_mode: Arc<AtomicU8>,
    pub fence_timeout: Duration,
    pub gpu_hung: bool,
    set_layout: Handle,
    pub pipe_layout: Handle,
    pool: Handle,
    gen_set: Handle,
    pub chunks: Vec<Buf>,
    cache_buf: Option<Buf>,
    cmd_pool: Handle,
    cb_one: usize,
    fence_one: Handle,
    slots: [Slot; 2],
    dag_job: Option<DagJob>,
    qpool: Handle,
}

struct DagJob {
    pipe: Handle,
    module: Handle,
    first: u64,
    total: u64,
    count: u64,
    lo_ms: u64,
    hi_ms: u64,
}

impl Engine {
    pub fn new(vk: Arc<Vk>, layout: Layout, local: u32, glslc: PathBuf, cache_dir: PathBuf, opt: bool) -> Result<Engine, String> {
        Self::new_with_subgroup(vk, layout, local, glslc, cache_dir, opt, Arc::new(AtomicU8::new(SUBGROUP_AUTO)))
    }

    pub fn new_with_subgroup(
        vk: Arc<Vk>,
        layout: Layout,
        local: u32,
        glslc: PathBuf,
        cache_dir: PathBuf,
        opt: bool,
        subgroup_mode: Arc<AtomicU8>,
    ) -> Result<Engine, String> {
        if local == 0 || local % 16 != 0 || local > vk.info.max_wg_invocations {
            return Err(format!("local size {} must be a positive multiple of 16 and <= {}", local, vk.info.max_wg_invocations));
        }
        if layout.chunk_bytes() > vk.info.max_storage_buffer_range as u64 {
            return Err(format!("chunk {} B exceeds maxStorageBufferRange {}", layout.chunk_bytes(), vk.info.max_storage_buffer_range));
        }
        let use_shuffle = effective_subgroup_shuffle_for_device(subgroup_mode.load(Ordering::SeqCst), &vk.info, local);
        let need_shared = shared_mem_needed(local, use_shuffle);
        if vk.info.max_compute_shared < need_shared {
            return Err(format!(
                "not enough compute shared memory ({} B needed, device limit {} B)",
                need_shared, vk.info.max_compute_shared
            ));
        }
        let nch = layout.chunks();
        unsafe {
            let binds: Vec<DescriptorSetLayoutBinding> = (0..=nch)
                .map(|b| DescriptorSetLayoutBinding { binding: b, descriptorType: STORAGE, descriptorCount: 1, stageFlags: COMPUTE, pImmutableSamplers: null() })
                .collect();
            let dsl = DescriptorSetLayoutCreateInfo { sType: ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, pNext: null(), flags: 0, bindingCount: binds.len() as u32, pBindings: binds.as_ptr() };
            let mut set_layout = 0;
            check((vk.f.CreateDescriptorSetLayout)(vk.device, &dsl, null(), &mut set_layout), "vkCreateDescriptorSetLayout")?;
            let pcr = PushConstantRange { stageFlags: COMPUTE, offset: 0, size: PC_SIZE };
            let plci = PipelineLayoutCreateInfo { sType: ST_PIPELINE_LAYOUT_CREATE_INFO, pNext: null(), flags: 0, setLayoutCount: 1, pSetLayouts: &set_layout, pushConstantRangeCount: 1, pPushConstantRanges: &pcr };
            let mut pipe_layout = 0;
            check((vk.f.CreatePipelineLayout)(vk.device, &plci, null(), &mut pipe_layout), "vkCreatePipelineLayout")?;
            let ps = DescriptorPoolSize { ty: STORAGE, descriptorCount: 3 * (nch + 1) };
            let dpci = DescriptorPoolCreateInfo { sType: ST_DESCRIPTOR_POOL_CREATE_INFO, pNext: null(), flags: 0, maxSets: 3, poolSizeCount: 1, pPoolSizes: &ps };
            let mut pool = 0;
            check((vk.f.CreateDescriptorPool)(vk.device, &dpci, null(), &mut pool), "vkCreateDescriptorPool")?;
            let layouts = [set_layout; 3];
            let dsai = DescriptorSetAllocateInfo { sType: ST_DESCRIPTOR_SET_ALLOCATE_INFO, pNext: null(), descriptorPool: pool, descriptorSetCount: 3, pSetLayouts: layouts.as_ptr() };
            let mut sets = [0u64; 3];
            check((vk.f.AllocateDescriptorSets)(vk.device, &dsai, sets.as_mut_ptr()), "vkAllocateDescriptorSets")?;
            let cpci = CommandPoolCreateInfo { sType: ST_COMMAND_POOL_CREATE_INFO, pNext: null(), flags: 2, queueFamilyIndex: vk.qfam };
            let mut cmd_pool = 0;
            check((vk.f.CreateCommandPool)(vk.device, &cpci, null(), &mut cmd_pool), "vkCreateCommandPool")?;
            let cbai = CommandBufferAllocateInfo { sType: ST_COMMAND_BUFFER_ALLOCATE_INFO, pNext: null(), commandPool: cmd_pool, level: 0, commandBufferCount: 1 };
            let mut cbs = [0usize; 3];
            for c in cbs.iter_mut() {
                check((vk.f.AllocateCommandBuffers)(vk.device, &cbai, c), "vkAllocateCommandBuffers")?;
            }
            let fci = FenceCreateInfo { sType: ST_FENCE_CREATE_INFO, pNext: null(), flags: 0 };
            let mut fences = [0u64; 3];
            for f in fences.iter_mut() {
                check((vk.f.CreateFence)(vk.device, &fci, null(), f), "vkCreateFence")?;
            }
            let out_size = (4 + MAX_RESULTS * RESULT_WORDS * 4) as u64 + 64;
            let mk_slot = |i: usize| -> Result<Slot, String> {
                let out = vk.buffer(out_size, BUF_STORAGE, MEM_HOST_VISIBLE | MEM_HOST_COHERENT, true)?;
                std::ptr::write_bytes(out.ptr, 0, out_size as usize);
                let bi = DescriptorBufferInfo { buffer: out.buf, offset: 0, range: out_size };
                let w = WriteDescriptorSet { sType: ST_WRITE_DESCRIPTOR_SET, pNext: null(), dstSet: sets[i + 1], dstBinding: 0, dstArrayElement: 0, descriptorCount: 1, descriptorType: STORAGE, pImageInfo: null(), pBufferInfo: &bi, pTexelBufferView: null() };
                (vk.f.UpdateDescriptorSets)(vk.device, 1, &w, 0, null());
                Ok(Slot { out, cb: cbs[i + 1], fence: fences[i + 1], set: sets[i + 1], in_flight: false, tag: 0, period: 0, nonce_start: 0, hashes: 0, submitted: Instant::now() })
            };
            let mut qpool = 0;
            if vk.ts_bits > 0 {
                let qci = QueryPoolCreateInfo { sType: 11, pNext: null(), flags: 0, queryType: 2, queryCount: 2, pipelineStatistics: 0 };
                check((vk.f.CreateQueryPool)(vk.device, &qci, null(), &mut qpool), "vkCreateQueryPool")?;
            }
            let s0 = mk_slot(0)?;
            let s1 = mk_slot(1)?;
            Ok(Engine {
                vk,
                layout,
                local,
                glslc,
                cache_dir,
                opt,
                subgroup_mode,
                fence_timeout: DEFAULT_FENCE_TIMEOUT,
                gpu_hung: false,
                set_layout,
                pipe_layout,
                pool,
                gen_set: sets[0],
                chunks: vec![],
                cache_buf: None,
                cmd_pool,
                cb_one: cbs[0],
                fence_one: fences[0],
                slots: [s0, s1],
                dag_job: None,
                qpool,
            })
        }
    }

    pub fn hashes_per_group(&self) -> u32 {
        self.local
    }

    pub fn factory(&self) -> KernelFactory {
        KernelFactory {
            vk: self.vk.clone(),
            pipe_layout: self.pipe_layout,
            glslc: self.glslc.clone(),
            cache_dir: self.cache_dir.clone(),
            local: self.local,
            layout: self.layout,
            opt: self.opt,
            subgroup_mode: self.subgroup_mode.clone(),
        }
    }

    fn write_bindings(&self, set: Handle, first: u32, bufs: &[&Buf]) {
        let infos: Vec<DescriptorBufferInfo> = bufs.iter().map(|b| DescriptorBufferInfo { buffer: b.buf, offset: 0, range: b.size }).collect();
        let ws: Vec<WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, bi)| WriteDescriptorSet { sType: ST_WRITE_DESCRIPTOR_SET, pNext: null(), dstSet: set, dstBinding: first + i as u32, dstArrayElement: 0, descriptorCount: 1, descriptorType: STORAGE, pImageInfo: null(), pBufferInfo: bi, pTexelBufferView: null() })
            .collect();
        unsafe { (self.vk.f.UpdateDescriptorSets)(self.vk.device, ws.len() as u32, ws.as_ptr(), 0, null()) };
    }

    fn one_shot<F: FnOnce(usize)>(&self, f: F) -> Result<(), String> {
        unsafe {
            let vk = &self.vk;
            check((vk.f.ResetCommandBuffer)(self.cb_one, 0), "vkResetCommandBuffer")?;
            let bi = CommandBufferBeginInfo { sType: ST_COMMAND_BUFFER_BEGIN_INFO, pNext: null(), flags: 1, pInheritanceInfo: null() };
            check((vk.f.BeginCommandBuffer)(self.cb_one, &bi), "vkBeginCommandBuffer")?;
            f(self.cb_one);
            check((vk.f.EndCommandBuffer)(self.cb_one), "vkEndCommandBuffer")?;
            let si = SubmitInfo { sType: ST_SUBMIT_INFO, pNext: null(), waitSemaphoreCount: 0, pWaitSemaphores: null(), pWaitDstStageMask: null(), commandBufferCount: 1, pCommandBuffers: &self.cb_one, signalSemaphoreCount: 0, pSignalSemaphores: null() };
            check((vk.f.ResetFences)(vk.device, 1, &self.fence_one), "vkResetFences")?;
            check((vk.f.QueueSubmit)(vk.queue, 1, &si, self.fence_one), "vkQueueSubmit")?;
            vk.wait_fence(self.fence_one, self.fence_timeout)
        }
    }

    /// Upload bytes into a device buffer through a host-visible staging buffer (works for discrete and integrated GPUs).
    pub fn upload(&self, dst: &Buf, data: &[u8]) -> Result<(), String> {
        let stage_sz = (32u64 << 20).min(data.len() as u64).max(256);
        let stage = self.vk.buffer(stage_sz, BUF_TRANSFER_SRC, MEM_HOST_VISIBLE | MEM_HOST_COHERENT, true)?;
        let mut off = 0usize;
        while off < data.len() {
            let n = (data.len() - off).min(stage_sz as usize);
            unsafe { std::ptr::copy_nonoverlapping(data[off..].as_ptr(), stage.ptr, n) };
            let copy = BufferCopy { srcOffset: 0, dstOffset: off as u64, size: n as u64 };
            self.one_shot(|cb| unsafe { (self.vk.f.CmdCopyBuffer)(cb, stage.buf, dst.buf, 1, &copy) })?;
            off += n;
        }
        self.vk.free_buffer(&stage);
        Ok(())
    }

    pub fn download(&self, src: &Buf, offset: u64, len: u64) -> Result<Vec<u8>, String> {
        let stage = self.vk.buffer(len.max(256), BUF_TRANSFER_DST, MEM_HOST_VISIBLE | MEM_HOST_COHERENT, true)?;
        let copy = BufferCopy { srcOffset: offset, dstOffset: 0, size: len };
        let res = self.one_shot(|cb| unsafe {
            let mb = MemoryBarrier { sType: ST_MEMORY_BARRIER, pNext: null(), srcAccessMask: ACCESS_SHADER_WRITE, dstAccessMask: ACCESS_TRANSFER_READ };
            (self.vk.f.CmdPipelineBarrier)(cb, STAGE_COMPUTE, STAGE_TRANSFER, 0, 1, &mb, 0, null(), 0, null());
            (self.vk.f.CmdCopyBuffer)(cb, src.buf, stage.buf, 1, &copy);
            let mb_host = MemoryBarrier { sType: ST_MEMORY_BARRIER, pNext: null(), srcAccessMask: ACCESS_TRANSFER_WRITE, dstAccessMask: ACCESS_HOST_READ };
            (self.vk.f.CmdPipelineBarrier)(cb, STAGE_TRANSFER, STAGE_HOST, 0, 1, &mb_host, 0, null(), 0, null());
        });
        if let Err(e) = res {
            self.vk.free_buffer(&stage);
            return Err(e);
        }
        let mut v = vec![0u8; len as usize];
        unsafe { std::ptr::copy_nonoverlapping(stage.ptr, v.as_mut_ptr(), len as usize) };
        self.vk.free_buffer(&stage);
        Ok(v)
    }

    pub fn free_dag(&mut self) {
        if !self.gpu_hung && (self.slots[0].in_flight || self.slots[1].in_flight) {
            self.vk.wait_idle();
        }
        if let Some(j) = self.dag_job.take() {
            unsafe {
                (self.vk.f.DestroyPipeline)(self.vk.device, j.pipe, null());
                (self.vk.f.DestroyShaderModule)(self.vk.device, j.module, null());
            }
        }
        for c in self.chunks.drain(..) {
            self.vk.free_buffer(&c);
        }
        if let Some(c) = self.cache_buf.take() {
            self.vk.free_buffer(&c);
        }
    }

    /// Allocate the DAG chunks and prepare incremental generation of `limit_items` (or all) 64-byte items.
    /// `lo_ms`/`hi_ms`: each dispatch is sized to take between these (blocking build: 60/250, background pre-build: 10/40).
    pub fn begin_dag(&mut self, cache: &[u32], limit_items: Option<u64>, lo_ms: u64, hi_ms: u64) -> Result<(), String> {
        self.free_dag();
        let nch = self.layout.chunks();
        let cache_bytes: &[u8] = unsafe { std::slice::from_raw_parts(cache.as_ptr() as *const u8, cache.len() * 4) };
        let cb = self.vk.buffer(cache_bytes.len() as u64, BUF_STORAGE | BUF_TRANSFER_DST, MEM_DEVICE_LOCAL, false)?;
        if let Err(e) = self.upload(&cb, cache_bytes) {
            if is_gpu_hang_err(&e) {
                self.gpu_hung = true;
            }
            self.vk.free_buffer(&cb);
            return Err(e);
        }
        self.cache_buf = Some(cb);
        for i in 0..nch {
            let sz = self.layout.chunk_size(i);
            match self.vk.buffer_ex(sz, BUF_STORAGE | BUF_TRANSFER_SRC, MEM_DEVICE_LOCAL, MEM_HOST_VISIBLE, false) {
                Ok(b) => self.chunks.push(b),
                Err(e) => {
                    self.free_dag();
                    return Err(format!("DAG chunk {}/{} ({} MiB): {}", i + 1, nch, sz >> 20, e));
                }
            }
        }
        let cbuf = self.cache_buf.as_ref().unwrap();
        self.write_bindings(self.gen_set, 0, &[cbuf]);
        let refs: Vec<&Buf> = self.chunks.iter().collect();
        self.write_bindings(self.gen_set, 1, &refs);
        for s in &self.slots {
            self.write_bindings(s.set, 1, &refs);
        }
        let rows = (cache.len() / 16) as u32;
        let src = glsl::dag_shader(rows, &self.layout, 64);
        let key = format!("dag-r{}-d{}-c{}", rows, self.layout.dataset_bytes, self.layout.chunk_shift);
        let (spv, _) = compile::compile(&self.glslc, &src, &key, &self.cache_dir, self.opt)?;
        let module = self.vk.shader_module(&spv)?;
        let pipe = make_pipeline(&self.vk, module, self.pipe_layout)?;
        let total = limit_items.unwrap_or(self.layout.dataset_bytes / 64).min(self.layout.dataset_bytes / 64);
        self.dag_job = Some(DagJob { pipe, module, first: 0, total, count: 1 << 12, lo_ms, hi_ms });
        Ok(())
    }

    /// Run ONE dispatch of the incremental DAG build. Returns (time it took, finished).
    /// `overhead`: expected time the dispatch spends queued behind in-flight mining work; it is subtracted to estimate the real GPU time.
    pub fn dag_step(&mut self, overhead: Duration) -> Result<(Duration, bool), String> {
        let mut j = self.dag_job.take().ok_or("no DAG build in progress")?;
        let max_wg_x = self.vk.info.max_wg_count[0].max(65535) as u64;
        let max_step_items = (max_wg_x * 64).min(1 << 22).max(1 << 9);
        let n = j.count.min(max_step_items).min(j.total - j.first);
        let groups = ((n + 63) / 64) as u32;
        let pc = [j.first as u32, n as u32];
        let t = Instant::now();
        let timed = self.qpool != 0;
        let r = self.one_shot(|cb| unsafe {
            if timed {
                (self.vk.f.CmdResetQueryPool)(cb, self.qpool, 0, 2);
                // execution barrier: the start timestamp is taken only after earlier compute work (mining) has finished
                let mb = MemoryBarrier { sType: ST_MEMORY_BARRIER, pNext: null(), srcAccessMask: ACCESS_SHADER_WRITE, dstAccessMask: ACCESS_SHADER_READ | ACCESS_SHADER_WRITE };
                (self.vk.f.CmdPipelineBarrier)(cb, STAGE_COMPUTE, STAGE_COMPUTE, 0, 1, &mb, 0, null(), 0, null());
                (self.vk.f.CmdWriteTimestamp)(cb, STAGE_COMPUTE, self.qpool, 0);
            }
            (self.vk.f.CmdBindPipeline)(cb, 1, j.pipe);
            (self.vk.f.CmdBindDescriptorSets)(cb, 1, self.pipe_layout, 0, 1, &self.gen_set, 0, null());
            (self.vk.f.CmdPushConstants)(cb, self.pipe_layout, COMPUTE, 0, 8, pc.as_ptr() as *const _);
            (self.vk.f.CmdDispatch)(cb, groups, 1, 1);
            if timed {
                (self.vk.f.CmdWriteTimestamp)(cb, 0x2000, self.qpool, 1);
            }
        });
        let raw = t.elapsed();
        let mut dt = raw.saturating_sub(overhead).max(raw / 5);
        if timed && r.is_ok() {
            let mut ts = [0u64; 2];
            let ok = unsafe { (self.vk.f.GetQueryPoolResults)(self.vk.device, self.qpool, 0, 2, 16, ts.as_mut_ptr() as *mut _, 8, 3) };
            if ok == 0 {
                let mask = if self.vk.ts_bits >= 64 { u64::MAX } else { (1u64 << self.vk.ts_bits) - 1 };
                let ticks = ts[1].wrapping_sub(ts[0]) & mask;
                dt = Duration::from_nanos((ticks as f64 * self.vk.info.timestamp_period as f64) as u64);
            }
        }
        if let Err(e) = r {
            if is_gpu_hang_err(&e) {
                self.gpu_hung = true;
            }
            self.dag_job = Some(j);
            return Err(e);
        }
        j.first += n;
        if dt < Duration::from_millis(j.lo_ms) {
            j.count = (j.count * 2).min(max_step_items);
        } else if dt > Duration::from_millis(j.hi_ms) {
            j.count = (j.count / 2).max(1 << 9);
        }
        if j.first >= j.total {
            unsafe {
                (self.vk.f.DestroyPipeline)(self.vk.device, j.pipe, null());
                (self.vk.f.DestroyShaderModule)(self.vk.device, j.module, null());
            }
            return Ok((dt, true));
        }
        self.dag_job = Some(j);
        Ok((dt, false))
    }
    pub fn dag_progress(&self) -> Option<f64> {
        self.dag_job.as_ref().map(|j| j.first as f64 / j.total.max(1) as f64)
    }

    /// Blocking build (slices kept well under the Windows 2 s GPU watchdog).
    pub fn build_dag(&mut self, cache: &[u32], limit_items: Option<u64>, log: &mut dyn FnMut(String)) -> Result<Duration, String> {
        let t0 = Instant::now();
        self.begin_dag(cache, limit_items, 60, 250)?;
        let mut last_log = Instant::now();
        loop {
            let (_, done) = self.dag_step(Duration::ZERO)?;
            if done {
                break;
            }
            if last_log.elapsed() > Duration::from_secs(10) {
                let p = self.dag_progress().unwrap_or(0.0).max(1e-9);
                let el = t0.elapsed().as_secs_f64();
                log(format!("DAG {:.1}% ({:.0} s elapsed, eta {:.0} s)", p * 100.0, el, el / p - el));
                last_log = Instant::now();
            }
        }
        Ok(t0.elapsed())
    }

    /// Read items [first, first+n) back from the GPU DAG.
    pub fn read_items(&self, first: u64, n: u64) -> Result<Vec<u32>, String> {
        let mut out = Vec::with_capacity(n as usize * 16);
        let per_chunk = self.layout.chunk_bytes() / 64;
        let mut i = first;
        while i < first + n {
            let ch = (i / per_chunk) as usize;
            let local = i % per_chunk;
            let take = (first + n - i).min(per_chunk - local);
            let bytes = self.download(&self.chunks[ch], local * 64, take * 64)?;
            out.extend(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
            i += take;
        }
        Ok(out)
    }

    // ---------------- search ----------------

    pub fn slot_in_flight(&self, s: usize) -> bool {
        self.slots[s].in_flight
    }
    pub fn slot_period(&self, s: usize) -> u64 {
        self.slots[s].period
    }
    pub fn slot_tag(&self, s: usize) -> u64 {
        self.slots[s].tag
    }
    pub fn slot_meta(&self, s: usize) -> (u64, u32, Instant) {
        (self.slots[s].nonce_start, self.slots[s].hashes, self.slots[s].submitted)
    }

    pub fn submit(&mut self, s: usize, k: &Kernel, job: &SearchJob, nonce_start: u64, hashes: u32, tag: u64) -> Result<(), String> {
        let hpg = self.hashes_per_group();
        if hashes % hpg != 0 || hashes == 0 {
            return Err("hashes must be a positive multiple of hashes-per-group".into());
        }
        let groups = hashes / hpg;
        let max_wg_x = self.vk.info.max_wg_count[0].max(65535);
        if groups > max_wg_x {
            return Err(format!(
                "dispatch groupCountX {} exceeds device maxComputeWorkGroupCount[0] {}",
                groups, max_wg_x
            ));
        }
        let vk = self.vk.clone();
        let layout = self.pipe_layout;
        let slot = &mut self.slots[s];
        if slot.in_flight {
            return Err("slot busy".into());
        }
        unsafe {
            std::ptr::write_volatile(slot.out.ptr as *mut u32, 0);
            let mut pc = [0u32; 12];
            pc[..8].copy_from_slice(&job.header_words);
            pc[8] = nonce_start as u32;
            pc[9] = (nonce_start >> 32) as u32;
            pc[10] = job.t0;
            pc[11] = job.t1;
            check((vk.f.ResetCommandBuffer)(slot.cb, 0), "vkResetCommandBuffer")?;
            let bi = CommandBufferBeginInfo { sType: ST_COMMAND_BUFFER_BEGIN_INFO, pNext: null(), flags: 1, pInheritanceInfo: null() };
            check((vk.f.BeginCommandBuffer)(slot.cb, &bi), "vkBeginCommandBuffer")?;
            (vk.f.CmdBindPipeline)(slot.cb, 1, k.pipeline);
            (vk.f.CmdBindDescriptorSets)(slot.cb, 1, layout, 0, 1, &slot.set, 0, null());
            (vk.f.CmdPushConstants)(slot.cb, layout, COMPUTE, 0, PC_SIZE, pc.as_ptr() as *const _);
            (vk.f.CmdDispatch)(slot.cb, groups, 1, 1);
            let mb = MemoryBarrier { sType: ST_MEMORY_BARRIER, pNext: null(), srcAccessMask: ACCESS_SHADER_WRITE, dstAccessMask: ACCESS_HOST_READ };
            (vk.f.CmdPipelineBarrier)(slot.cb, STAGE_COMPUTE, STAGE_HOST, 0, 1, &mb, 0, null(), 0, null());
            check((vk.f.EndCommandBuffer)(slot.cb), "vkEndCommandBuffer")?;
            let si = SubmitInfo { sType: ST_SUBMIT_INFO, pNext: null(), waitSemaphoreCount: 0, pWaitSemaphores: null(), pWaitDstStageMask: null(), commandBufferCount: 1, pCommandBuffers: &slot.cb, signalSemaphoreCount: 0, pSignalSemaphores: null() };
            check((vk.f.ResetFences)(vk.device, 1, &slot.fence), "vkResetFences")?;
            check((vk.f.QueueSubmit)(vk.queue, 1, &si, slot.fence), "vkQueueSubmit")?;
        }
        slot.in_flight = true;
        slot.tag = tag;
        slot.period = k.period;
        slot.nonce_start = nonce_start;
        slot.hashes = hashes;
        slot.submitted = Instant::now();
        Ok(())
    }

    /// Block (with bounded fence timeout) until slot `s` finishes; returns raw candidates and the number dropped by the result cap.
    pub fn collect(&mut self, s: usize) -> Result<(Vec<Candidate>, u32), String> {
        let vk = self.vk.clone();
        let timeout = self.fence_timeout;
        let slot = &mut self.slots[s];
        if !slot.in_flight {
            return Ok((vec![], 0));
        }
        if let Err(e) = vk.wait_fence(slot.fence, timeout) {
            if is_gpu_hang_err(&e) {
                self.gpu_hung = true;
            }
            return Err(e);
        }
        slot.in_flight = false;
        let mut v = vec![];
        let count = unsafe { std::ptr::read_volatile(slot.out.ptr as *const u32) };
        let n = count.min(MAX_RESULTS);
        for i in 0..n as usize {
            let w: Vec<u32> = (0..RESULT_WORDS as usize).map(|j| unsafe { std::ptr::read_volatile((slot.out.ptr as *const u32).add(1 + i * RESULT_WORDS as usize + j)) }).collect();
            let nonce = w[0] as u64 | ((w[1] as u64) << 32);
            let mut mix = [0u8; 32];
            for j in 0..8 {
                mix[j * 4..j * 4 + 4].copy_from_slice(&w[2 + j].to_le_bytes());
            }
            v.push(Candidate { nonce, mix });
        }
        Ok((v, count.saturating_sub(MAX_RESULTS)))
    }

    /// Fast 1-nonce GPU-vs-CPU known-answer self-check on a compiled period kernel.
    /// Dispatches 1 workgroup across the 32-bit nonce carry boundary with an open 64-bit target and verifies
    /// a returned candidate's mix hash against `kawpow::hash_program` on the CPU light DAG (~27 ms at epoch 622).
    pub fn verify_kernel_kat(
        &mut self,
        slot: usize,
        k: &Kernel,
        prog: &Program,
        ctx: &crate::ethash::EpochCtx,
    ) -> Result<u64, String> {
        if self.slots[slot].in_flight {
            return Err("verify_kernel_kat requires an idle slot".into());
        }
        let mut hh = [0u8; 32];
        for (i, b) in hh.iter_mut().enumerate() {
            *b = (i as u8)
                .wrapping_mul(37)
                .wrapping_add((k.period as u8).wrapping_mul(13))
                .wrapping_add(7);
        }
        let hpg = self.hashes_per_group();
        let nonce_start: u64 = 0x0000_0001_FFFF_FFFF; // lane 0 = 0x1_FFFFFFFF, lanes 1.. cross 32-bit carry to 0x2_00000000+
        let sj = SearchJob {
            header_words: header_words(&hh),
            t0: u32::MAX,
            t1: u32::MAX,
        };
        self.submit(slot, k, &sj, nonce_start, hpg, u64::MAX)?;
        let (got, _) = self.collect(slot)?;
        let cand = got
            .iter()
            .max_by_key(|c| c.nonce)
            .ok_or_else(|| format!("period {} KAT failed: GPU returned 0 candidates on open target", k.period))?;
        if cand.nonce < nonce_start || cand.nonce >= nonce_start + hpg as u64 {
            return Err(format!(
                "period {} KAT failed: GPU returned out-of-range nonce {:#x} (expected [{:#x}..{:#x}))",
                k.period,
                cand.nonce,
                nonce_start,
                nonce_start + hpg as u64
            ));
        }
        let cpu = crate::kawpow::hash_program(
            prog,
            &crate::kawpow::LightDag { cache: &ctx.cache },
            &ctx.cdag,
            ctx.dataset_bytes,
            &hh,
            cand.nonce,
        );
        if cand.mix != cpu.mix {
            return Err(format!(
                "period {} GPU-vs-CPU KAT mismatch at nonce {:#x} (shuffle={}): GPU mix {} != CPU mix {}",
                k.period,
                cand.nonce,
                k.subgroup_shuffle,
                crate::kawpow::to_hex(&cand.mix),
                crate::kawpow::to_hex(&cpu.mix)
            ));
        }
        Ok(cand.nonce)
    }

    pub fn destroy_kernel(&self, k: &Kernel) {
        self.factory().destroy(k)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.gpu_hung && (self.slots[0].in_flight || self.slots[1].in_flight) {
            self.vk.wait_idle();
        }
        self.free_dag();
        unsafe {
            for s in &self.slots {
                self.vk.free_buffer(&s.out);
                (self.vk.f.DestroyFence)(self.vk.device, s.fence, null());
            }
            (self.vk.f.DestroyFence)(self.vk.device, self.fence_one, null());
            if self.qpool != 0 {
                (self.vk.f.DestroyQueryPool)(self.vk.device, self.qpool, null());
            }
            (self.vk.f.DestroyCommandPool)(self.vk.device, self.cmd_pool, null());
            (self.vk.f.DestroyDescriptorPool)(self.vk.device, self.pool, null());
            (self.vk.f.DestroyPipelineLayout)(self.vk.device, self.pipe_layout, null());
            (self.vk.f.DestroyDescriptorSetLayout)(self.vk.device, self.set_layout, null());
        }
    }
}

/// Header hash bytes (display order, as the stratum notify carries them) -> the 8 little-endian words the kernel takes.
pub fn header_words(h: &[u8; 32]) -> [u32; 8] {
    core::array::from_fn(|i| u32::from_le_bytes(h[i * 4..i * 4 + 4].try_into().unwrap()))
}
/// Top 64 bits of a big-endian 256-bit target as two words.
pub fn target_words(t: &[u8; 32]) -> (u32, u32) {
    (u32::from_be_bytes(t[0..4].try_into().unwrap()), u32::from_be_bytes(t[4..8].try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_info(vendor_id: u32, subgroup_size: u32, size_ctrl: bool, min_sg: u32, max_sg: u32, shuffle: bool) -> DeviceInfo {
        DeviceInfo {
            name: "test-gpu".into(),
            vendor_id,
            device_type: 2,
            api_version: (1 << 22) | (3 << 12),
            max_storage_buffer_range: u32::MAX,
            max_compute_shared: 49152,
            max_wg_count: [65535, 65535, 65535],
            max_wg_invocations: 1024,
            max_wg_size: [1024, 1024, 64],
            max_push_constants: 128,
            max_alloc_size: 4u64 << 30,
            mem_types: vec![],
            heaps: vec![],
            timestamp_period: 1.0,
            subgroup_size,
            subgroup_shuffle: shuffle,
            subgroup_shuffle_capable: shuffle,
            subgroup_size_control: size_ctrl,
            min_subgroup_size: min_sg,
            max_subgroup_size: max_sg,
        }
    }

    #[test]
    fn subgroup_req16_and_auto_alignment_gating() {
        let non_intel_sg8 = fake_info(0x1002, 8, true, 8, 32, true);
        assert!(should_require_subgroup_size_16(true, &non_intel_sg8, 128));
        assert!(!should_require_subgroup_size_16(false, &non_intel_sg8, 128));
        assert!(!should_require_subgroup_size_16(true, &fake_info(0x1002, 8, false, 8, 32, true), 128));
        assert!(!should_require_subgroup_size_16(true, &fake_info(0x1002, 8, true, 8, 8, true), 128));
        assert!(!should_require_subgroup_size_16(true, &fake_info(0x1002, 32, true, 16, 32, true), 128));
        let intel_sg32 = fake_info(0x8086, 32, true, 8, 32, true);
        assert!(should_require_subgroup_size_16(true, &intel_sg32, 128));

        let amd_sg64 = fake_info(0x1002, 64, true, 32, 64, true);
        assert!(!effective_subgroup_shuffle_for_device(SUBGROUP_AUTO, &amd_sg64, 32));
        assert!(effective_subgroup_shuffle_for_device(SUBGROUP_AUTO, &amd_sg64, 64));
        assert!(effective_subgroup_shuffle_for_device(SUBGROUP_AUTO, &amd_sg64, 128));
        assert!(effective_subgroup_shuffle_for_device(SUBGROUP_ON, &amd_sg64, 32));
        assert!(!effective_subgroup_shuffle_for_device(SUBGROUP_OFF, &amd_sg64, 128));
        assert!(!effective_subgroup_shuffle_for_device(SUBGROUP_AUTO, &fake_info(0x10de, 32, false, 0, 0, true), 16));
        assert!(effective_subgroup_shuffle_for_device(SUBGROUP_AUTO, &fake_info(0x10de, 32, false, 0, 0, true), 128));
    }

    #[test]
    fn shared_mem_needed_matches_layout() {
        assert_eq!(shared_mem_needed(128, true), 16384);
        assert_eq!(shared_mem_needed(128, false), 16384 + 8 * 8 + 12 * 128);
        assert!(is_gpu_hang_err("vkWaitForFences timed out after 15.0 s (possible GPU hang)"));
        assert!(is_gpu_hang_err("GPU device lost (VkResult -4, driver reset/TDR)"));
        assert!(!is_gpu_hang_err("out of device memory"));
    }
}
