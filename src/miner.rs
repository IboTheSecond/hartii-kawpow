//! Mining loop: epoch/DAG management, background per-period kernel compilation with hot swap, double-buffered dispatch,
//! CPU validation of every candidate before it is reported.
use crate::compile;
use crate::ethash::{self, EpochCtx};
use crate::glsl::Layout;
use crate::gpu::*;
use crate::json::escape;
use crate::prebuild::{self, Mode, Plan, Sizes};
use crate::kawpow::{digest_leq, hash_program, to_hex, LightDag, Program, PERIOD_LENGTH};
use crate::vk::Vk;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Job {
    pub id: String,
    /// sha256d of the 80-byte donor header input, display order: exactly what the stratum notify carries
    pub header_hash: [u8; 32],
    pub target: [u8; 32],
    pub height: u64,
    pub clean: bool,
    /// extranonce prefix: the top `en_bits` bits of every nonce
    pub en_value: u64,
    pub en_bits: u32,
}

#[derive(Clone, Debug)]
pub struct ShareEv {
    pub job_id: String,
    pub nonce: u64,
    pub mix: [u8; 32],
    pub digest: [u8; 32],
    pub stale: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub hashrate: f64,
    pub avg_hashrate: f64,
    pub hashes: u64,
    pub shares_found: u64,
    pub gpu_invalid: u64,
    pub dropped_results: u64,
    pub height: u64,
    pub period: u64,
    pub epoch: u64,
    pub batch: u32,
    pub uptime_s: f64,
    pub kernel_stalls: u64,
}

pub enum Event {
    Log(String),
    Job { id: String, height: u64, period: u64, epoch: u64 },
    Kernel { period: u64, compile_ms: u128, cached: bool, ahead: bool },
    Swap { period: u64, stall_ms: u128 },
    Dag { epoch: u64, bytes: u64, chunks: u32, seconds: f64, cache_seconds: f64 },
    Share(ShareEv),
    Status(Status),
    Error(String),
    /// next-epoch pre-build progress: state is started | dag-ready | cache-ready | fallback
    Prebuild { epoch: u64, plan: String, state: String },
    /// the DAG changed epoch; `prebuilt` true = adopted a pre-built DAG
    Epoch { epoch: u64, prebuilt: bool, stall_ms: u128 },
}

impl Event {
    pub fn json(&self) -> String {
        match self {
            Event::Log(m) => format!("{{\"type\":\"log\",\"msg\":{}}}", escape(m)),
            Event::Error(m) => format!("{{\"type\":\"error\",\"msg\":{}}}", escape(m)),
            Event::Job { id, height, period, epoch } => format!("{{\"type\":\"job\",\"id\":{},\"height\":{},\"period\":{},\"epoch\":{}}}", escape(id), height, period, epoch),
            Event::Kernel { period, compile_ms, cached, ahead } => format!("{{\"type\":\"kernel\",\"period\":{},\"compile_ms\":{},\"spv_cached\":{},\"compiled_ahead\":{}}}", period, compile_ms, cached, ahead),
            Event::Swap { period, stall_ms } => format!("{{\"type\":\"swap\",\"period\":{},\"stall_ms\":{}}}", period, stall_ms),
            Event::Dag { epoch, bytes, chunks, seconds, cache_seconds } => format!("{{\"type\":\"dag\",\"epoch\":{},\"bytes\":{},\"chunks\":{},\"seconds\":{:.1},\"cache_seconds\":{:.1}}}", epoch, bytes, chunks, seconds, cache_seconds),
            Event::Share(s) => format!("{{\"type\":\"share\",\"job\":{},\"nonce\":\"0x{:016x}\",\"mix\":\"{}\",\"digest\":\"{}\",\"stale\":{}}}", escape(&s.job_id), s.nonce, to_hex(&s.mix), to_hex(&s.digest), s.stale),
            Event::Prebuild { epoch, plan, state } => format!("{{\"type\":\"prebuild\",\"epoch\":{},\"plan\":{},\"state\":{}}}", epoch, escape(plan), escape(state)),
            Event::Epoch { epoch, prebuilt, stall_ms } => format!("{{\"type\":\"epoch\",\"epoch\":{},\"prebuilt\":{},\"stall_ms\":{}}}", epoch, prebuilt, stall_ms),
            Event::Status(s) => format!(
                "{{\"type\":\"status\",\"hashrate_hs\":{:.0},\"avg_hashrate_hs\":{:.0},\"hashes\":{},\"shares_found\":{},\"gpu_invalid\":{},\"dropped_results\":{},\"height\":{},\"period\":{},\"epoch\":{},\"batch\":{},\"uptime_s\":{:.0},\"kernel_stalls\":{}}}",
                s.hashrate, s.avg_hashrate, s.hashes, s.shares_found, s.gpu_invalid, s.dropped_results, s.height, s.period, s.epoch, s.batch, s.uptime_s, s.kernel_stalls
            ),
        }
    }
    pub fn text(&self) -> String {
        match self {
            Event::Log(m) => m.clone(),
            Event::Error(m) => format!("ERROR {}", m),
            Event::Job { id, height, period, epoch } => format!("job {} height {} period {} epoch {}", id, height, period, epoch),
            Event::Kernel { period, compile_ms, cached, ahead } => format!("kernel period {} ready in {} ms{}{}", period, compile_ms, if *cached { " (SPIR-V cache)" } else { "" }, if *ahead { " [compiled ahead]" } else { "" }),
            Event::Swap { period, stall_ms } => format!("pipeline swap to period {} (stall {} ms)", period, stall_ms),
            Event::Dag { epoch, bytes, chunks, seconds, cache_seconds } => format!("DAG epoch {}: {:.2} GiB in {} chunks, cache {:.1} s + GPU build {:.1} s", epoch, *bytes as f64 / 1073741824.0, chunks, cache_seconds, seconds),
            Event::Share(s) => format!("SHARE job {} nonce 0x{:016x} digest {}{}", s.job_id, s.nonce, &to_hex(&s.digest)[..16], if s.stale { " (stale)" } else { "" }),
            Event::Prebuild { epoch, plan, state } => format!("prebuild epoch {} ({}): {}", epoch, plan, state),
            Event::Epoch { epoch, prebuilt, stall_ms } => format!("epoch {} active ({}, stall {} ms)", epoch, if *prebuilt { "pre-built DAG" } else { "rebuilt after the boundary" }, stall_ms),
            Event::Status(s) => format!("{:.3} MH/s (avg {:.3}) hashes {} shares {} invalid {} height {} period {} batch {}", s.hashrate / 1e6, s.avg_hashrate / 1e6, s.hashes, s.shares_found, s.gpu_invalid, s.height, s.period, s.batch),
        }
    }
}

/// Synthetic epochs for tests and bench: cache size fixed, dataset = base + step * epoch, epoch length configurable.
#[derive(Clone, Copy, Debug)]
pub struct Synth {
    pub cache_bytes: u64,
    pub dataset_base: u64,
    pub dataset_step: u64,
    pub epoch_len: u64,
}

#[derive(Clone)]
pub struct MinerOpts {
    pub local: u32,
    pub opt: bool,
    pub glslc: Option<String>,
    pub cache_dir: PathBuf,
    pub synth: Option<Synth>,
    pub target_ms: u64,
    pub max_batch: u32,
    pub status_secs: u64,
    pub max_seconds: Option<f64>,
    /// nonce counter start (random if None)
    pub nonce_seed: Option<u64>,
    pub prefetch: u64,
    pub prebuild: Mode,
    /// last fraction of the epoch in which the next epoch is pre-built (default 0.10)
    pub prebuild_window: f64,
    /// GPU time share of the background DAG build (default 0.08)
    pub prebuild_share: f64,
    /// pretend the device heap has this size (tests, or to force the fallback)
    pub heap_override: Option<u64>,
    pub headroom: u64,
}
impl Default for MinerOpts {
    fn default() -> Self {
        MinerOpts { local: 128, opt: true, glslc: None, cache_dir: "cache".into(), synth: None, target_ms: 120, max_batch: 1 << 22, status_secs: 10, max_seconds: None, nonce_seed: None, prefetch: 2, prebuild: Mode::Auto, prebuild_window: 0.10, prebuild_share: 0.08, heap_override: None, headroom: 768 << 20 }
    }
}
impl MinerOpts {
    pub fn epoch_len(&self) -> u64 {
        self.synth.map(|s| s.epoch_len).unwrap_or(ethash::EPOCH_LENGTH)
    }
    pub fn epoch_of(&self, height: u64) -> u64 {
        height / self.epoch_len()
    }
    /// (cache bytes, dataset bytes)
    pub fn sizes(&self, epoch: u64) -> (u64, u64) {
        match self.synth {
            Some(s) => (s.cache_bytes, s.dataset_base + s.dataset_step * epoch),
            None => (ethash::cache_size(epoch), ethash::dataset_size(epoch)),
        }
    }
    pub fn make_ctx(&self, epoch: u64) -> EpochCtx {
        match self.synth {
            Some(_) => {
                let (c, d) = self.sizes(epoch);
                EpochCtx::custom(epoch, c, d)
            }
            None => EpochCtx::new(epoch),
        }
    }
}

/// Background kernel compiler: glslc + shader module + pipeline creation run off the mining thread.
struct Kernels {
    factory: KernelFactory,
    ready: Arc<Mutex<HashMap<u64, Result<Kernel, String>>>>,
    requested: HashSet<u64>,
    tx: Option<Sender<u64>>,
    thread: Option<std::thread::JoinHandle<()>>,
    ahead: Arc<Mutex<HashSet<u64>>>,
}
impl Kernels {
    fn new(factory: KernelFactory) -> Kernels {
        let ready: Arc<Mutex<HashMap<u64, Result<Kernel, String>>>> = Arc::new(Mutex::new(HashMap::new()));
        let ahead = Arc::new(Mutex::new(HashSet::new()));
        let (tx, rx) = channel::<u64>();
        let f = factory.clone();
        let r2 = ready.clone();
        let thread = std::thread::spawn(move || {
            while let Ok(p) = rx.recv() {
                let k = f.build(p);
                r2.lock().unwrap().insert(p, k);
            }
        });
        Kernels { factory, ready, requested: HashSet::new(), tx: Some(tx), thread: Some(thread), ahead }
    }
    fn request(&mut self, period: u64, ahead: bool) {
        if self.requested.insert(period) {
            if ahead {
                self.ahead.lock().unwrap().insert(period);
            }
            let _ = self.tx.as_ref().unwrap().send(period);
        }
    }
    fn take_ready(&self, period: u64) -> Option<Result<(), String>> {
        match self.ready.lock().unwrap().get(&period) {
            Some(Ok(_)) => Some(Ok(())),
            Some(Err(e)) => Some(Err(e.clone())),
            None => None,
        }
    }
    fn with<R>(&self, period: u64, f: impl FnOnce(&Kernel) -> R) -> Option<R> {
        self.ready.lock().unwrap().get(&period).and_then(|r| r.as_ref().ok()).map(f)
    }
    fn gc(&mut self, keep_from: u64, keep_to: u64, in_use: &[u64]) {
        let mut g = self.ready.lock().unwrap();
        let old: Vec<u64> = g.keys().cloned().filter(|p| (*p < keep_from || *p > keep_to) && !in_use.contains(p)).collect();
        for p in old {
            if let Some(Ok(k)) = g.remove(&p) {
                self.factory.destroy(&k);
            }
            self.requested.remove(&p);
        }
    }
    fn shutdown(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        let mut g = self.ready.lock().unwrap();
        for (_, k) in g.drain() {
            if let Ok(k) = k {
                self.factory.destroy(&k);
            }
        }
    }
}

struct EpochState {
    epoch: u64,
    ctx: Arc<EpochCtx>,
    engine: Engine,
    kernels: Kernels,
}

struct JobCtx {
    job: Job,
    period: u64,
    prog: Arc<Program>,
}

fn rand_u64() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
    let mut x = t ^ 0x9e3779b97f4a7c15 ^ ((std::process::id() as u64) << 32);
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

/// Next-epoch pre-build in progress (CPU cache thread, then GPU DAG in small paced dispatches, then first kernels).
struct Pre {
    epoch: u64,
    plan: Plan,
    started: Instant,
    cache_thread: Option<std::thread::JoinHandle<EpochCtx>>,
    ctx: Option<Arc<EpochCtx>>,
    engine: Option<Engine>,
    kernels: Option<Kernels>,
    dag_done: bool,
    dag_started: Option<Instant>,
    next_step: Instant,
    steps: u64,
    busy: Duration,
    first_period: u64,
    kernel_reported: bool,
}
impl Pre {
    fn discard(mut self) {
        if let Some(mut k) = self.kernels.take() {
            k.shutdown();
        }
        if let Some(mut e) = self.engine.take() {
            e.free_dag();
        }
    }
    fn join_cache(&mut self) {
        if let Some(t) = self.cache_thread.take() {
            if let Ok(c) = t.join() {
                self.ctx = Some(Arc::new(c));
            }
        }
    }
    fn tick(&mut self, vk: &Arc<Vk>, opts: &MinerOpts, glslc: &std::path::Path, queue_wait: Duration, emit: &mut dyn FnMut(Event)) {
        if self.cache_thread.as_ref().map(|t| t.is_finished()).unwrap_or(false) {
            self.join_cache();
            emit(Event::Prebuild { epoch: self.epoch, plan: format!("{:?}", self.plan), state: format!("cache-ready ({:.1} s)", self.started.elapsed().as_secs_f64()) });
        }
        if self.plan != Plan::Full {
            return;
        }
        if self.dag_done {
            if !self.kernel_reported {
                if let Some(Ok(())) = self.kernels.as_ref().and_then(|k| k.take_ready(self.first_period)) {
                    self.kernel_reported = true;
                    emit(Event::Prebuild { epoch: self.epoch, plan: "Full".into(), state: "kernel-ready".into() });
                }
            }
            return;
        }
        let Some(ctx) = self.ctx.clone() else { return };
        if self.engine.is_none() {
            let layout = Layout::for_device(ctx.dataset_bytes, vk.info.max_storage_buffer_range, vk.info.max_alloc_size);
            let r = Engine::new(vk.clone(), layout, opts.local, glslc.to_path_buf(), opts.cache_dir.clone(), opts.opt).and_then(|mut e| e.begin_dag(&ctx.cache, None, 8, 30).map(|_| e));
            match r {
                Ok(e) => {
                    // compile the first kernels of the new epoch now, in the background, while the DAG builds
                    let mut k = Kernels::new(e.factory());
                    let first = self.epoch * opts.epoch_len() / PERIOD_LENGTH;
                    k.request(first, true);
                    k.request(first + 1, true);
                    self.kernels = Some(k);
                    self.first_period = first;
                    self.engine = Some(e);
                    self.dag_started = Some(Instant::now());
                    emit(Event::Prebuild { epoch: self.epoch, plan: "Full".into(), state: "dag-started".into() });
                }
                Err(e) => {
                    self.plan = Plan::CacheOnly;
                    emit(Event::Prebuild { epoch: self.epoch, plan: "CacheOnly".into(), state: format!("fallback: cannot allocate the second DAG ({})", e) });
                }
            }
            return;
        }
        if !self.kernel_reported {
            if let Some(Ok(())) = self.kernels.as_ref().and_then(|k| k.take_ready(self.first_period)) {
                self.kernel_reported = true;
                emit(Event::Prebuild { epoch: self.epoch, plan: "Full".into(), state: "kernel-ready".into() });
            }
        }
        if Instant::now() < self.next_step {
            return;
        }
        let eng = self.engine.as_mut().unwrap();
        match eng.dag_step(queue_wait) {
            Ok((dt, done)) => {
                self.steps += 1;
                self.busy += dt;
                self.next_step = Instant::now() + prebuild::pause_after(dt, opts.prebuild_share);
                if done {
                    self.dag_done = true;
                    emit(Event::Prebuild { epoch: self.epoch, plan: "Full".into(), state: format!("dag-ready ({:.1} s wall, {:.1} s GPU busy, {} steps)", self.dag_started.unwrap().elapsed().as_secs_f64(), self.busy.as_secs_f64(), self.steps) });
                }
            }
            Err(e) => {
                if let Some(mut e2) = self.engine.take() {
                    e2.free_dag();
                }
                self.plan = Plan::CacheOnly;
                emit(Event::Prebuild { epoch: self.epoch, plan: "CacheOnly".into(), state: format!("fallback: DAG step failed ({})", e) });
            }
        }
    }
}

fn process(es: &EpochState, jctx: &JobCtx, cur: &Option<Arc<JobCtx>>, cands: Vec<Candidate>, st: &mut Status, emit: &mut dyn FnMut(Event)) {
    for c in cands {
        // CPU validation: recompute from the epoch cache; never report what the CPU does not confirm
        let h = hash_program(&jctx.prog, &LightDag { cache: &es.ctx.cache }, &es.ctx.cdag, es.ctx.dataset_bytes, &jctx.job.header_hash, c.nonce);
        if h.mix != c.mix {
            st.gpu_invalid += 1;
            emit(Event::Error(format!("GPU/CPU mismatch for nonce 0x{:016x}: not reporting it", c.nonce)));
            continue;
        }
        if !digest_leq(&h.digest, &jctx.job.target) {
            continue;
        }
        st.shares_found += 1;
        let stale = cur.as_ref().map(|c| c.job.id != jctx.job.id).unwrap_or(true);
        emit(Event::Share(ShareEv { job_id: jctx.job.id.clone(), nonce: c.nonce, mix: h.mix, digest: h.digest, stale }));
    }
}

pub fn run(vk: Arc<Vk>, opts: MinerOpts, jobs: Receiver<Job>, emit: &mut dyn FnMut(Event), stop: Arc<AtomicBool>) -> Result<(), String> {
    let glslc = compile::find_glslc(opts.glslc.as_deref())?;
    let heap = opts.heap_override.unwrap_or_else(|| vk.info.heaps.iter().map(|h| h.size).max().unwrap_or(0));
    emit(Event::Log(format!("device {} | glslc {} | local size {} | heap {} MiB | prebuild {:?}", vk.info.name, glslc.display(), opts.local, heap >> 20, opts.prebuild)));
    let start = Instant::now();
    let mut state: Option<EpochState> = None;
    let mut pre: Option<Pre> = None;
    let mut pre_done_for: Option<u64> = None;
    let mut cur: Option<Arc<JobCtx>> = None;
    let mut tags: HashMap<u64, Arc<JobCtx>> = HashMap::new();
    let mut tag_counter = 0u64;
    let mut progs: HashMap<u64, Arc<Program>> = HashMap::new();
    let mut st = Status::default();
    let mut batch: u32 = 4096;
    let mut counter: u64 = opts.nonce_seed.unwrap_or_else(rand_u64);
    let mut last_status = Instant::now();
    let mut last_hashes = 0u64;
    let mut it = 0usize;
    let mut cur_kernel_period: Option<u64> = None;
    let mut seen_periods: HashSet<u64> = HashSet::new();
    let mut disconnected = false;
    let mut last_per_ms = 0u64;

    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if let Some(ms) = opts.max_seconds {
            if start.elapsed().as_secs_f64() >= ms {
                break;
            }
        }
        // newest job wins
        loop {
            match jobs.try_recv() {
                Ok(j) => {
                    let period = j.height / PERIOD_LENGTH;
                    let prog = progs.entry(period).or_insert_with(|| Arc::new(Program::generate(period))).clone();
                    let epoch = opts.epoch_of(j.height);
                    emit(Event::Job { id: j.id.clone(), height: j.height, period, epoch });
                    st.height = j.height;
                    cur = Some(Arc::new(JobCtx { job: j, period, prog }));
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        let jc = match &cur {
            Some(j) => j.clone(),
            None => {
                if disconnected {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        let want_epoch = opts.epoch_of(jc.job.height);
        if state.as_ref().map(|s| s.epoch) != Some(want_epoch) {
            let t0 = Instant::now();
            let mut adopted: Option<EpochState> = None;
            let mut reuse_ctx: Option<Arc<EpochCtx>> = None;
            if let Some(mut p) = pre.take() {
                if p.epoch == want_epoch {
                    p.join_cache();
                    if p.dag_done && p.engine.is_some() && p.ctx.is_some() {
                        // first kernel of the new epoch (normally compiled ahead already)
                        let k = p.kernels.as_mut().unwrap();
                        k.request(jc.period, false);
                        loop {
                            match k.take_ready(jc.period) {
                                Some(Ok(())) => break,
                                Some(Err(e)) => return Err(format!("kernel for period {} failed: {}", jc.period, e)),
                                None => std::thread::sleep(Duration::from_millis(2)),
                            }
                        }
                        adopted = Some(EpochState { epoch: want_epoch, ctx: p.ctx.take().unwrap(), engine: p.engine.take().unwrap(), kernels: p.kernels.take().unwrap() });
                    } else {
                        reuse_ctx = p.ctx.take();
                        if reuse_ctx.is_some() {
                            emit(Event::Prebuild { epoch: want_epoch, plan: format!("{:?}", p.plan), state: "fallback: DAG not pre-built, reusing the pre-built light cache for a fast rebuild".into() });
                        }
                        p.discard();
                    }
                } else {
                    p.discard();
                }
            }
            pre_done_for = None;
            if let Some(mut old) = state.take() {
                // finish what is in flight and validate it against the OLD epoch before it goes away
                for s in 0..2 {
                    if old.engine.slot_in_flight(s) {
                        let tag = old.engine.slot_tag(s);
                        let (_, hd, _) = old.engine.slot_meta(s);
                        let (c, d) = old.engine.collect(s)?;
                        st.hashes += hd as u64;
                        st.dropped_results += d as u64;
                        if let Some(j) = tags.get(&tag).cloned() {
                            process(&old, &j, &cur, c, &mut st, emit);
                        }
                    }
                }
                tags.clear();
                old.kernels.shutdown();
                old.engine.free_dag();
            }
            if let Some(a) = adopted {
                state = Some(a);
                emit(Event::Epoch { epoch: want_epoch, prebuilt: true, stall_ms: t0.elapsed().as_millis() });
            } else {
                let (cache_bytes, dataset_bytes) = opts.sizes(want_epoch);
                if dataset_bytes + cache_bytes + (64 << 20) > heap {
                    return Err(format!("epoch {} needs a {:.2} GiB DAG + {:.0} MiB cache but the largest device memory heap is {:.2} GiB: this GPU cannot mine the current KawPoW epoch", want_epoch, dataset_bytes as f64 / 1073741824.0, cache_bytes as f64 / 1048576.0, heap as f64 / 1073741824.0));
                }
                let ctx = match reuse_ctx {
                    Some(c) => c,
                    None => {
                        emit(Event::Log(format!("epoch {}: building {:.0} MiB cache on CPU", want_epoch, cache_bytes as f64 / 1048576.0)));
                        Arc::new(opts.make_ctx(want_epoch))
                    }
                };
                let cache_s = t0.elapsed().as_secs_f64();
                let layout = Layout::for_device(ctx.dataset_bytes, vk.info.max_storage_buffer_range, vk.info.max_alloc_size);
                let mut engine = Engine::new(vk.clone(), layout, opts.local, glslc.clone(), opts.cache_dir.clone(), opts.opt)?;
                let mut logf = |s: String| emit(Event::Log(s));
                let took = engine.build_dag(&ctx.cache, None, &mut logf)?;
                emit(Event::Dag { epoch: want_epoch, bytes: ctx.dataset_bytes, chunks: layout.chunks(), seconds: took.as_secs_f64(), cache_seconds: cache_s });
                let kernels = Kernels::new(engine.factory());
                state = Some(EpochState { epoch: want_epoch, ctx, engine, kernels });
                emit(Event::Epoch { epoch: want_epoch, prebuilt: false, stall_ms: t0.elapsed().as_millis() });
            }
            cur_kernel_period = None;
            seen_periods.clear();
            st.epoch = want_epoch;
            continue;
        }
        let es = state.as_mut().unwrap();
        // kernel for this period; compile the next ones ahead of time
        let period = jc.period;
        if !es.kernels.requested.contains(&period) {
            es.kernels.request(period, false);
        }
        for a in 1..=opts.prefetch {
            es.kernels.request(period + a, true);
        }
        let swap_t = Instant::now();
        let mut stalled = false;
        loop {
            match es.kernels.take_ready(period) {
                Some(Ok(())) => break,
                Some(Err(e)) => return Err(format!("kernel for period {} failed: {}", period, e)),
                None => {
                    stalled = true;
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if seen_periods.insert(period) {
            let (cm, cached) = es.kernels.with(period, |k| (k.compile_ms, k.cached_spv)).unwrap();
            let ahead = es.kernels.ahead.lock().unwrap().contains(&period);
            emit(Event::Kernel { period, compile_ms: cm, cached, ahead });
        }
        if cur_kernel_period != Some(period) {
            if cur_kernel_period.is_some() {
                let stall = if stalled { swap_t.elapsed().as_millis() } else { 0 };
                if stalled {
                    st.kernel_stalls += 1;
                }
                emit(Event::Swap { period, stall_ms: stall });
            }
            cur_kernel_period = Some(period);
            st.period = period;
            let in_use: Vec<u64> = (0..2).filter(|s| es.engine.slot_in_flight(*s)).map(|s| es.engine.slot_period(s)).collect();
            es.kernels.gc(period.saturating_sub(1), period + opts.prefetch + 1, &in_use);
        }

        // ---- dispatch (alternate slots) ----
        let s = it % 2;
        it += 1;
        if es.engine.slot_in_flight(s) {
            let tag = es.engine.slot_tag(s);
            let (_, hashes_done, submitted) = es.engine.slot_meta(s);
            let (cands, dropped) = es.engine.collect(s)?;
            let dt = submitted.elapsed();
            st.hashes += hashes_done as u64;
            st.dropped_results += dropped as u64;
            // dt covers this slot plus waiting behind the other one: kernel time is about half
            let per = dt.as_millis() as u64 / 2;
            last_per_ms = per;
            if per < opts.target_ms / 2 && batch < opts.max_batch {
                batch = (batch * 2).min(opts.max_batch);
            } else if per > opts.target_ms * 2 && batch > 256 {
                batch = (batch / 2).max(256);
            }
            if let Some(jctx) = tags.get(&tag).cloned() {
                process(es, &jctx, &cur, cands, &mut st, emit);
            }
            if tags.len() > 8 {
                let live: HashSet<u64> = (0..2).filter(|s| es.engine.slot_in_flight(*s)).map(|s| es.engine.slot_tag(s)).collect();
                tags.retain(|t, _| live.contains(t) || *t + 6 >= tag_counter);
            }
        }
        // new work
        tag_counter += 1;
        tags.insert(tag_counter, jc.clone());
        let nonce = if jc.job.en_bits == 0 {
            counter
        } else {
            let mask = if jc.job.en_bits >= 64 { 0 } else { u64::MAX >> jc.job.en_bits };
            (jc.job.en_value << (64 - jc.job.en_bits)) | (counter & mask)
        };
        counter = counter.wrapping_add(batch as u64);
        let sj = SearchJob { header_words: header_words(&jc.job.header_hash), t0: target_words(&jc.job.target).0, t1: target_words(&jc.job.target).1 };
        let hpg = opts.local / 16;
        let n = (batch / hpg).max(1) * hpg;
        let sub = es.kernels.with(period, |k| es.engine.submit(s, k, &sj, nonce, n, tag_counter)).unwrap();
        sub?;
        st.batch = n;

        // ---- next-epoch pre-build (trigger, then paced background steps) ----
        if pre.is_none() && pre_done_for != Some(es.epoch + 1) && opts.prebuild != Mode::Off && opts.epoch_of(jc.job.height) == es.epoch {
            let next = es.epoch + 1;
            let (nc, nd) = opts.sizes(next);
            let win = prebuild::in_window(jc.job.height, opts.epoch_len(), opts.prebuild_window);
            let plan = prebuild::decide(opts.prebuild, win, &Sizes { cur_dataset: es.ctx.dataset_bytes, cur_cache: es.ctx.cache.len() as u64 * 4, next_dataset: nd, next_cache: nc }, heap, opts.headroom);
            if plan != Plan::None {
                pre_done_for = Some(next);
                let o2 = opts.clone();
                emit(Event::Prebuild { epoch: next, plan: format!("{:?}", plan), state: "started".into() });
                pre = Some(Pre { epoch: next, plan, started: Instant::now(), cache_thread: Some(std::thread::spawn(move || o2.make_ctx(next))), ctx: None, engine: None, kernels: None, dag_done: false, dag_started: None, next_step: Instant::now(), steps: 0, busy: Duration::ZERO, first_period: 0, kernel_reported: false });
            }
        }
        if let Some(p) = pre.as_mut() {
            p.tick(&vk, &opts, &glslc, Duration::from_millis(last_per_ms), emit);
        }

        if last_status.elapsed() >= Duration::from_secs(opts.status_secs) {
            let el = last_status.elapsed().as_secs_f64();
            st.hashrate = (st.hashes - last_hashes) as f64 / el;
            st.uptime_s = start.elapsed().as_secs_f64();
            st.avg_hashrate = st.hashes as f64 / st.uptime_s;
            last_hashes = st.hashes;
            last_status = Instant::now();
            emit(Event::Status(st.clone()));
        }
    }
    if let Some(p) = pre.take() {
        p.discard();
    }
    // drain
    if let Some(mut es) = state.take() {
        for s in 0..2 {
            if let Ok((_, _)) = es.engine.collect(s) {}
        }
        st.uptime_s = start.elapsed().as_secs_f64();
        st.avg_hashrate = st.hashes as f64 / st.uptime_s.max(1e-9);
        st.hashrate = st.avg_hashrate;
        emit(Event::Status(st.clone()));
        es.kernels.shutdown();
    }
    Ok(())
}
