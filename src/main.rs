use hartii_kawpow::gpu;
use hartii_kawpow::json::sanitize_terminal;
use hartii_kawpow::kawpow::to_hex;
use hartii_kawpow::miner::{self, Event, Job, MinerOpts, Synth};
use hartii_kawpow::stratum;
use hartii_kawpow::vk::Vk;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const USAGE: &str = "hartii-kawpow 0.6.0 - KawPoW GPU miner for Quai's SOAP KawPoW lane (BETA, Vulkan compute, per-period kernel generation, Granlund-Montgomery constant-divisor pass)

USAGE
  hartii-kawpow info                         list the GPU and its limits
  hartii-kawpow selftest [--local N]         GPU vs CPU reference on a tiny synthetic epoch (DAG + two period kernels)
  hartii-kawpow bench [options]              offline benchmark on a synthetic header (no network)
  hartii-kawpow mine --pool host:port[,backup:port] --user <quai address>.<worker> [options]

COMMON OPTIONS
  --gpu N            Vulkan device index (default 0)
  --local N          work-group size, nonzero multiple of 16 (default 128)
  --subgroup M       search kernel broadcast/reduction path: auto (default), on, off
  --glslc PATH       path of glslc (default: HARTII_GLSLC, VULKAN_SDK, C:/VulkanSDK/*/Bin)
  --cache-dir DIR    SPIR-V cache directory (default ./cache; atomic & pruned, non-fatal if unwritable)
  --no-opt           compile kernels with -O0 (faster to build, slower to run)
  --json             machine readable: one JSON object per line on stdout (see docs/INTEGRATION.md)
  --status SEC       status interval in seconds >= 1 (default 10)
  --duration SEC     stop after SEC seconds (in bench: active steady-state hashing seconds after DAG/shader setup)
  --prebuild M       next-epoch DAG pre-build: auto (default; only if two DAGs fit in DEVICE_LOCAL VRAM), on, off
  --prebuild-window F  last fraction of the epoch in which pre-building starts (default 0.10 = last 750 donor blocks)
  --prebuild-share F   GPU time share of the background build (default 0.08)

BENCH OPTIONS
  --height H         donor height that selects epoch and period (default 4669902, the Quai KawPoW epoch 622 at time of writing)
  --dag-mb M         SYNTHETIC smaller DAG of M MiB (and a 4 MiB cache) instead of the real epoch DAG; results are not comparable
  --bits B           synthetic share target: one candidate per about 2^B hashes (default 24)
  --period-swap SEC  advance the donor height by 3 every SEC seconds to exercise the pipeline swap

MINE OPTIONS
  --pool URL[,URL]   one or more pool endpoints (stratum+tcp://host:port or host:port; may also pass -o multiple times)
  --pass P           pool password (default x)
  --lock L           LMT lockup preference for hartii-miner / go-quai stratum: 0, 1 (3m), 2 (6m), 3 (12m)
  --floor BPS        optional UnlockDesk auto-sell discount floor in bps (0..3000, appended to stratum password)
  --http-port PORT   optional localhost-only (127.0.0.1) HTTP server (GET /status, /metrics, /health)
  --dry-run          connect and mine, validate shares on the CPU, send eth_submitHashrate keepalives, but NEVER send mining.submit
";

#[derive(Default, Debug)]
struct Args {
    cmd: String,
    kv: HashMap<String, String>,
    flags: Vec<String>,
}

const BOOL_FLAGS: &[&str] = &["json", "dry-run", "no-opt", "help", "version"];
const VALUE_KEYS: &[&str] = &[
    "pool",
    "user",
    "pass",
    "algo",
    "gpu",
    "local",
    "subgroup",
    "glslc",
    "cache-dir",
    "status",
    "duration",
    "prebuild",
    "prebuild-window",
    "prebuild-share",
    "height",
    "dag-mb",
    "bits",
    "period-swap",
    "lock",
    "floor",
    "http-port",
    "test-dag-mb",
];

fn parse_args_from(argv: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut i = 0;
    while i < argv.len() {
        let s = &argv[i];
        // hub / kawpowminer style short flags: -o pool, -u user, -p pass, -a algo
        let short = match s.as_str() {
            "-o" => Some("pool"),
            "-u" => Some("user"),
            "-p" => Some("pass"),
            "-a" => Some("algo"),
            "--version" | "-V" => Some("version"),
            "-h" => Some("help"),
            _ => None,
        };
        if let Some(k) = short {
            if k == "version" || k == "help" {
                a.flags.push(k.into());
            } else {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| format!("option '{}' requires a value", s))?;
                if k == "pool" {
                    if let Some(existing) = a.kv.get_mut("pool") {
                        existing.push(',');
                        existing.push_str(val);
                    } else {
                        a.kv.insert("pool".into(), val.clone());
                    }
                } else {
                    a.kv.insert(k.to_string(), val.clone());
                }
            }
        } else if let Some(k) = s.strip_prefix("--") {
            if BOOL_FLAGS.contains(&k) {
                a.flags.push(k.to_string());
            } else if VALUE_KEYS.contains(&k) {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| format!("option '--{}' requires a value", k))?;
                if val.starts_with("--") {
                    return Err(format!("option '--{}' requires a value, got '{}'", k, val));
                }
                if k == "pool" {
                    if let Some(existing) = a.kv.get_mut("pool") {
                        existing.push(',');
                        existing.push_str(val);
                    } else {
                        a.kv.insert("pool".into(), val.clone());
                    }
                } else {
                    a.kv.insert(k.to_string(), val.clone());
                }
            } else {
                return Err(format!("unknown option '--{}'", k));
            }
        } else if s.starts_with('-') {
            return Err(format!("unknown option '{}'", s));
        } else if a.cmd.is_empty() {
            a.cmd = s.clone();
        } else {
            return Err(format!("unexpected positional argument '{}'", s));
        }
        i += 1;
    }
    Ok(a)
}

impl Args {
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
    fn num_req<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>, String> {
        match self.kv.get(k) {
            None => Ok(None),
            Some(v) => v
                .parse::<T>()
                .map(Some)
                .map_err(|_| format!("invalid numeric value '{}' for --{}", v, k)),
        }
    }
    fn num_or_die<T: std::str::FromStr>(&self, k: &str) -> Option<T> {
        self.num_req(k).unwrap_or_else(|e| die(&e))
    }
}

fn die(msg: &str) -> ! {
    eprintln!("error: {}", msg);
    std::process::exit(2)
}

fn printer(json: bool) -> impl Fn(&Event) + Clone + Send + Sync + 'static {
    let lock = Arc::new(Mutex::new(()));
    move |e: &Event| {
        let _g = lock.lock().unwrap();
        let mut out = std::io::stdout().lock();
        if json {
            let _ = writeln!(out, "{}", e.json());
        } else {
            let _ = writeln!(out, "{}", e.text());
        }
        let _ = out.flush();
    }
}

fn parse_subgroup_opt(a: &Args) -> Option<bool> {
    match a.kv.get("subgroup").map(|s| s.trim().to_ascii_lowercase()) {
        None => None,
        Some(ref s) if s == "auto" => None,
        Some(ref s) if s == "on" || s == "true" || s == "1" => Some(true),
        Some(ref s) if s == "off" || s == "false" || s == "0" => Some(false),
        Some(other) => die(&format!("--subgroup must be auto, on, or off (got '{}')", other)),
    }
}

fn miner_opts(a: &Args) -> MinerOpts {
    let mut o = MinerOpts::default();
    if let Some(l) = a.num_or_die::<u32>("local") {
        if l == 0 || l % 16 != 0 {
            die("--local must be a positive multiple of 16");
        }
        o.local = l;
    }
    o.subgroup_mode = Arc::new(AtomicU8::new(gpu::subgroup_mode_from_opt(parse_subgroup_opt(a))));
    o.opt = !a.flag("no-opt");
    o.glslc = a.kv.get("glslc").cloned();
    if let Some(d) = a.kv.get("cache-dir") {
        o.cache_dir = d.into();
    }
    if let Some(s) = a.num_or_die::<u64>("status") {
        if s == 0 {
            die("--status must be >= 1 second");
        }
        o.status_secs = s;
    }
    if let Some(dur) = a.num_or_die::<f64>("duration") {
        if !(dur > 0.0 && dur.is_finite()) {
            die("--duration must be a positive number of seconds");
        }
        o.max_seconds = Some(dur);
    }
    if let Some(p) = a.kv.get("prebuild") {
        o.prebuild = hartii_kawpow::prebuild::Mode::parse(p).unwrap_or_else(|| die("--prebuild must be auto, on or off"));
    }
    if let Some(w) = a.num_or_die::<f64>("prebuild-window") {
        o.prebuild_window = w;
    }
    if let Some(w) = a.num_or_die::<f64>("prebuild-share") {
        o.prebuild_share = w;
    }
    o
}

fn open_vk(a: &Args) -> Arc<Vk> {
    let idx = a.num_or_die::<usize>("gpu").unwrap_or(0);
    Arc::new(Vk::new(idx).unwrap_or_else(|e| die(&e)))
}

fn cmd_info(a: &Args) {
    let vk = open_vk(a);
    let i = &vk.info;
    println!(
        "device: {} (vendor {:#x}, type {}, Vulkan {}.{}, subgroup {} shuffle={} size_ctrl={} [{}..{}])",
        i.name,
        i.vendor_id,
        i.device_type,
        i.api_version >> 22,
        (i.api_version >> 12) & 0x3ff,
        i.subgroup_size,
        i.subgroup_shuffle,
        i.subgroup_size_control,
        i.min_subgroup_size,
        i.max_subgroup_size
    );
    println!(
        "maxStorageBufferRange {} B, maxMemoryAllocationSize {} B, shared memory {} B, max work-group {} invocations, maxWorkGroupCount[0] {}, push constants {} B",
        i.max_storage_buffer_range,
        i.max_alloc_size,
        i.max_compute_shared,
        i.max_wg_invocations,
        i.max_wg_count[0],
        i.max_push_constants
    );
    for (n, h) in i.heaps.iter().enumerate() {
        println!("memory heap {}: {} MiB{}", n, h.size >> 20, if h.flags & 1 != 0 { " (device local)" } else { "" });
    }
    println!("selected DEVICE_LOCAL VRAM heap for DAG sizing: {} MiB", i.device_heap_bytes() >> 20);
    let ep = hartii_kawpow::ethash::epoch_of(4669902);
    println!("KawPoW epoch {} (height 4669902): DAG {:.2} GiB, cache {:.1} MiB", ep, hartii_kawpow::ethash::dataset_size(ep) as f64 / 1073741824.0, hartii_kawpow::ethash::cache_size(ep) as f64 / 1048576.0);
}

fn cmd_bench(a: &Args) {
    let vk = open_vk(a);
    let json = a.flag("json");
    let pr = printer(json);
    let mut opts = miner_opts(a);
    let secs = a.num_or_die::<f64>("duration").unwrap_or(30.0);
    // Measure `secs` of active steady-state GPU hashing AFTER CPU cache build, GPU DAG build, and initial shader compilation.
    opts.mine_seconds = Some(secs);
    opts.max_seconds = None;
    let height = a.num_or_die::<u64>("height").unwrap_or(4669902);
    if let Some(mb) = a.num_or_die::<u64>("dag-mb") {
        opts.synth = Some(Synth { cache_bytes: 4 << 20, dataset_base: mb << 20, dataset_step: 0, epoch_len: 7500 });
        pr(&Event::Log(format!("SYNTHETIC DAG {} MiB (not the real epoch): hashrate is only indicative", mb)));
    }
    let bits = a.num_or_die::<u32>("bits").unwrap_or(24).min(60);
    // share target = 2^(256-bits): about one candidate per 2^bits hashes
    let mut target = [0u8; 32];
    let bit = 256 - bits as usize;
    target[31 - bit / 8] = 1 << (bit % 8);
    let mut hh = [0u8; 32];
    for (i, b) in hh.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(53).wrapping_add(17);
    }
    let (tx, rx) = channel::<Job>();
    let mk = move |h: u64, n: u64| Job { id: format!("bench{}", n), header_hash: hh, seed_hash: None, target, height: h, clean: true, en_value: 0, en_bits: 0, session_gen: 0 };
    tx.send(mk(height, 0)).unwrap();
    let swap = a.num_or_die::<f64>("period-swap");
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let feeder = std::thread::spawn(move || {
        if let Some(s) = swap {
            let mut n = 1;
            while !stop2.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_secs_f64(s));
                if tx.send(mk(height + 3 * n, n)).is_err() {
                    break;
                }
                n += 1;
            }
        } else {
            while !stop2.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    });
    pr(&Event::Log(format!("bench: height {} bits {} for {} s steady-state (setup excluded; nothing is sent anywhere)", height, bits, secs)));
    let mut shares = 0u64;
    let mut steady_mhs: f64 = 0.0;
    let mut wall_mhs: f64 = 0.0;
    let mut mining_s: f64 = 0.0;
    let mut setup_s: f64 = 0.0;
    let gpu_name = vk.info.name.clone();
    let mut dag_mb = a.num_or_die::<u64>("dag-mb").unwrap_or(0);
    let r = miner::run(vk, opts, rx, &mut |e| {
        match e {
            Event::Share(_) => shares += 1,
            Event::Dag { bytes, .. } => dag_mb = bytes >> 20,
            Event::Status(ref s) => {
                steady_mhs = s.steady_hashrate / 1e6;
                wall_mhs = s.avg_hashrate / 1e6;
                mining_s = s.mining_s;
                setup_s = (s.uptime_s - s.mining_s).max(0.0);
            }
            _ => {}
        }
        pr(&e);
    }, stop.clone());
    stop.store(true, Ordering::Relaxed);
    let _ = feeder.join();
    match r {
        Ok(()) => pr(&Event::Log(format!(
            "bench summary: gpu=\"{}\" | dag={} MiB | {:.2} MH/s steady ({:.1} s active, {:.1} s setup excluded, {:.2} MH/s wall) | {} CPU-validated candidates | shares accepted: none yet (offline bench; mainnet proof pending)",
            gpu_name, dag_mb, steady_mhs, mining_s, setup_s, wall_mhs, shares
        ))),
        Err(e) => {
            pr(&Event::Error(e));
            std::process::exit(1)
        }
    }
}

struct MinerStopGuard {
    stop: Arc<AtomicBool>,
    http_state: Arc<Mutex<hartii_kawpow::status::HttpState>>,
}
impl Drop for MinerStopGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Ok(mut g) = self.http_state.lock() {
            g.miner_alive = false;
        }
    }
}

fn cmd_mine(a: &Args) {
    let raw_pool = a.kv.get("pool").cloned().unwrap_or_else(|| die("--pool host:port is required"));
    let pools = stratum::parse_pools(&raw_pool).unwrap_or_else(|e| die(&e));
    let user = a.kv.get("user").cloned().unwrap_or_else(|| die("--user <quai address>.<worker> is required"));
    if user.trim().is_empty() {
        die("--user cannot be empty");
    }
    let base_pass = a.kv.get("pass").cloned().unwrap_or_else(|| "x".into());
    let floor_bps = match a.kv.get("floor") {
        Some(v) => Some(v.parse::<u32>().unwrap_or_else(|_| die("--floor must be an integer in 0..3000"))),
        None => None,
    };
    let pass = stratum::build_pass(&base_pass, a.kv.get("lock").map(|s| s.as_str()), floor_bps).unwrap_or_else(|e| die(&e));
    let json = a.flag("json");
    let pr = printer(json);
    let vk = open_vk(a);
    let mut opts = miner_opts(a);
    if let Some(mb) = a.num_or_die::<u64>("test-dag-mb") {
        // TEST ONLY: synthetic small DAG so a pool flow can be exercised without the 6 GiB epoch DAG. Mix hashes will NOT verify on a real node.
        opts.synth = Some(Synth { cache_bytes: 4 << 20, dataset_base: mb << 20, dataset_step: 0, epoch_len: 7500 });
        pr(&Event::Log(format!("TEST MODE: synthetic {} MiB DAG, shares are not valid on the real network", mb)));
    }
    let is_synth = opts.synth.is_some();
    let dry = a.flag("dry-run");
    let pause_mining = Arc::new(AtomicBool::new(true));
    opts.pause_mining = pause_mining.clone();
    let shared = stratum::ClientShared::new(user.clone(), dry, pause_mining);
    let (job_tx, job_rx) = channel::<Job>();
    let stop = Arc::new(AtomicBool::new(false));
    let headers: Arc<Mutex<stratum::JobHeaders>> = Arc::new(Mutex::new(stratum::JobHeaders::default()));
    let effective_shuffle = gpu::effective_subgroup_shuffle_for_device(opts.subgroup_mode.load(Ordering::SeqCst), &vk.info, opts.local);
    let timeouts = stratum::SessionTimeouts::default();

    let http_state = Arc::new(Mutex::new(hartii_kawpow::status::HttpState {
        version: env!("CARGO_PKG_VERSION"),
        pool: pools[0].clone(),
        connected: false,
        mining_paused: true,
        miner_alive: true,
        last_job_at: None,
        last_miner_tick: Some(Instant::now()),
        status_secs: opts.status_secs,
        job_timeout_s: timeouts.job_silence.as_secs(),
        failovers: 0,
        accepted: 0,
        rejected: 0,
        shares_stale: 0,
        dups_dropped: 0,
        subgroup_shuffle: effective_shuffle,
        status: miner::Status::default(),
    }));
    let hs_hb = http_state.clone();
    opts.on_heartbeat = Some(Arc::new(move || {
        if let Ok(mut g) = hs_hb.lock() {
            g.last_miner_tick = Some(Instant::now());
        }
    }));
    if let Some(hp) = a.num_or_die::<u16>("http-port") {
        if hp == 0 {
            die("--http-port must be in 1..65535");
        }
        if let Err(e) = hartii_kawpow::status::spawn(hp, http_state.clone()) {
            die(&e);
        }
        pr(&Event::Log(format!("http API listening on http://127.0.0.1:{} (/status, /metrics, /health)", hp)));
    }

    let dedup = Arc::new(Mutex::new(stratum::ShareDedup::default()));
    let sg_mode = opts.subgroup_mode.clone();
    let vk_ref = vk.clone();
    let local = opts.local;
    let (sh, st, pr2, hd, hs, dd) = (shared.clone(), stop.clone(), pr.clone(), headers.clone(), http_state.clone(), dedup.clone());
    let miner_thread = std::thread::spawn(move || {
        let _guard = MinerStopGuard { stop: st.clone(), http_state: hs.clone() };
        let r = miner::run(vk, opts, job_rx, &mut |e| {
            pr2(&e);
            if matches!(e, Event::Status(_) | Event::Error(_) | Event::Kernel { .. } | Event::Log(_)) {
                let shuffle_now = gpu::effective_subgroup_shuffle_for_device(sg_mode.load(Ordering::SeqCst), &vk_ref.info, local);
                if let Ok(mut g) = hs.lock() {
                    g.subgroup_shuffle = shuffle_now;
                }
            }
            if let Event::Status(s) = &e {
                sh.latest_hashrate_hs.store(s.hashrate.max(0.0) as u64, Ordering::Relaxed);
                if let Ok(mut g) = hs.lock() {
                    g.status = s.clone();
                    g.last_miner_tick = Some(Instant::now());
                    g.accepted = sh.accepted.load(Ordering::Relaxed);
                    g.rejected = sh.rejected.load(Ordering::Relaxed);
                    g.shares_stale = g.shares_stale.max(s.shares_stale);
                }
            }
            if let Event::Share(s) = &e {
                if let Some(reason) = miner::should_drop_share(sh.pause_mining.load(Ordering::SeqCst), sh.session_gen(), s) {
                    if let Ok(mut g) = hs.lock() {
                        g.shares_stale += 1;
                    }
                    pr2(&Event::Log(format!(
                        "share dropped ({}): job {} nonce 0x{:016x} (gen {})",
                        reason,
                        sanitize_terminal(&s.job_id),
                        s.nonce,
                        s.session_gen
                    )));
                    return;
                }
                if !dd.lock().unwrap().check_and_insert(&s.job_id, s.nonce, 4096) {
                    if let Ok(mut g) = hs.lock() { g.dups_dropped += 1; }
                    pr2(&Event::Log(format!("duplicate share dropped locally (job {} nonce 0x{:016x})", sanitize_terminal(&s.job_id), s.nonce)));
                    return;
                }
                let hh = hd.lock().unwrap().get(&s.job_id);
                let Some(hh) = hh else {
                    if let Ok(mut g) = hs.lock() {
                        g.shares_stale += 1;
                    }
                    return;
                };
                if !sh.submit_share_if_gen(s.session_gen, &s.job_id, s.nonce, &hh, &s.mix, &pr2)
                    && (sh.pause_mining.load(Ordering::SeqCst) || sh.session_gen() != s.session_gen)
                {
                    if let Ok(mut g) = hs.lock() {
                        g.shares_stale += 1;
                    }
                }
            }
        }, st.clone());
        let failed = r.is_err();
        if let Err(e) = r {
            pr2(&Event::Error(e));
        }
        failed
    });

    pr(&Event::Log(format!(
        "hartii-kawpow {} -> {} ({} pool{}) as {}{}",
        env!("CARGO_PKG_VERSION"),
        sanitize_terminal(&pools[0]),
        pools.len(),
        if pools.len() == 1 { "" } else { "s" },
        sanitize_terminal(&user),
        if dry { " [DRY RUN: nothing is ever submitted]" } else { "" }
    )));
    stratum::run_pool_loop(
        &pools,
        &user,
        &pass,
        is_synth,
        &timeouts,
        &shared,
        &headers,
        &http_state,
        &job_tx,
        &pr,
        &stop,
    );
    drop(job_tx);
    let failed = miner_thread.join().unwrap_or(true);
    pr(&Event::Log(format!("stopped: accepted {} rejected {}", shared.accepted.load(Ordering::Relaxed), shared.rejected.load(Ordering::Relaxed))));
    if failed {
        std::process::exit(1);
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = parse_args_from(&argv).unwrap_or_else(|e| die(&e));
    if a.flag("version") {
        println!("hartii-kawpow {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    // the hartii-hub GPU adapter starts "<exe> -a kawpow -o {pool} -u {user} -p x" without a sub-command: that means mine
    if a.cmd.is_empty() && a.kv.contains_key("pool") {
        a.cmd = "mine".into();
    }
    if a.flag("help") || a.cmd.is_empty() {
        print!("{}", USAGE);
        return;
    }
    match a.cmd.as_str() {
        "info" => cmd_info(&a),
        "bench" => cmd_bench(&a),
        "mine" => cmd_mine(&a),
        "selftest" => {
            let vk = open_vk(&a);
            let local = a.num_or_die::<u32>("local").unwrap_or(128);
            if local == 0 || local % 16 != 0 {
                die("--local must be a positive multiple of 16");
            }
            let subgroup = parse_subgroup_opt(&a);
            let glslc = hartii_kawpow::compile::find_glslc(a.kv.get("glslc").map(|s| s.as_str())).unwrap_or_else(|e| die(&e));
            match hartii_kawpow::selftest::run_with_subgroup(vk, local, glslc, subgroup, &mut |s| println!("{}", s)) {
                Ok(()) => println!("SELFTEST PASS"),
                Err(e) => {
                    println!("SELFTEST FAIL: {}", e);
                    std::process::exit(1)
                }
            }
        }
        _ => {
            print!("{}", USAGE);
            std::process::exit(2)
        }
    }
    let _ = to_hex(&[]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_s(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn cli_hub_template_and_repeated_pools_and_unknown_flag_rejection() {
        let hub = parse_args_from(&vec_s(&["-a", "kawpow", "-o", "stratum+tcp://127.0.0.1:3335", "-u", "0x00112233445566778899aabbccddeeff00112233.gpu1", "-p", "x", "--json"])).unwrap();
        assert!(hub.cmd.is_empty() && hub.kv.contains_key("pool"));
        assert!(hub.flag("json"));

        let multi = parse_args_from(&vec_s(&["mine", "-o", "stratum+tcp://p1:3335", "-o", "stratum+tcp://p2:3336", "-u", "u"])).unwrap();
        let pools = stratum::parse_pools(multi.kv.get("pool").unwrap()).unwrap();
        assert_eq!(pools, vec!["p1:3335", "p2:3336"]);

        assert!(parse_args_from(&vec_s(&["mine", "--dryrun", "--json"])).is_err(), "typo --dryrun must be rejected, not swallow --json");
        let bad_num = parse_args_from(&vec_s(&["info", "--gpu", "1x"])).unwrap();
        assert!(bad_num.num_req::<usize>("gpu").is_err());
    }

    #[test]
    fn version_and_docs_fence() {
        let ver = env!("CARGO_PKG_VERSION");
        assert_eq!(ver, "0.6.0");
        assert!(USAGE.starts_with(&format!("hartii-kawpow {}", ver)));
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let readme = std::fs::read_to_string(root.join("README.md")).unwrap();
        let bench = std::fs::read_to_string(root.join("docs/BENCHMARK.md")).unwrap();
        let integ = std::fs::read_to_string(root.join("docs/INTEGRATION.md")).unwrap();
        assert!(readme.starts_with(&format!("# hartii-kawpow {}", ver)));
        assert!(readme.contains("+stable-x86_64-pc-windows-gnu"));
        assert!(readme.contains("glslc"));
        assert!(!readme.contains("pins the GNU toolchain"));
        assert!(bench.contains("+stable-x86_64-pc-windows-gnu"));
        assert!(bench.contains("glslc"));
        assert!(integ.contains(&format!("hartii-kawpow {}", ver)));
        assert!(!integ.contains("0.1.0"));
    }
}
