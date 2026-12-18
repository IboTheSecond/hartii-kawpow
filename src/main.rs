use hartii_kawpow::kawpow::to_hex;
use hartii_kawpow::miner::{self, Event, Job, MinerOpts, Synth};
use hartii_kawpow::stratum::{self, Msg};
use hartii_kawpow::vk::Vk;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const USAGE: &str = "hartii-kawpow 0.4.0 - KawPoW GPU miner for Quai's SOAP KawPoW lane (BETA, Vulkan compute, per-period kernel generation, Granlund-Montgomery constant-divisor pass)

USAGE
  hartii-kawpow info                         list the GPU and its limits
  hartii-kawpow selftest [--local N]         GPU vs CPU reference on a tiny synthetic epoch (DAG + two period kernels)
  hartii-kawpow bench [options]              offline benchmark on a synthetic header (no network)
  hartii-kawpow mine --pool host:port --user <quai address>.<worker> [options]

COMMON OPTIONS
  --gpu N            Vulkan device index (default 0)
  --local N          work-group size, multiple of 16 (default 128)
  --glslc PATH       absolute path of glslc (default: HARTII_GLSLC, VULKAN_SDK, C:/VulkanSDK/*/Bin)
  --cache-dir DIR    SPIR-V cache directory (default ./cache)
  --no-opt           compile kernels with -O0 (faster to build, slower to run)
  --json             machine readable: one JSON object per line on stdout (see docs/INTEGRATION.md)
  --status SEC       status interval (default 10)
  --duration SEC     stop after SEC seconds
  --prebuild M       next-epoch DAG pre-build: auto (default; only if two DAGs fit in device memory), on, off
  --prebuild-window F  last fraction of the epoch in which pre-building starts (default 0.10 = last 750 donor blocks)
  --prebuild-share F   GPU time share of the background build (default 0.08)

BENCH OPTIONS
  --height H         donor height that selects epoch and period (default 4669902, the Quai KawPoW epoch 622 at time of writing)
  --dag-mb M         SYNTHETIC smaller DAG of M MiB (and a 4 MiB cache) instead of the real epoch DAG; results are not comparable
  --bits B           synthetic share target: one candidate per about 2^B hashes (default 20)
  --period-swap SEC  advance the donor height by 3 every SEC seconds to exercise the pipeline swap

MINE OPTIONS
  --pass P           pool password (default x)
  --lock L           LMT lockup preference for hartii-miner / go-quai stratum: 0, 1 (3m), 2 (6m), 3 (12m)
  --floor BPS        optional UnlockDesk auto-sell discount floor in bps (0..3000, appended to stratum password)
  --http-port PORT   optional localhost-only (127.0.0.1) HTTP JSON status server (GET /status)
  --dry-run          connect and mine, validate shares on the CPU, but NEVER send mining.submit
";

#[derive(Default)]
struct Args {
    cmd: String,
    kv: HashMap<String, String>,
    flags: Vec<String>,
}
fn parse_args() -> Args {
    let mut a = Args::default();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let s = &argv[i];
        // hub / kawpowminer style short flags: -o pool, -u user, -p pass, -a algo
        let short = match s.as_str() { "-o" => Some("pool"), "-u" => Some("user"), "-p" => Some("pass"), "-a" => Some("algo"), "--version" | "-V" => Some("version"), _ => None };
        if let Some(k) = short {
            if k == "version" {
                a.flags.push("version".into());
            } else {
                i += 1;
                a.kv.insert(k.to_string(), argv.get(i).cloned().unwrap_or_default());
            }
        } else if let Some(k) = s.strip_prefix("--") {
            if matches!(k, "json" | "dry-run" | "no-opt" | "help") {
                a.flags.push(k.to_string());
            } else {
                i += 1;
                a.kv.insert(k.to_string(), argv.get(i).cloned().unwrap_or_default());
            }
        } else if a.cmd.is_empty() {
            a.cmd = s.clone();
        }
        i += 1;
    }
    a
}
impl Args {
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
    fn num<T: std::str::FromStr>(&self, k: &str) -> Option<T> {
        self.kv.get(k).and_then(|v| v.parse().ok())
    }
}

fn die(msg: &str) -> ! {
    eprintln!("error: {}", msg);
    std::process::exit(2)
}

fn printer(json: bool) -> impl Fn(&Event) + Clone {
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

fn miner_opts(a: &Args) -> MinerOpts {
    let mut o = MinerOpts::default();
    if let Some(l) = a.num::<u32>("local") {
        o.local = l;
    }
    o.opt = !a.flag("no-opt");
    o.glslc = a.kv.get("glslc").cloned();
    if let Some(d) = a.kv.get("cache-dir") {
        o.cache_dir = d.into();
    }
    if let Some(s) = a.num::<u64>("status") {
        o.status_secs = s;
    }
    o.max_seconds = a.num::<f64>("duration");
    if let Some(p) = a.kv.get("prebuild") {
        o.prebuild = hartii_kawpow::prebuild::Mode::parse(p).unwrap_or_else(|| die("--prebuild must be auto, on or off"));
    }
    if let Some(w) = a.num::<f64>("prebuild-window") {
        o.prebuild_window = w;
    }
    if let Some(w) = a.num::<f64>("prebuild-share") {
        o.prebuild_share = w;
    }
    o
}

fn open_vk(a: &Args) -> Arc<Vk> {
    Arc::new(Vk::new(a.num::<usize>("gpu").unwrap_or(0)).unwrap_or_else(|e| die(&e)))
}

fn cmd_info(a: &Args) {
    let vk = open_vk(a);
    let i = &vk.info;
    println!("device: {} (vendor {:#x}, type {}, Vulkan {}.{}, subgroup {} shuffle={})", i.name, i.vendor_id, i.device_type, i.api_version >> 22, (i.api_version >> 12) & 0x3ff, i.subgroup_size, i.subgroup_shuffle);
    println!("maxStorageBufferRange {} B, maxMemoryAllocationSize {} B, shared memory {} B, max work-group {} invocations, push constants {} B", i.max_storage_buffer_range, i.max_alloc_size, i.max_compute_shared, i.max_wg_invocations, i.max_push_constants);
    for (n, h) in i.heaps.iter().enumerate() {
        println!("memory heap {}: {} MiB{}", n, h.size >> 20, if h.flags & 1 != 0 { " (device local)" } else { "" });
    }
    let ep = hartii_kawpow::ethash::epoch_of(4669902);
    println!("KawPoW epoch {} (height 4669902): DAG {:.2} GiB, cache {:.1} MiB", ep, hartii_kawpow::ethash::dataset_size(ep) as f64 / 1073741824.0, hartii_kawpow::ethash::cache_size(ep) as f64 / 1048576.0);
}

fn cmd_bench(a: &Args) {
    let vk = open_vk(a);
    let json = a.flag("json");
    let pr = printer(json);
    let mut opts = miner_opts(a);
    let secs = a.num::<f64>("duration").unwrap_or(30.0);
    opts.max_seconds = Some(secs);
    let height = a.num::<u64>("height").unwrap_or(4669902);
    if let Some(mb) = a.num::<u64>("dag-mb") {
        opts.synth = Some(Synth { cache_bytes: 4 << 20, dataset_base: mb << 20, dataset_step: 0, epoch_len: 7500 });
        pr(&Event::Log(format!("SYNTHETIC DAG {} MiB (not the real epoch): hashrate is only indicative", mb)));
    }
    let bits = a.num::<u32>("bits").unwrap_or(20).min(60);
    // share target = 2^(256-bits): about one candidate per 2^bits hashes
    let mut target = [0u8; 32];
    let bit = 256 - bits as usize;
    target[31 - bit / 8] = 1 << (bit % 8);
    let mut hh = [0u8; 32];
    for (i, b) in hh.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(53).wrapping_add(17);
    }
    let (tx, rx) = channel::<Job>();
    let mk = move |h: u64, n: u64| Job { id: format!("bench{}", n), header_hash: hh, target, height: h, clean: true, en_value: 0, en_bits: 0 };
    tx.send(mk(height, 0)).unwrap();
    let swap = a.num::<f64>("period-swap");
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
    pr(&Event::Log(format!("bench: height {} bits {} for {} s (nothing is sent anywhere)", height, bits, secs)));
    let mut shares = 0u64;
    let mut last_mhs: f64 = 0.0;
    let gpu_name = vk.info.name.clone();
    let mut dag_mb = a.num::<u64>("dag-mb").unwrap_or(0);
    let r = miner::run(vk, opts, rx, &mut |e| {
        match e {
            Event::Share(_) => shares += 1,
            Event::Dag { bytes, .. } => dag_mb = bytes >> 20,
            Event::Status(ref s) => last_mhs = s.avg_hashrate / 1e6,
            _ => {}
        }
        pr(&e);
    }, stop.clone());
    stop.store(true, Ordering::Relaxed);
    let _ = feeder.join();
    match r {
        Ok(()) => pr(&Event::Log(format!(
            "bench summary: gpu=\"{}\" | dag={} MiB | {:.2} MH/s | {} CPU-validated candidates | shares accepted: none yet (offline bench; mainnet proof pending)",
            gpu_name, dag_mb, last_mhs, shares
        ))),
        Err(e) => {
            pr(&Event::Error(e));
            std::process::exit(1)
        }
    }
}

struct Shared {
    writer: Mutex<Option<TcpStream>>,
    next_id: AtomicU64,
    pending: Mutex<HashMap<u64, String>>,
    accepted: AtomicU64,
    rejected: AtomicU64,
    user: String,
    dry_run: bool,
}

fn cmd_mine(a: &Args) {
    let pool = a.kv.get("pool").cloned().unwrap_or_else(|| die("--pool host:port is required"));
    let pool = pool.trim_start_matches("stratum+tcp://").trim_start_matches("tcp://").to_string();
    let user = a.kv.get("user").cloned().unwrap_or_else(|| die("--user <quai address>.<worker> is required"));
    let base_pass = a.kv.get("pass").cloned().unwrap_or_else(|| "x".into());
    let floor_bps = match a.kv.get("floor") {
        Some(v) => Some(v.parse::<u32>().unwrap_or_else(|_| die("--floor must be an integer in 0..3000"))),
        None => None,
    };
    let pass = stratum::build_pass(&base_pass, a.kv.get("lock").map(|s| s.as_str()), floor_bps).unwrap_or_else(|e| die(&e));
    let json = a.flag("json");
    let pr = printer(json);
    let vk = open_vk(a);
    let opts = miner_opts(a);
    let mut opts = opts;
    if let Some(mb) = a.num::<u64>("test-dag-mb") {
        // TEST ONLY: synthetic small DAG so a pool flow can be exercised without the 6 GiB epoch DAG. Mix hashes will NOT verify on a real node.
        opts.synth = Some(Synth { cache_bytes: 4 << 20, dataset_base: mb << 20, dataset_step: 0, epoch_len: 7500 });
        pr(&Event::Log(format!("TEST MODE: synthetic {} MiB DAG, shares are not valid on the real network", mb)));
    }
    let dry = a.flag("dry-run");
    let shared = Arc::new(Shared { writer: Mutex::new(None), next_id: AtomicU64::new(100), pending: Mutex::new(HashMap::new()), accepted: AtomicU64::new(0), rejected: AtomicU64::new(0), user: user.clone(), dry_run: dry });
    let (job_tx, job_rx) = channel::<Job>();
    let stop = Arc::new(AtomicBool::new(false));
    // bounded FIFO ring of recent job header hashes so job #65 never wipes the active job
    let headers: Arc<Mutex<stratum::JobHeaders>> = Arc::new(Mutex::new(stratum::JobHeaders::default()));

    let pools: Vec<String> = pool.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let http_state = Arc::new(Mutex::new(hartii_kawpow::status::HttpState {
        version: env!("CARGO_PKG_VERSION"),
        pool: pools[0].clone(),
        accepted: 0,
        rejected: 0,
        dups_dropped: 0,
        subgroup_shuffle: vk.info.subgroup_shuffle,
        status: miner::Status::default(),
    }));
    if let Some(hp) = a.num::<u16>("http-port") {
        if let Err(e) = hartii_kawpow::status::spawn(hp, http_state.clone()) {
            die(&e);
        }
        pr(&Event::Log(format!("http API listening on http://127.0.0.1:{} (/status, /metrics, /health)", hp)));
    }

    let dedup = Arc::new(Mutex::new(stratum::ShareDedup::default()));
    let (sh, st, pr2, hd, hs, dd) = (shared.clone(), stop.clone(), pr.clone(), headers.clone(), http_state.clone(), dedup.clone());
    let miner_thread = std::thread::spawn(move || {
        let r = miner::run(vk, opts, job_rx, &mut |e| {
            pr2(&e);
            if let Event::Status(s) = &e {
                if let Ok(mut g) = hs.lock() {
                    g.status = s.clone();
                    g.accepted = sh.accepted.load(Ordering::Relaxed);
                    g.rejected = sh.rejected.load(Ordering::Relaxed);
                }
            }
            if let Event::Share(s) = &e {
                if !dd.lock().unwrap().check_and_insert(&s.job_id, s.nonce, 4096) {
                    if let Ok(mut g) = hs.lock() { g.dups_dropped += 1; }
                    pr2(&Event::Log(format!("duplicate share dropped locally (job {} nonce 0x{:016x})", s.job_id, s.nonce)));
                    return;
                }
                if sh.dry_run {
                    pr2(&Event::Log(format!("dry-run: share for job {} NOT submitted", s.job_id)));
                    return;
                }
                let hh = hd.lock().unwrap().get(&s.job_id);
                let Some(hh) = hh else { return };
                let id = sh.next_id.fetch_add(1, Ordering::SeqCst);
                sh.pending.lock().unwrap().insert(id, s.job_id.clone());
                let line = stratum::submit_req(id, &sh.user, &s.job_id, s.nonce, &hh, &s.mix);
                let mut w = sh.writer.lock().unwrap();
                match w.as_mut() {
                    Some(sock) => {
                        if sock.write_all(line.as_bytes()).is_err() {
                            pr2(&Event::Error("submit failed: pool connection lost".into()));
                        }
                    }
                    None => pr2(&Event::Error("share found while disconnected: dropped".into())),
                }
            }
        }, st.clone());
        let failed = r.is_err();
        if let Err(e) = r {
            pr2(&Event::Error(e));
        }
        st.store(true, Ordering::SeqCst);
        failed
    });

    pr(&Event::Log(format!("hartii-kawpow {} -> {} ({} pool{}) as {}{}", env!("CARGO_PKG_VERSION"), pools[0], pools.len(), if pools.len() == 1 { "" } else { "s" }, user, if dry { " [DRY RUN: nothing is ever submitted]" } else { "" })));
    let mut backoff = 2u64;
    let mut pool_idx = 0usize;
    let mut consec_fail = 0u32;
    while !stop.load(Ordering::SeqCst) {
        let active_pool = &pools[pool_idx];
        if let Ok(mut g) = http_state.lock() { g.pool = active_pool.clone(); }
        let session_started = std::time::Instant::now();
        match session(active_pool, &user, &pass, &shared, &headers, &job_tx, &pr, &stop) {
            Ok(()) => { consec_fail = 0; }
            Err(e) => {
                pr(&Event::Error(format!("pool session ({}): {}", active_pool, e)));
                consec_fail += 1;
            }
        }
        *shared.writer.lock().unwrap() = None;
        if session_started.elapsed() >= Duration::from_secs(30) {
            backoff = 2;
            consec_fail = 0;
        }
        if pools.len() > 1 && consec_fail >= 2 {
            pool_idx = (pool_idx + 1) % pools.len();
            consec_fail = 0;
            pr(&Event::Log(format!("pool failover -> {}", pools[pool_idx])));
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
        pr(&Event::Log(format!("reconnecting in {} s", backoff)));
        for _ in 0..backoff * 10 {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        backoff = (backoff * 2).min(30);
    }
    drop(job_tx);
    let failed = miner_thread.join().unwrap_or(true);
    pr(&Event::Log(format!("stopped: accepted {} rejected {}", shared.accepted.load(Ordering::Relaxed), shared.rejected.load(Ordering::Relaxed))));
    if failed {
        std::process::exit(1);
    }
}

#[allow(clippy::too_many_arguments)]
fn session(pool: &str, user: &str, pass: &str, sh: &Arc<Shared>, headers: &Arc<Mutex<stratum::JobHeaders>>, job_tx: &std::sync::mpsc::Sender<Job>, pr: &impl Fn(&Event), stop: &Arc<AtomicBool>) -> Result<(), String> {
    use std::net::ToSocketAddrs;
    let addr = pool.to_socket_addrs().map_err(|e| format!("resolve {}: {}", pool, e))?.next().ok_or("no address")?;
    let sock = TcpStream::connect_timeout(&addr, Duration::from_secs(10)).map_err(|e| format!("connect {}: {}", pool, e))?;
    sock.set_nodelay(true).ok();
    sock.set_read_timeout(Some(Duration::from_secs(300))).ok();
    let mut w = sock.try_clone().map_err(|e| e.to_string())?;
    w.write_all(stratum::subscribe_req(1).as_bytes()).map_err(|e| e.to_string())?;
    w.write_all(stratum::authorize_req(2, user, pass).as_bytes()).map_err(|e| e.to_string())?;
    *sh.writer.lock().unwrap() = Some(sock.try_clone().map_err(|e| e.to_string())?);
    let mut en = (0u64, 0u32);
    let mut target: Option<[u8; 32]> = None;
    let reader = BufReader::new(sock);
    for line in reader.lines() {
        if stop.load(Ordering::SeqCst) {
            return Ok(());
        }
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        match stratum::parse_line(&line) {
            Ok(Msg::Notify { job_id, header_hash, target: t, clean, height, .. }) => {
                if let Some(t) = t {
                    target = Some(t);
                }
                let Some(tg) = target else {
                    pr(&Event::Log("notify before any target: ignored".into()));
                    continue;
                };
                {
                    let mut h = headers.lock().unwrap();
                    h.insert(job_id.clone(), header_hash, 64);
                }
                let _ = job_tx.send(stratum::make_job(job_id, header_hash, tg, height, clean, en));
            }
            Ok(Msg::SetTarget(t)) => target = Some(t),
            Ok(Msg::SetExtranonce(e)) => en = stratum::parse_extranonce(&e),
            Ok(Msg::Response { id, ok, error, result }) => match id {
                1 => {
                    if let Some(arr) = result.as_arr() {
                        if let Some(e) = arr.get(1).and_then(|x| x.as_str()) {
                            en = stratum::parse_extranonce(e);
                            pr(&Event::Log(format!("subscribed, extranonce {} ({} bits)", e, en.1)));
                        }
                    }
                }
                2 => {
                    if ok {
                        pr(&Event::Log("authorized".into()));
                    } else {
                        return Err(format!("authorize refused: {}", error.unwrap_or_default()));
                    }
                }
                _ => {
                    let job = sh.pending.lock().unwrap().remove(&id).unwrap_or_default();
                    if ok {
                        let n = sh.accepted.fetch_add(1, Ordering::Relaxed) + 1;
                        pr(&Event::Log(format!("share accepted (job {}) total {}", job, n)));
                    } else {
                        let n = sh.rejected.fetch_add(1, Ordering::Relaxed) + 1;
                        pr(&Event::Log(format!("share REJECTED (job {}): {} total {}", job, error.unwrap_or_default(), n)));
                    }
                }
            },
            Ok(Msg::Other(m)) => pr(&Event::Log(format!("ignored pool method {}", m))),
            Err(e) => pr(&Event::Log(format!("unparsable pool line ({}): {}", e, line.chars().take(120).collect::<String>()))),
        }
    }
    Err("pool closed the connection".into())
}

fn main() {
    let mut a = parse_args();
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
            let local = a.num::<u32>("local").unwrap_or(128);
            let glslc = hartii_kawpow::compile::find_glslc(a.kv.get("glslc").map(|s| s.as_str())).unwrap_or_else(|e| die(&e));
            match hartii_kawpow::selftest::run(vk, local, glslc, &mut |s| println!("{}", s)) {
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
