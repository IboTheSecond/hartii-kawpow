//! Next-epoch DAG pre-build with tiny synthetic epochs (120 donor blocks per epoch, 60 MiB DAG growing 4 MiB per epoch).
//! Scenario A (auto, device has room): epoch 5 is mined, the DAG of epoch 6 is built in the background, and the jump to
//! epoch 6 swaps with no rebuild. Scenario B (heap forced too small for two DAGs): only the light cache is pre-built and the
//! boundary does a fast rebuild that reuses it.
use hartii_kawpow::miner::{self, Event, Job, MinerOpts, Synth};
use hartii_kawpow::prebuild::Mode;
use hartii_kawpow::vk::Vk;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Log {
    lines: Vec<String>,
    epochs: Vec<(u64, bool, u128)>,
    shares_by_job: Vec<String>,
    invalid: u64,
    hashrates: Vec<(f64, f64)>, // (seconds, h/s)
    dag_ready: bool,
    kernel_ready: bool,
    cache_ready: bool,
    reuse: bool,
}

fn run_scenario(vk: Arc<Vk>, heap_override: Option<u64>) -> (Log, f64) {
    let t0 = Instant::now();
    let opts = MinerOpts {
        synth: Some(Synth { cache_bytes: 4 << 20, dataset_base: 40 << 20, dataset_step: 4 << 20, epoch_len: 120 }),
        prebuild: Mode::Auto,
        prebuild_window: 0.25,
        prebuild_share: 0.08,
        heap_override,
        status_secs: 2,
        max_seconds: Some(180.0),
        cache_dir: "target/spvcache".into(),
        ..MinerOpts::default()
    };
    let (tx, rx) = channel::<Job>();
    let log = Arc::new(Mutex::new(Log::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hh = [0u8; 32];
    for (i, b) in hh.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(29).wrapping_add(3);
    }
    let mut target = [0u8; 32];
    target[2] = 0x40; // about one candidate per 2^10 hashes
    let mk = move |h: u64| Job { id: format!("h{}", h), header_hash: hh, seed_hash: None, target, height: h, clean: true, en_value: 0, en_bits: 0, session_gen: 0 };
    // epoch 5 = heights 600..719; the pre-build window (last 25 %) starts at 690. Start in the window.
    tx.send(mk(690)).unwrap();
    let (log2, stop2) = (log.clone(), stop.clone());
    let feeder = std::thread::spawn(move || {
        let t = Instant::now();
        let mut sent_boundary = false;
        loop {
            std::thread::sleep(Duration::from_millis(100));
            if stop2.load(Ordering::Relaxed) || t.elapsed() > Duration::from_secs(175) {
                return;
            }
            let (ready, epochs) = {
                let l = log2.lock().unwrap();
                ((l.dag_ready && l.kernel_ready) || (l.cache_ready && !l.lines.iter().any(|x| x.contains("plan Full") || x.contains("plan=Full"))), l.epochs.len())
            };
            if !sent_boundary && ready {
                // let it mine a few seconds with the build finished, then cross the boundary
                std::thread::sleep(Duration::from_millis(1500));
                tx.send(mk(720)).unwrap();
                sent_boundary = true;
            }
            if sent_boundary && epochs >= 2 {
                std::thread::sleep(Duration::from_secs(4));
                stop2.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    let l3 = log.clone();
    miner::run(vk, opts, rx, &mut |e| {
        let mut l = l3.lock().unwrap();
        let t = t0.elapsed().as_secs_f64();
        match &e {
            Event::Epoch { epoch, prebuilt, stall_ms } => l.epochs.push((*epoch, *prebuilt, *stall_ms)),
            Event::Share(s) => l.shares_by_job.push(s.job_id.clone()),
            Event::Error(m) => {
                l.invalid += 1;
                l.lines.push(format!("ERROR {}", m));
            }
            Event::Status(s) => l.hashrates.push((t, s.hashrate)),
            Event::Prebuild { plan, state, .. } => {
                if state.starts_with("dag-ready") {
                    l.dag_ready = true;
                }
                if state.starts_with("kernel-ready") {
                    l.kernel_ready = true;
                }
                if state.starts_with("cache-ready") {
                    l.cache_ready = true;
                    l.lines.push(format!("plan={}", plan));
                }
                if state.contains("reusing the pre-built light cache") {
                    l.reuse = true;
                }
            }
            _ => {}
        }
        l.lines.push(format!("[{:6.1}s] {}", t, e.text()));
    }, stop.clone())
    .expect("miner run");
    stop.store(true, Ordering::Relaxed);
    let _ = feeder.join();
    let l = std::mem::take(&mut *log.lock().unwrap());
    (l, t0.elapsed().as_secs_f64())
}

#[test]
fn prebuild_swap_and_fallback() {
    let vk = match Vk::new(0) {
        Ok(v) => Arc::new(v),
        Err(e) => {
            eprintln!("SKIP: no Vulkan device: {}", e);
            return;
        }
    };
    // A: room for two DAGs -> pre-built, swap without rebuild
    let (a, _) = run_scenario(vk.clone(), None);
    for l in &a.lines {
        if !l.contains("SHARE") {
            eprintln!("A {}", l);
        }
    }
    assert_eq!(a.invalid, 0, "no GPU/CPU mismatch");
    assert!(a.dag_ready, "next DAG must be pre-built in the background");
    assert_eq!(a.epochs.len(), 2, "epoch 5 then 6: {:?}", a.epochs);
    assert_eq!(a.epochs[0], (5, false, a.epochs[0].2));
    assert!(a.epochs[1].1, "epoch 6 must be adopted from the pre-built DAG");
    assert!(a.epochs[1].2 < 1000, "pre-built swap (drain of two in-flight batches, no rebuild) should stall well under 1 s, got {} ms", a.epochs[1].2);
    assert!(a.shares_by_job.iter().any(|j| j == "h720"), "mining continued on epoch 6 and its candidates validated");
    // B: heap too small for two DAGs (60 MiB cur + 64 MiB next + caches + headroom > 100 MiB) -> cache-only + fast rebuild
    let (b, _) = run_scenario(vk, Some(200 << 20));
    for l in &b.lines {
        if !l.contains("SHARE") {
            eprintln!("B {}", l);
        }
    }
    assert_eq!(b.invalid, 0);
    assert!(!b.dag_ready, "must not build a second DAG");
    assert!(b.cache_ready && b.reuse, "light cache pre-built and reused");
    assert_eq!(b.epochs.len(), 2);
    assert!(!b.epochs[1].1, "fallback rebuilds after the boundary");
    assert!(b.shares_by_job.iter().any(|j| j == "h720"));
}
