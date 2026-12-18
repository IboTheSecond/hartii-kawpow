# Changelog

All notable changes to `hartii-kawpow` are documented in this file.
No physical discrete GPU (RTX/RDNA) full-epoch benchmarks or mainnet workshares are claimed yet.

## 0.6.0 (BETA)

### Fixed & Hardened
- **Stratum session isolation & leak fixes (`src/stratum.rs`, `src/miner.rs`, `src/main.rs`)**:
  - Added `session_gen: AtomicU64` on `ClientShared` (exposed via `ClientShared::session_gen(&self)`) and bumped on every session start and disconnect via a `SessionGuard`, clearing `JobHeaders` and `pending` requests on both connect and disconnect.
  - Stamped `session_gen` onto `Job` and `ShareEv`; dropped shares before deduplication and submission in `main.rs` when `pause_mining`, `s.session_gen != current_gen`, or `s.stale` (with an atomic re-check under the writer lock in `submit_share_if_gen`).
  - Added `try_parse_extranonce` and warned/ignored malformed `extranonce` values in `mining.subscribe` and `mining.set_extranonce` instead of silently resetting to `(0, 0)`.
  - Replaced unbounded `HashMap` in `ClientShared.pending` with FIFO-capped `PendingMap` (`MAX_PENDING_REQS = 256`) so dropped `eth_submitHashrate` replies cannot leak memory.
  - Shut down the TCP socket and cleared `writer` on write errors in `submit_share` and keepalive writes so `run_session` wakes immediately instead of waiting for timeouts.
- **Subgroup fallback propagation & Vulkan safety (`src/miner.rs`, `src/gpu.rs`)**:
  - Replaced `subgroup_override: Option<bool>` with shared `Arc<AtomicU8>` (`SUBGROUP_AUTO=0`, `SUBGROUP_OFF=1`, `SUBGROUP_ON=2`) so KAT fallback propagates immediately to the background compiler thread, `Pre`, and `HttpState.subgroup_shuffle`.
  - Purged stale prefetched subgroup-shuffle kernels on fallback (while keeping any in-flight pipeline alive until idle) and re-verified against `f.effective_subgroup_shuffle()` before inserting compiled kernels in the background thread.
  - Released `ready.lock()` before running `verify_kernel_kat` and `Engine::submit`.
  - Checked `max_compute_shared` before building the shared-memory fallback kernel.
  - Shut down `Pre::kernels` before freeing/dropping `Pre::engine` on `dag_step` errors to prevent use-after-free on `pipe_layout`.
  - Tracked `gpu_hung: bool` on `Engine` when fence waits time out (or report device lost) so `Engine::free_dag` and `Engine::drop` skip unbounded `vkDeviceWaitIdle` after TDR.
  - Requested `requiredSubgroupSize = 16` whenever `subgroup_size < 16` (not only Intel `0x8086`) with `subgroupSizeControl` supporting `16`, and gated auto `subgroup_shuffle` on `local % vk.info.subgroup_size == 0`.
- **GLSL register pressure cleanup (`src/glsl.rs`)**:
  - Recomputed `gid`, `nlo`, and `nhi` inside the rare candidate-hit branch instead of keeping them live across the 16x64 hot loop.
  - Removed unused `ROWS_MOD` constant from `search_shader`.
- **Telemetry & HTTP API (`src/status.rs`, `src/miner.rs`, `src/main.rs`)**:
  - Tracked `shares_stale` in `Status` and `HttpState` (JSON + Prometheus) and updated `HttpState.accepted` / `HttpState.rejected` immediately when pool share replies arrive (not only every 10 s).
  - Stripped `?query` strings before HTTP route matching so `/status?x=1`, `/metrics?...`, `/health?...`, etc. route cleanly.
  - Added Prometheus metrics: `hartii_kawpow_shares_total{result="stale"}`, `hartii_kawpow_dropped_results_total`, `hartii_kawpow_height`, `hartii_kawpow_batch`, and `hartii_kawpow_last_job_age_s`.
  - Surfaced `gpu_invalid > 0` in `/health` (HTTP `503` with `{"healthy":false,"reason":"gpu_invalid","gpu_invalid":N}`).

### Tests
- Added unit tests covering `session_gen` rollover/header+pending clearing, stale share filtering, `extranonce` validation, `PendingMap` FIFO cap, subgroup `req16`/alignment gating and shared-memory calculation, HTTP `?query` stripping, `gpu_invalid` `/health` 503, new Prometheus gauges/counters, and GLSL `nlo`/`nhi` scoping + `ROWS_MOD` removal.

## 0.5.0 (BETA)

- Hardened Stratum failover (10 s connect, 15 s write, 20 s first-job, 90 s job-silence watchdogs), periodic `eth_submitHashrate` keepalives, 64 KiB line cap, 32-level JSON depth cap, `seed_hash`/height validation before freeing a live DAG, terminal control-char sanitization, and automatic GPU pause while disconnected.
- Added runtime 1-nonce GPU-vs-CPU known-answer self-check per period kernel, Vulkan 1.3 `subgroupSizeControl` subgroup-shuffle search path (verified on Intel Iris Xe), `DEVICE_LOCAL` VRAM heap sizing, bounded 15 s fence waits, steady-state bench timing, and localhost HTTP `/status`, `/health`, `/metrics`.
