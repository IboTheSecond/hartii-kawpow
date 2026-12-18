# hartii-kawpow 0.6.0 (BETA)

> **Beta.** Verified bit-exact against `go-quai`'s KawPoW consensus code and 15 real Ravencoin mainnet blocks, with both GPU
> kernel paths (shared-memory and subgroup-shuffle) verified bit-exact against the CPU reference on hardware, and 88/88 shares
> accepted by `hartii-miner`'s KawPoW lane in a local end-to-end test. It has **not** yet mined the full current-epoch DAG
> (5.86 GiB) or found a mainnet workshare on a dedicated discrete GPU. Start with `--dry-run` and report issues.

Native KawPoW GPU miner for Quai's SOAP KawPoW lane (MIT, Rust, **zero crates**, Vulkan compute loaded at run time).
It is the GPU half of "mine Quai and Monero at the same time": it speaks standard KawPoW stratum to
`hartii-miner` (`:3335`) or any `go-quai` KawPoW stratum, and its hash is bit-exact with `go-quai`'s consensus code.

**The idea: kernel generation per period.** KawPoW changes its random program every period (3 donor blocks, about 3 minutes
on Ravencoin). The program (register indices, merge kinds, rotation amounts, math ops) does not depend on the header, so
the miner turns each period's program into straight-line GLSL with every constant folded in (the 32 mix registers become
plain variables), compiles it to SPIR-V with `glslc` (cached atomically on disk with SPIR-V magic validation and bounded
pruning) and builds the compute pipeline on a **background thread** one to two periods ahead. At the period boundary the
mining loop swaps the pipeline handle and runs a fast 1-nonce GPU-vs-CPU known-answer self-check (~28 ms once per period).

## Status (honest)

| Thing | State |
|---|---|
| KawPoW CPU reference (keccak-f800, KISS99, FNV, ethash cache + DAG item, per-period program, full hash) | **verified**: 15 of 15 real Ravencoin mainnet block vectors reproduce `go-quai`'s reference mix hashes (`hash_literal == hash_program`) and, in production display byte order, meet their own on-chain difficulty targets |
| GPU DAG generation (Vulkan compute) | **verified** vs CPU: 32 MiB DAG in 8 chunks (every chunk border), and the **real epoch-622 cache** with 1100 MiB DAG in the 3 x 512 MiB multi-chunk layout |
| GPU search kernel (one-nonce-per-lane, shared-memory & subgroup-shuffle) | **verified** vs CPU on Intel Iris Xe for periods 4001 & 4002: BOTH the shared-memory kernel and the barrier-free `subgroupShuffle` / `subgroupShuffleXor` kernel (Vulkan 1.3 `subgroupSizeControl` `requiredSubgroupSize=16`) match the CPU candidate sets and mix hashes across 32-bit nonce carry and 32-result cap |
| Runtime kernel verification & CPU share gate | every newly compiled period kernel runs a 1-nonce GPU-vs-CPU known-answer check in `mine` mode (falling back to shared-memory if subgroup shuffle ever mismatches), and every GPU share candidate is re-hashed on the CPU before submission (`gpu_invalid` mismatches are never submitted) |
| Stratum failover, keepalive & parser hardening (`v0.5.0`–`v0.6.0`) | **verified**: TCP connect/read/write + job-silence watchdogs trigger multi-pool failover promptly, periodic `eth_submitHashrate` keepalives prevent `go-quai` (10m) / `hartii-miner` (15m) idle drops, 64 KiB line cap + 32-level JSON depth cap, `seed_hash` / height validation before freeing a live DAG, `session_gen` stale-share isolation + header/pending clearing across reconnects, FIFO-capped pending RPC map, strict `extranonce` validation, immediate socket shutdown on write errors, terminal control-char sanitization, GPU pause when disconnected, and real health on `/health` (503 when disconnected, stale, or `gpu_invalid > 0`) |
| Full current-epoch DAG (5.86 GiB) on this machine's Iris Xe | **not run** (only ~4 GiB RAM free on the 16 GiB shared dev host). `DEVICE_LOCAL` VRAM heap sizing, layout selection, and generator are tested |
| Real Quai mainnet workshare found and accepted on RTX / RDNA | **not done yet** (physical discrete GPU benchmark & mainnet proof pending; see `docs/BENCHMARK.md`) |

## Reality check: how much hash does Quai KawPoW need

The live template (Cyprus-1, height 4,669,902, epoch 622) has share target `0x1c9a8 << 200`, i.e. **about 6.15e11 hashes per
workshare**. Time per share = 6.15e11 / hashrate.

| Hashrate | Time per workshare |
|---|---|
| ~1.0-1.7 MH/s (Intel Iris Xe iGPU, synthetic small DAG) | about 4 to 7 days |
| 30 MH/s (mid-range discrete GPU target) | about 5.7 hours |
| 60 MH/s | about 2.8 hours |

So the Iris Xe is a correctness and development device only. A dedicated discrete GPU (>= 8 GiB VRAM) is required for live
KawPoW mining.

DAG size: epoch = donor height / 7500. At height 4,669,902 the epoch is 622: **DAG 5.86 GiB (6000 MiB), cache 93.7 MiB**.
It grows 8 MiB per epoch (about 5.2 days): **6 GB cards cannot mine the current epoch**, 8 GB cards work for about four more
years, 12 GB+ is comfortable. The miner sizes against the GPU's `DEVICE_LOCAL` VRAM heap (ignoring larger host-RAM heaps on
discrete cards) and refuses to start with a clear message when VRAM cannot hold DAG + cache.

## Prerequisites & Build

### Runtime requirements (Windows & Linux)
1. **Vulkan 1.1+ GPU driver** (`vulkan-1.dll` on Windows, `libvulkan.so.1` on Linux — loaded dynamically at run time; Vulkan 1.3 enables `subgroupSizeControl`).
2. **`glslc` shader compiler** at run time (used to compile each period's generated GLSL kernel to SPIR-V):
   * **Windows**: Install the [LunarG Vulkan SDK](https://vulkan.lunarg.com/) (e.g. `C:/VulkanSDK/1.4.363.0/Bin/glslc.exe`). Auto-detected via `--glslc <path>`, `HARTII_GLSLC`, `VULKAN_SDK`, `C:/VulkanSDK/*/Bin`, or `PATH`.
   * **Linux**: Install your distribution's `glslc` / `shaderc` package (or LunarG SDK under `/opt/vulkan-sdk`) plus `libvulkan1` / Vulkan ICD drivers.

### Building from source
`rust-toolchain.toml` selects `stable` without hard-pinning a platform target so Linux and Windows builds stay portable:
* **Windows without Visual Studio C++ Build Tools (MinGW / GNU linker)**:
  ```bash
  rustup toolchain install stable-x86_64-pc-windows-gnu
  cargo +stable-x86_64-pc-windows-gnu build --release --offline
  cargo +stable-x86_64-pc-windows-gnu test --release --offline
  ```
* **Windows with Visual Studio C++ Build Tools (MSVC)** or **Linux**:
  ```bash
  cargo build --release
  cargo test --release
  ```

## Quick Start

```powershell
target\release\hartii-kawpow.exe info
target\release\hartii-kawpow.exe selftest                                    # GPU vs CPU on a 32 MiB synthetic epoch
target\release\hartii-kawpow.exe selftest --subgroup on                      # explicitly verify subgroup-shuffle path
target\release\hartii-kawpow.exe bench --dag-mb 256 --duration 20 --bits 24  # steady-state MH/s (setup time excluded)
target\release\hartii-kawpow.exe mine --pool stratum+tcp://127.0.0.1:3335,stratum+tcp://backup.pool:3335 --user <quai-address>.gpu1 --http-port 18082 --dry-run
```

`--dry-run` connects, mines, CPU-validates shares, and sends `eth_submitHashrate` keepalives so the pool does not drop idle
connections, while **never** sending `mining.submit`. `bench` is 100% offline and measures `--duration` seconds of active
steady-state GPU hashing after CPU cache build, GPU DAG build, and initial shader compilation complete.

## Operator Interfaces

* **Multi-pool failover**: Pass comma-separated URLs (`--pool stratum+tcp://primary:3335,stratum+tcp://backup:3335`) or repeat `-o`. Scheme prefixes (`stratum+tcp://`, `stratum://`, `tcp://`) are stripped on every entry. A 10 s TCP connect timeout, 15 s write timeout, 20 s initial-work deadline, and 90 s job-silence watchdog detect hung/silent pools and fail over after 2 consecutive failed attempts. While disconnected, GPU hashing pauses automatically instead of burning power on dead jobs.
* **Localhost HTTP API (`--http-port PORT`, bound to `127.0.0.1` with DNS-rebinding `Host` guard)**:
  * `GET /status` (or `/api/status`, `/`): JSON snapshot with `connected`, `mining_paused`, `miner_alive`, `healthy`, `health_reason`, `last_job_age_s`, `failovers`, `hashrate_hs`, `steady_hashrate_hs`, `avg_hashrate_hs`, share counters, epoch/period, and kernel stalls.
  * `GET /health`: `200 OK` (`{"healthy":true,"reason":"ok"}`) when connected with fresh pool work and an active miner loop; `503 Service Unavailable` with JSON reason when disconnected, waiting for jobs, stale, or stalled.
  * `GET /metrics`: Prometheus gauges and counters (`hartii_kawpow_hashrate_hs`, `hartii_kawpow_steady_hashrate_hs`, `hartii_kawpow_pool_connected`, `hartii_kawpow_healthy`, `hartii_kawpow_shares_total`, etc.).

## Design in one page

* `keccak.rs`, `ethash.rs`, `kawpow.rs`: CPU reference ported from `go-quai` `consensus/kawpow` plus a header-independent `Program` IR shared by the CPU interpreter and GLSL generator.
* `glsl.rs`: generates per-period search shaders and per-epoch DAG shaders with Granlund-Montgomery `FastMod` division-free modulo and unrolled Keccak. Each invocation owns one nonce (`hashes_per_group = local_size`), runs the initial `keccak_f800` once, cooperates across its 16-lane team for `h = 0..15` over the 64-loop ProgPoW mix (using `subgroupShuffle` / `subgroupShuffleXor` with exact 16 KiB LDS and 1 barrier on subgroup GPUs, or shared memory otherwise), and runs the final `keccak_f800` once with all lanes active. DAG storage adapts chunk sizes (`512 MiB`, `1 GiB`, or `2 GiB`) to device limits.
* `vk.rs`, `gpu.rs`, `compile.rs`: runtime Vulkan loader (`LoadLibraryW` / `dlopen`), Vulkan 1.3 `subgroupSizeControl` (`requiredSubgroupSize = 16` + `REQUIRE_FULL_SUBGROUPS` on Intel Xe), `DEVICE_LOCAL` VRAM heap selection, `maxComputeWorkGroupCount[0]` dispatch clamping, bounded 15 s fence waits, RAII `Drop` cleanup, and atomic stdin/stdout `glslc` SPIR-V caching with bounded file pruning.
* `miner.rs`, `prebuild.rs`, `stratum.rs`, `status.rs`: background kernel prefetching overlapped with DAG build, per-period 1-nonce GPU-vs-CPU KAT, `--prebuild auto|on|off` background next-epoch DAG pre-building, CPU light-DAG share validation, hardened Stratum client, and localhost telemetry.

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for the `hartii-hub` adapter contract and JSON event schema, and [docs/BENCHMARK.md](docs/BENCHMARK.md) for the reproducible RTX/RDNA benchmark protocol vs T-Rex / lolMiner.
