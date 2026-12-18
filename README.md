# hartii-kawpow 0.4.0 (BETA)

> **Beta.** Verified bit-exact against go-quai's KawPoW and real Ravencoin blocks, and 88/88 shares accepted by
> `hartii-miner`'s KawPoW lane in a local end-to-end test. It has **not** yet mined the full current-epoch DAG
> (5.86 GiB) or found a share on a real dedicated GPU; tuning for NVIDIA/AMD is not done. Use at your own risk,
> start with a dry run, and report issues.

Native KawPoW GPU miner for Quai's SOAP KawPoW lane (MIT, Rust, **zero crates**, Vulkan compute loaded at run time).
It is the GPU half of "mine Quai and Monero at the same time": it speaks standard KawPoW stratum to
`hartii-miner` (`:3335`) or any go-quai KawPoW stratum, and its hash is bit-exact with go-quai's consensus code.

**The idea: kernel generation per period.** KawPoW changes its random program every period (3 donor blocks, about 3 minutes
on Ravencoin). The program (register indices, merge kinds, rotation amounts, math ops) does not depend on the header, so
the miner turns each period's program into straight-line GLSL with every constant folded in (the 32 mix registers become
plain variables), compiles it to SPIR-V with `glslc` (spawned, absolute path, cached on disk) and builds the compute
pipeline on a **background thread** one to two periods ahead. At the period boundary the mining loop only swaps a pipeline
handle: measured swap stall 0 ms with periods of 8 s or more (compile takes about 1 to 3 s against a real period of about 180 s; one 0.9 s stall was seen only when periods were forced to 5 s in a stress test).

## Status (honest)

| Thing | State |
|---|---|
| KawPoW CPU reference (keccak-f800, KISS99, FNV, ethash cache + DAG item, per-period program, full hash) | **verified**: 15 of 15 real Ravencoin mainnet blocks reproduce the published mix hash and meet their own on-chain target |
| GPU DAG generation (Vulkan compute) | **verified** vs CPU: 32 MiB DAG in 8 chunks (every chunk border), and the **real epoch-622 cache** with 1100 MiB DAG in the production 3 x 512 MiB layout |
| GPU search kernel, per-period generated | **verified** vs CPU for periods 4001, 4002 (synthetic) and on the real cache: exact candidate set and mix hashes, 32-bit nonce carry, result cap |
| Every nonce the GPU reports | re-computed on the CPU (light mode) before it is reported; mismatches are counted (`gpu_invalid`) and never submitted |
| Stratum client + `mine` | **verified end to end** against the real `hartii-miner-oss` KawPoW server code with a real `quai_getBlockTemplate` answer: 88 shares found, 88 accepted, 0 rejected |
| Full current-epoch DAG (5.86 GiB) on this machine's Iris Xe | **not run** (only about 4 GiB of RAM was free on the 16 GiB test machine; the DAG is shared system memory). The size check, 12-chunk layout and generator are exercised by tests; extrapolated DAG build time about 8 minutes |
| Real Quai mainnet workshare found and accepted | **not done, and not possible on this GPU** (see "Reality check") |
| Next-epoch DAG pre-build (`--prebuild auto|on|off`) | **implemented and tested on synthetic small epochs** (see below); not exercised with the real 5.86 GiB DAG |
| LDS / subgroup / ALU specialisation (`v0.4.0`) | **implemented & SPIR-V verified**: `subgroupShuffleXor` convergent reduction (exact `16,384 B` LDS, 1 barrier/kernel), Granlund-Montgomery fast `umulExtended` modulo, unrolled Keccak, adaptive `2 GiB` DAG chunks (physical RTX/RDNA MH/s measurement pending) |

## Reality check: how much hash does Quai KawPoW need

The live template (Cyprus-1, height 4,669,902, epoch 622) has share target `0x1c9a8 << 200`, i.e. **about 6.15e11 hashes per
workshare**. Time per share = 6.15e11 / hashrate.

| Hashrate | Time per workshare |
|---|---|
| 1.4 MH/s (this Intel Iris Xe, small synthetic DAG) | about 5 days |
| 30 MH/s (a mid RTX card, optimized miners reach this on Ravencoin) | about 5.7 hours |
| 60 MH/s | about 2.8 hours |

So the Iris Xe is a correctness and development device only, as expected. A real RTX card is what makes the lane pay, and
this Vulkan kernel (not yet hand-tuned) should be expected to land below optimized CUDA miners until tuned on real hardware.

DAG size: epoch = donor height / 7500. At height 4,669,902 the epoch is 622: **DAG 5.86 GiB (6000 MiB), cache 93.7 MiB**.
It grows 8 MiB per epoch (about 5.2 days): 6.41 GiB in a year, 6.95 GiB in two, 8 GiB around height 6.7 M. So a **6 GB card
is already unusable (6000 MiB DAG + 94 MiB cache + driver overhead)**, 8 GB cards work for about four more years, 12 GB+ is
comfortable. The miner refuses to start with a clear message when the largest memory heap cannot hold DAG + cache.

## Build and run (Windows, no installs)

```
cargo build --release --offline           # std only; rust-toolchain.toml pins the GNU toolchain (gcc present)
target\release\hartii-kawpow.exe info
target\release\hartii-kawpow.exe selftest          # GPU vs CPU on a tiny synthetic epoch, about 10 s
target\release\hartii-kawpow.exe bench --dag-mb 256 --duration 20 --bits 24
target\release\hartii-kawpow.exe mine --pool 127.0.0.1:3335 --user <quai address>.gpu1 --dry-run
cargo test --release --offline                      # 7 tests, about 45 s, includes the GPU test (skips without Vulkan)
```

`glslc` is found via `--glslc`, `HARTII_GLSLC`, `VULKAN_SDK`, then `C:/VulkanSDK/*/Bin`. The Vulkan loader `vulkan-1.dll`
is opened with `LoadLibraryW` (no import library, no SDK environment variables needed at run time).

`--dry-run` connects, mines and CPU-validates, but never sends `mining.submit`. `bench` is fully offline. Nothing in this
repo signs or moves funds; the user string is only the pool login.

## Design in one page

* `keccak.rs`, `ethash.rs`, `kawpow.rs`: CPU reference, a straight port of go-quai `consensus/kawpow` plus a `Program`
  form (the per-period step list) that the generator and the CPU interpreter share. Tests prove both forms agree.
* `glsl.rs`: generates the search shader per period and the DAG shader per epoch. Search kernel: 16 invocations per hash
  (the 16 KawPoW lanes), 32 mix registers as variables, the 16 KiB `cDag` in shared memory, the lane that owns each loop
  publishes `mix[0]` through shared memory (double-buffered, one barrier per loop), every lane fetches its 16 B slice of
  the 256 B DAG row, fnv reduction in shared memory, lane 0 runs the final keccak-f800 and compares the top 64 bits of the
  digest to the target (the CPU re-checks all 256 bits).
* DAG is split in 512 MiB chunk buffers (Intel allows only 1 GiB per storage buffer) and addressed with a generated `switch`.
* `gpu.rs`: Vulkan device, staging upload, adaptive-slice DAG build (each submit kept near 100 ms, well under the Windows
  2 s GPU watchdog), two result slots (double-buffered readback: one dispatch runs while the other is read and refilled),
  batch size self-tuned to about 120 ms per dispatch.
* `miner.rs`: epoch change (DAG rebuild), background `Kernels` compiler thread with prefetch of the next two periods,
  nonce ranges (stratum extranonce is the top byte of the 64-bit nonce), CPU validation, status events.
* `stratum.rs`: standard KawPoW stratum; submit is `[worker, job, "0x<nonce16>", "0x<header>", "0x<mix>"]`, mix = the 8 result
  words little-endian, exactly what go-quai's stratum verifies.

Byte-order facts verified against real chain data (they are easy to get wrong): the KawPoW input hash is the donor
`sha256d` in **display order** (what `mining.notify` carries); the digest is compared **big-endian** to the target.

## Epoch rollover: pre-build

Every 7500 donor blocks (about 5.2 days) the DAG changes. Without help the miner would stop for the whole DAG build
(about 8 minutes on an Iris Xe class GPU, 10 to 30 s on a desktop card). With `--prebuild auto` (default):

* In the last 10% of the epoch (`--prebuild-window 0.10`, the last 750 donor blocks, about 12 h) the miner builds the next
  epoch's 94 MiB light cache on a CPU thread. This is always done (cheap) unless `--prebuild off`.
* **If the device can hold two DAGs** (current DAG + next DAG + both caches + 768 MiB headroom fit in the largest memory heap)
  the next DAG is also built on the GPU in the background, as small dispatches (about 10 to 30 ms) paced to use about 8% of
  GPU time (`--prebuild-share 0.08`), interleaved with mining. Then the first kernels of the new epoch are compiled ahead.
  At the boundary the miner drains the two in-flight batches, adopts the new DAG and kernels and frees the old DAG: no rebuild, a pause of one batch drain (measured 0.4 s on the Iris Xe in the synthetic test, 0 hashes lost to a rebuild). In the synthetic test the hashrate during the build stayed at 1.64 to 1.77 MH/s against 1.70 before it (no measurable drop; GPU time of the build is measured with timestamp queries, about 2% of wall time at the 8% setting).
* **If it cannot** (today: the current DAG is 5.86 GiB, so two need about 12.6 GiB: only 16 GiB+ cards qualify; a 12 GiB card
  and this 8 GiB machine do not) it falls back to a rebuild right after the boundary that reuses the pre-built cache: expected
  gap = GPU DAG build time only (about 8 minutes on an Iris Xe, 10 to 30 s on a desktop card), no 8 s CPU phase.
* `--prebuild on` always tries to allocate the second DAG (an allocation failure falls back as above); `off` disables both.
* JSON events: `prebuild` (`started`, `cache-ready`, `dag-ready`, `fallback`) and `epoch` (`prebuilt`, `stall_ms`).

See `docs/INTEGRATION.md` for the hartii-hub adapter and the JSON line format, and [docs/BENCHMARK.md](docs/BENCHMARK.md) for the reproducible RTX/RDNA benchmark protocol vs T-Rex / lolMiner.
