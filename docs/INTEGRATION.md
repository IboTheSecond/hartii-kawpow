# Integration with hartii-hub (external GPU miner adapter)

`hartii-hub` (`src/engines/external.mjs`, `GpuMinerEngine`) starts any user-installed KawPoW miner as
`<path> <args>` where the default args template is `-a kawpow -o {pool} -u {user} -p x` with `{pool}` =
`stratum+tcp://127.0.0.1:3335` and `{user}` = `<quai address>.gpu1`. hartii-kawpow accepts exactly that, no hub change needed:

```
rig.gpuMiner.path = C:\path\to\hartii-kawpow.exe
rig.gpuMiner.args = ["-a","kawpow","-o","{pool}","-u","{user}","-p","x"]       # default template works
```

* `--version` prints `hartii-kawpow 0.1.0` (the hub probe reads `\d+\.\d+\.\d+`).
* With no sub-command and `-o` present it means `mine`.
* Text mode (default) prints lines the hub's `parseGpuMinerLine` already understands:
  `0.885 MH/s (avg ...)` (hashrate), `share accepted (job ..) total N`, `share REJECTED (job ..): reason total N`.
* Add `--json` for machine readable output (one JSON object per line on stdout). Add the flag in `rig.gpuMiner.args`.
  Add `--dry-run` while testing: the miner then never sends `mining.submit`.
* The pool must be the KawPoW lane of hartii-miner (`:3335`) or a go-quai KawPoW stratum. The miner reconnects with backoff.
* A GPU that cannot hold the epoch's DAG makes the process exit with code 1 and an `error` event; the hub shows it as engine error.

## JSON events (`--json`)

| `type` | Fields |
|---|---|
| `log` / `error` | `msg` |
| `job` | `id`, `height`, `period`, `epoch` |
| `dag` | `epoch`, `bytes`, `chunks`, `seconds`, `cache_seconds` |
| `kernel` | `period`, `compile_ms`, `spv_cached`, `compiled_ahead` |
| `prebuild` | `epoch`, `plan` (`Full` / `CacheOnly`), `state` |
| `epoch` | `epoch`, `prebuilt` (true = adopted without rebuild), `stall_ms` |
| `swap` | `period`, `stall_ms` (0 when the next kernel was compiled ahead) |
| `share` | `job`, `nonce` (`0x` + 16 hex), `mix`, `digest`, `stale` (CPU-validated) |
| `status` (every `--status` s, default 10) | `hashrate_hs`, `avg_hashrate_hs`, `hashes`, `shares_found`, `gpu_invalid`, `dropped_results`, `height`, `period`, `epoch`, `batch`, `uptime_s`, `kernel_stalls` |

Pool answers are logged as `log` lines (`share accepted ...` / `share REJECTED ...`); the hub's parser counts those.
Exit code: 0 clean stop (`--duration`), 1 fatal (GPU, DAG memory, kernel build), 2 usage.

## Dual rig with Monero

The GPU miner and XMRig (CPU, RandomX) are independent processes; the hub supervises both. The GPU lane needs one CPU
core for the CPU-side validation and the stratum thread; keep XMRig at `threads - 1` when mining both at once.

## Notes for operators

* First start of an epoch builds the 94 MiB cache on the CPU (about 8 s) and the DAG on the GPU (about 8 minutes on an
  Iris Xe class GPU, about 10 to 30 s on a desktop card). Epoch change (every 7500 donor blocks, about 5.2 days) is pre-built in the background when the device has room for two DAGs (see README, `--prebuild`); otherwise there is a gap equal to the GPU DAG build time.
* SPIR-V per period is cached in `--cache-dir` (default `./cache`).
