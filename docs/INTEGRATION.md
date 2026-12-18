# Integration with hartii-hub (external GPU miner adapter)

`hartii-hub` (`src/engines/external.mjs`, `GpuMinerEngine`) starts any user-installed KawPoW miner as
`<path> <args>` where the default args template is `-a kawpow -o {pool} -u {user} -p x` with `{pool}` =
`stratum+tcp://127.0.0.1:3335` and `{user}` = `<quai address>.gpu1`. `hartii-kawpow` accepts both that classic template and
structured JSON + localhost HTTP telemetry (`--json --http-port 18082`):

```
rig.gpuMiner.path = C:\path\to\hartii-kawpow.exe
rig.gpuMiner.args = ["-a","kawpow","-o","{pool}","-u","{user}","-p","x"]       # default template works
```

* `--version` prints `hartii-kawpow 0.6.0` (the hub probe reads `\d+\.\d+\.\d+`).
* With no sub-command and `-o` / `--pool` present it means `mine`.
* Multi-pool failover: `-o stratum+tcp://primary:3335,stratum+tcp://backup:3335` (or repeated `-o` flags) strips scheme prefixes on all entries and fails over automatically after 2 consecutive connection or job-silence failures (10 s connect timeout, 15 s write timeout, 20 s first-job deadline, 90 s job-silence watchdog). While disconnected, GPU hashing pauses automatically.
* Periodic `eth_submitHashrate` keepalives (every 60 s) keep `go-quai` (10 m read timeout) and `hartii-miner` (15 m idle timeout) sessions alive on slow GPUs and in `--dry-run` mode without inflating accepted share counts.
* Text mode (default) sanitizes untrusted pool strings against control/ANSI injection and prints lines the hub's `parseGpuMinerLine` understands:
  `0.885 MH/s (avg ...)` (hashrate), `share accepted (job ..) total N`, `share REJECTED (job ..): reason total N`.
* Add `--json` for machine-readable output (one JSON object per line on stdout).
  Add `--dry-run` while testing: the miner never sends `mining.submit`.
* A GPU whose `DEVICE_LOCAL` VRAM heap cannot hold the initial epoch's DAG exits with code 1 and an `error` event; once a live DAG is active, a malformed out-of-range or bad-`seed_hash` notify is rejected without freeing the live DAG.

## Localhost HTTP API (`--http-port PORT`)

Binds `127.0.0.1:<PORT>` only and rejects non-localhost `Host` headers (`403 Forbidden`) against DNS rebinding:
* `GET /status` (also `/api/status`, `/`; query strings stripped): JSON object with `version`, `engine`, `subgroup_shuffle`, `pool`, `connected`, `mining_paused`, `miner_alive`, `healthy`, `health_reason`, `last_job_age_s`, `failovers`, `hashrate_hs`, `steady_hashrate_hs`, `avg_hashrate_hs`, `hashes`, `shares_found`, `shares_stale`, `accepted`, `rejected`, `dups_dropped`, `gpu_invalid`, `dropped_results`, `height`, `period`, `epoch`, `batch`, `uptime_s`, `kernel_stalls`.
* `GET /health`: `200 OK` (`{"healthy":true,"reason":"ok","gpu_invalid":0}`) when connected with a fresh job, live miner heartbeat, and zero `gpu_invalid`; `503 Service Unavailable` (`{"healthy":false,"reason":"...","gpu_invalid":N}`) when disconnected, waiting for work, job-stale, stalled, or `gpu_invalid > 0`.
* `GET /metrics`: Prometheus text format (`0.0.4`), including `shares_total{result="stale"}`, `dropped_results_total`, `height`, `batch`, and `last_job_age_s`.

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
| `status` (every `--status` s, default 10) | `hashrate_hs`, `steady_hashrate_hs`, `avg_hashrate_hs`, `mining_s`, `hashes`, `shares_found`, `shares_stale`, `gpu_invalid`, `dropped_results`, `height`, `period`, `epoch`, `batch`, `uptime_s`, `kernel_stalls` |

Exit code: `0` clean stop (`--duration`), `1` fatal (GPU/VRAM refusal at startup, unrecoverable Vulkan fence/device loss, kernel self-check failure), `2` CLI usage error.

## Dual rig with Monero

The GPU miner and XMRig (CPU, RandomX) are independent processes; the hub supervises both. The GPU lane needs one CPU
core for CPU-side light-DAG validation and Stratum I/O; keep XMRig at `threads - 1` when mining both at once.
