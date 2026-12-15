// End-to-end: hartii-kawpow against the REAL KawPoW stratum server code of hartii-miner-oss (src/kawpow/server.mjs), fed with a REAL
// quai_getBlockTemplate(rules:["kawpow"]) answer. Nothing leaves this machine: the pool object is never connected to any RPC and
// the miner runs with a synthetic DAG (--test-dag-mb), so its shares could not be valid on the network anyway.
// usage: node tests/e2e/oss-pool.mjs <path to hartii-miner-oss> <path to hartii-kawpow.exe> [seconds]
import { readFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
const [ossDir, exe, secs = '40'] = process.argv.slice(2);
const imp = (p) => import(pathToFileURL(path.join(ossDir, p)).href);
const { KawServer } = await imp('src/kawpow/server.mjs');
const { buildKawJob } = await imp('src/kawpow/jobs.mjs');
const tmpl = JSON.parse(readFileSync(new URL('../fixtures/quai-kawpow-template.json', import.meta.url))).result;
const srv = new KawServer({ host: '127.0.0.1', port: 0 });
const port = await srv.listen();
srv.setJob(buildKawJob({ id: 'e2e1', quai: tmpl }), true);
const events = { candidate: 0 };
srv.on('candidate', () => events.candidate++);
const child = spawn(exe, ['mine', '--pool', `127.0.0.1:${port}`, '--user', '0x00606Ee2fF3A26B20213906a41aa8CAfCB251237.e2e', '--pass', 'd=0.0001', '--json', '--test-dag-mb', '64', '--duration', secs, '--status', '10'], { stdio: ['ignore', 'pipe', 'inherit'] });
let buf = ''; const seen = { share: 0, status: null, job: 0, kernel: 0, errors: [] };
child.stdout.on('data', (d) => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { const l = buf.slice(0, i); buf = buf.slice(i + 1); try { const j = JSON.parse(l); if (j.type === 'share') seen.share++; else if (j.type === 'status') seen.status = j; else if (j.type === 'job') seen.job++; else if (j.type === 'kernel') seen.kernel++; else if (j.type === 'error') seen.errors.push(j.msg); } catch { seen.errors.push('non-JSON line: ' + l.slice(0, 80)); } } });
await new Promise((r) => child.on('exit', r));
await srv.close();
const t = srv.totals;
console.log(JSON.stringify({ port, minerShares: seen.share, poolAccepted: t.accepted, poolRejected: t.rejected, reasons: t.reasons, chainTargetHits: events.candidate, lastStatus: seen.status, jobs: seen.job, errors: seen.errors }, null, 1));
const ok = seen.share > 0 && t.accepted > 0 && t.rejected === 0 && seen.errors.length === 0;
console.log(ok ? 'E2E PASS' : 'E2E FAIL');
process.exit(ok ? 0 : 1);
