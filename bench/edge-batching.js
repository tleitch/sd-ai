// Edge batching experiment: energy per generated token on this Mac at 1, 2, 4, 8, 16
// concurrent streams, to see how far batching moves the edge-vs-data-centre break-even
// (private-notes/edge-vs-datacentre-energy.md, section 7).
//
//   node bench/edge-batching.js --profile qwen35-397b-q6kxl [--levels 1,2,4,8,16] [--minutes 10]
//
// For each level it restarts llama-server with that many parallel slots, keeps every slot
// busy for --minutes with fixed-length generations, waits for in-flight requests, and records
// tokens and wall time. Energy comes from the powermetrics log ($BENCH_ARCHIVE/power.log,
// started by hand with sudo), integrated over each level's window. An idle window with the
// model loaded is recorded first. Results go to $BENCH_ARCHIVE/edge-batching/<alias>.json.

import fs from "fs";
import http from "http";
import path from "path";
import { fileURLToPath } from "url";
import yargs from "yargs";
import { hideBin } from "yargs/helpers";

import { startServer, stopServer } from "./server.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
const powerLog = path.join(archiveRoot, "power.log");

const argv = yargs(hideBin(process.argv))
  .option("profile", { type: "string", demandOption: true })
  .option("levels", { type: "string", default: "1,2,4,8,16" })
  .option("minutes", { type: "number", default: 10, description: "load time per level" })
  .option("idle-minutes", { type: "number", default: 5 })
  .option("prompt-tokens", { type: "number", default: 2000, description: "approximate prompt length" })
  .option("gen-tokens", { type: "number", default: 1024, description: "tokens generated per request" })
  .option("slot-context", { type: "number", default: 4096 })
  .option("power-wait-minutes", { type: "number", default: 30, description: "how long to wait for a live power log before giving up" })
  .help().argv;

const profile = JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/profiles", `${argv.profile}.json`), "utf8"));
if (profile.backend !== "llamacpp") throw new Error("edge-batching needs a llama.cpp profile (parallel slots)");
const levels = argv.levels.split(",").map(Number);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// A system-dynamics flavoured prompt of roughly the requested length. A unique header per
// request keeps llama.cpp from reusing a cached prefix, as distinct users would.
const PARAGRAPH =
  "A stock accumulates the difference between its inflow and its outflow over time. " +
  "In an inventory system, production raises inventory and shipments lower it; a manager " +
  "adjusts production toward a desired inventory with a delay, which can cause oscillation. ";
function makePrompt(id) {
  const words = Math.round(argv.promptTokens * 0.75);
  let body = "";
  while (body.split(" ").length < words) body += PARAGRAPH;
  return `Request ${id} (${Math.random().toString(36).slice(2)}).\n${body}\nExplain the feedback structure above and propose a stock-and-flow model:`;
}

function powerSamples() {
  if (!fs.existsSync(powerLog)) return [];
  const out = [];
  let t = null;
  for (const line of fs.readFileSync(powerLog, "utf8").split("\n")) {
    const h = line.match(/Sampled system activity \((.+?)\)/);
    if (h) t = new Date(h[1].replace(/ ([+-]\d{4})$/, " GMT$1"));
    const p = line.match(/Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW/);
    if (p && t) out.push({ t: t.getTime(), w: Number(p[1]) / 1000 });
  }
  return out;
}

// Each powermetrics sample is the average over the 30 s ending at its timestamp.
async function energy(start, end) {
  await sleep(40000); // let the sample covering `end` land in the log
  const s = powerSamples().filter((x) => x.t > start + 15000 && x.t <= end + 15000);
  if (s.length === 0) return { samples: 0 };
  const meanW = s.reduce((a, x) => a + x.w, 0) / s.length;
  return { samples: s.length, meanW, joules: meanW * (end - start) / 1000 };
}

// Plain http rather than fetch: undici's fetch gives up after 300 s without response headers,
// and a non-streaming completion only sends headers when it finishes. At high slot counts a
// slow model can take longer than that, and the cancelled requests ruin the level.
function postJSON(url, body) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const data = JSON.stringify(body);
    const req = http.request(
      {
        hostname: u.hostname,
        port: u.port,
        path: u.pathname,
        method: "POST",
        headers: { "content-type": "application/json", "content-length": Buffer.byteLength(data) },
      },
      (res) => {
        let buf = "";
        res.setEncoding("utf8");
        res.on("data", (c) => (buf += c));
        res.on("error", reject);
        res.on("end", () => {
          if (res.statusCode < 200 || res.statusCode >= 300) return reject(new Error(`HTTP ${res.statusCode}: ${buf.slice(0, 200)}`));
          try {
            resolve(JSON.parse(buf));
          } catch (e) {
            reject(e);
          }
        });
      }
    );
    req.on("error", reject);
    req.end(data);
  });
}

async function complete(baseURL, id) {
  const j = await postJSON(`${baseURL}/completion`, {
    prompt: makePrompt(id),
    n_predict: argv.genTokens,
    ignore_eos: true,
    temperature: 0.7,
    cache_prompt: false,
  });
  return { prompt: j.timings?.prompt_n ?? 0, gen: j.timings?.predicted_n ?? 0, genMs: j.timings?.predicted_ms ?? 0 };
}

async function runLevel(n) {
  const server = await startServer(
    { ...profile, context: argv.slotContext * n, serverArgs: [...(profile.serverArgs ?? []), "-np", String(n)] },
  );
  const result = { level: n };
  try {
    await complete(server.baseURL, "warmup");
    if (n === levels[0]) {
      const idleStart = Date.now();
      await sleep(argv.idleMinutes * 60000);
      result.idle = await energy(idleStart, Date.now());
      console.log(`idle with model loaded: ${result.idle.meanW?.toFixed(1)} W`);
    }
    const start = Date.now();
    const stopAt = start + argv.minutes * 60000;
    const done = [];
    let next = 0;
    const errors = [];
    await Promise.all(
      Array.from({ length: n }, async () => {
        while (Date.now() < stopAt) {
          try {
            done.push(await complete(server.baseURL, next++));
          } catch (e) {
            errors.push(String(e));
            if (errors.length > 5) return;
            await sleep(5000);
          }
        }
      })
    );
    const end = Date.now();
    const gen = done.reduce((a, r) => a + r.gen, 0);
    const prompt = done.reduce((a, r) => a + r.prompt, 0);
    const perStream = done.map((r) => (r.gen / r.genMs) * 1000).sort((a, b) => a - b);
    Object.assign(result, {
      seconds: (end - start) / 1000,
      requests: done.length,
      errors: errors.slice(0, 5),
      promptTokens: prompt,
      genTokens: gen,
      aggregateTokPerS: gen / ((end - start) / 1000),
      medianStreamTokPerS: perStream[perStream.length >> 1],
      ...(await energy(start, end)),
    });
    if (result.joules) result.joulesPerGenToken = result.joules / gen;
    console.log(
      `np=${n}: ${done.length} requests, ${result.aggregateTokPerS.toFixed(1)} tok/s total, ` +
        `${result.medianStreamTokPerS?.toFixed(1)} tok/s per stream, ${result.meanW?.toFixed(1)} W, ` +
        `${result.joulesPerGenToken?.toFixed(2)} J/token`
    );
  } finally {
    await stopServer(server);
  }
  return result;
}

// Energy is the point of the experiment, so refuse to run without a live power log
// (the first run lost all its energy figures to a stopped logger).
const powerFresh = () => (powerSamples().at(-1)?.t ?? 0) > Date.now() - 120000;
const waitUntil = Date.now() + argv.powerWaitMinutes * 60000;
while (!powerFresh()) {
  if (Date.now() > waitUntil) {
    console.error(`No power sample in ${powerLog} in the last 2 minutes; start powermetrics and re-run.`);
    process.exit(2);
  }
  console.log(`Waiting for a live power log (${powerLog})...`);
  await sleep(30000);
}
const outDir = path.join(archiveRoot, "edge-batching");
fs.mkdirSync(outDir, { recursive: true });
const outFile = path.join(outDir, `${profile.alias}.json`);
const report = { alias: profile.alias, date: new Date().toISOString(), args: { ...argv, _: undefined, $0: undefined }, note: "Chip power (powermetrics CPU+GPU+ANE), not wall power.", levels: [] };
for (const n of levels) {
  report.levels.push(await runLevel(n));
  fs.writeFileSync(outFile, JSON.stringify(report, null, 2));
}
console.log(`Wrote ${outFile}`);
