// Work through bench/queue.json one entry at a time, unattended.
//
//   node bench/queue.js            # run everything not yet done
//   node bench/queue.js --list     # show the queue and what is done
//
// Each entry is { "profile": "<name>", "tier": "quick", "boards": "cld,discuss",
// "removeAfter": false }. Progress is kept in $BENCH_ARCHIVE/queue-state.json, so the
// queue can be stopped and restarted; an entry that fails stops the queue and is retried
// (resuming its in-progress results) on the next start. To stop after the current
// entry: touch $BENCH_ARCHIVE/STOP

import { spawnSync } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
const stateFile = path.join(archiveRoot, "queue-state.json");
const stopFile = path.join(archiveRoot, "STOP");

const queue = JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/queue.json"), "utf8"));
fs.mkdirSync(archiveRoot, { recursive: true });
const state = fs.existsSync(stateFile) ? JSON.parse(fs.readFileSync(stateFile, "utf8")) : { done: {} };

const keyOf = (e) => `${e.profile}|${e.tier}|${e.boards}`;

if (process.argv.includes("--list")) {
  for (const e of queue) console.log(`${state.done[keyOf(e)] ? `done ${state.done[keyOf(e)]}` : "pending   "}  ${keyOf(e)}`);
  process.exit(0);
}

for (const entry of queue) {
  if (state.done[keyOf(entry)]) continue;
  if (fs.existsSync(stopFile)) {
    fs.rmSync(stopFile);
    console.log("STOP file found — stopping before", keyOf(entry));
    process.exit(0);
  }

  const profilePath = path.join(repoRoot, "bench/profiles", `${entry.profile}.json`);
  console.log(`\n##### ${new Date().toISOString()}  ${keyOf(entry)}`);
  const run = spawnSync(
    process.execPath,
    [path.join(repoRoot, "bench/sweep.js"), "--profile", profilePath, "--tier", entry.tier, "--board", entry.boards],
    { stdio: "inherit" }
  );
  if (run.status !== 0) {
    console.error(`Stopped: ${keyOf(entry)} exited ${run.status}. Fix and re-run node bench/queue.js to resume it.`);
    process.exit(1);
  }

  state.done[keyOf(entry)] = new Date().toISOString().slice(0, 10);
  fs.writeFileSync(stateFile, JSON.stringify(state, null, 2));

  if (entry.removeAfter) {
    spawnSync(process.execPath, [path.join(repoRoot, "bench/intake.js"), "remove", "--profile", profilePath], { stdio: "inherit" });
  }
}
console.log("\nQueue complete.");
