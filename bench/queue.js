// Work through bench/queue.json one entry at a time, unattended.
//
//   node bench/queue.js            # run everything not yet done
//   node bench/queue.js --list     # show the queue and what is done
//
// Each entry is { "profile": "<name>", "tier": "quick", "boards": "cld,discuss,sfd",
// "removeAfter": false, "optional": false }, or { "task": "calibrate-judge", "args": ["--all"] } to run a
// bench script. After a model's Discussion or SFD run, its judged answers are graded by the local
// judge (bench/regrade.js) once the model's server is down. Progress is kept in $BENCH_ARCHIVE/queue-state.json, so the
// queue can be stopped and restarted; an entry that fails stops the queue and is retried
// (resuming its in-progress results) on the next start; an "optional" entry that fails
// is skipped for now instead. queue.json is re-read before each entry. To stop after the current
// entry: touch $BENCH_ARCHIVE/STOP

import { spawnSync } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
const stateFile = path.join(archiveRoot, "queue-state.json");
const stopFile = path.join(archiveRoot, "STOP");

// Re-read before every entry, so entries can be added while the queue runs.
const readQueue = () => JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/queue.json"), "utf8"));
const queue = readQueue();
fs.mkdirSync(archiveRoot, { recursive: true });
const state = fs.existsSync(stateFile) ? JSON.parse(fs.readFileSync(stateFile, "utf8")) : { done: {} };

// `run` labels a deliberate re-run of a profile/tier/boards already done (e.g. new settings).
const keyOf = (e) =>
  e.task ? `${e.task}|${(e.args ?? []).join(" ")}` : `${e.profile}|${e.tier}|${e.boards}${e.run ? `|${e.run}` : ""}${e.repeat ? `|${e.repeat}` : ""}${e.variation ? `|${e.variation}` : ""}`;
// Children run the `node` on PATH, not process.execPath: the queue lives for days, and a
// Homebrew upgrade can delete the versioned Cellar binary (or its dylibs) underneath it.
const script = (name, args) => spawnSync("node", [path.join(repoRoot, "bench", `${name}.js`), ...args], { stdio: "inherit" });

if (process.argv.includes("--list")) {
  for (const e of queue) console.log(`${state.done[keyOf(e)] ? `done ${state.done[keyOf(e)]}` : "pending   "}  ${keyOf(e)}`);
  process.exit(0);
}

// Optional entries that failed in this pass; retried on the next start.
const skipped = new Set();
for (;;) {
  const entry = readQueue().find((e) => !state.done[keyOf(e)] && !skipped.has(keyOf(e)));
  if (!entry) break;
  if (fs.existsSync(stopFile)) {
    fs.rmSync(stopFile);
    console.log("STOP file found — stopping before", keyOf(entry));
    process.exit(0);
  }

  const profilePath = path.join(repoRoot, "bench/profiles", `${entry.profile}.json`);
  console.log(`\n##### ${new Date().toISOString()}  ${keyOf(entry)}`);
  const run = entry.task
    ? script(entry.task, entry.args ?? [])
    : script("sweep", [
        "--profile", profilePath, "--tier", entry.tier, "--board", entry.boards,
        ...(entry.variation ? ["--variation", entry.variation] : []),
        ...(entry.seed !== undefined ? ["--seed", String(entry.seed)] : []),
        ...(entry.repeat ? ["--run", entry.repeat] : []),
      ]);
  if (run.status !== 0 && entry.optional) {
    console.error(`Optional entry failed: ${keyOf(entry)} exited ${run.status}; continuing with the rest.`);
    skipped.add(keyOf(entry));
    continue;
  }
  if (run.status !== 0) {
    console.error(`Stopped: ${keyOf(entry)} exited ${run.status}. Fix and re-run node bench/queue.js to resume it.`);
    process.exit(1);
  }

  state.done[keyOf(entry)] = new Date().toISOString().slice(0, 10);
  fs.writeFileSync(stateFile, JSON.stringify(state, null, 2));

  // Grades every run with a row the primary judge has not graded (this run, and any left
  // over from a judge outage or a judge change). A judge failure leaves rows for the next
  // pass; it does not hold up the models behind it.
  const judged = ["discuss", "sfd"].some((b) => entry.boards?.split(",").includes(b));
  if (judged && script("regrade", ["--judged"]).status !== 0) {
    console.error("Grading failed; rows stay ungraded. Retry: node bench/regrade.js --judged");
  }
  if (entry.removeAfter) script("intake", ["remove", "--profile", profilePath]);
}
console.log("\nQueue complete.");
