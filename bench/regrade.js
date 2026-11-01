// Re-grade the rows of a bench run whose LLM judge failed, then re-summarise it.
//
//   node bench/regrade.js /Volumes/Data/sd-ai-bench/runs/<alias>_discuss_quick
//   node bench/regrade.js --all       # every run directory still marked NEEDS_REGRADE
//
// The Discussion board is graded by a cloud LLM judge. When the judge is unavailable
// (no credits, outage) the local model's answers are still good, so they are kept and
// only the verdicts are redone here — no local model is needed. Uses the same
// per-row helper as evals/regrade.js, which only works on the published leaderboards.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import { findCurrentTest, regradeRow } from "../evals/regradeHelpers.js";
import { judgeFailed, summarizeRun, NEEDS_REGRADE } from "./report.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
process.loadEnvFile(path.join(repoRoot, ".env"));
process.env.SDAI_TEST_MODE = "true";

async function regradeRun(runDir) {
  const resultFile = fs.readdirSync(runDir).find((f) => f.endsWith("_full_results.json"));
  const filePath = path.join(runDir, resultFile);
  const data = JSON.parse(fs.readFileSync(filePath, "utf8"));
  const today = new Date().toISOString().slice(0, 10);

  let regraded = 0;
  for (let i = 0; i < data.results.length; i++) {
    const row = data.results[i];
    if (!judgeFailed(row)) continue;
    const { groups, evaluate } = await import(path.join(repoRoot, "evals/categories", `${row.category}.js`));
    const currentTest = findCurrentTest(groups, row);
    if (!currentTest) continue;
    const { row: updated } = await regradeRow(row, currentTest, evaluate, today);
    data.results[i] = updated;
    regraded++;
  }
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2));

  const stillFailed = data.results.filter(judgeFailed).length;
  console.log(`${path.basename(runDir)}: re-graded ${regraded} rows, ${stillFailed} still without a verdict`);
  if (stillFailed > 0) return;

  const pending = JSON.parse(fs.readFileSync(path.join(runDir, NEEDS_REGRADE), "utf8"));
  fs.rmSync(path.join(runDir, NEEDS_REGRADE));
  summarizeRun(runDir, pending);
}

const targets = process.argv.includes("--all")
  ? fs.readdirSync(path.join(archiveRoot, "runs"))
      .map((d) => path.join(archiveRoot, "runs", d))
      .filter((d) => fs.existsSync(path.join(d, NEEDS_REGRADE)))
  : process.argv.slice(2);

for (const dir of targets) await regradeRun(dir);
