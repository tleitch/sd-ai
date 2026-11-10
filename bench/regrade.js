// Grade the LLM-judged rows of bench runs with the local judge, then re-summarise them.
//
//   node bench/regrade.js /Volumes/Data/sd-ai-bench/runs/<alias>_discuss_quick
//   node bench/regrade.js --all       # every run directory marked NEEDS_REGRADE
//
// Sweeps leave Discussion answers ungraded (the judge is not running then); this starts
// the judge (bench/judge.js), grades every judged row that has no verdict from it yet,
// and stops it again. The model under test is not needed. Uses the same per-row helper
// as evals/regrade.js, which only works on the published leaderboards.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import { categoryUsesLlmJudge, findCurrentTest, regradeEligibility, regradeRow } from "../evals/regradeHelpers.js";
import { judge, startJudge, stopJudge } from "./judge.js";
import { judgeFailed, summarizeRun, NEEDS_REGRADE } from "./report.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
process.loadEnvFile(path.join(repoRoot, ".env"));
process.env.SDAI_TEST_MODE = "true";

const categoryPath = (category) => path.join(repoRoot, "evals/categories", `${category}.js`);
const judged = {};
export const usesJudge = (category) => (judged[category] ??= categoryUsesLlmJudge(categoryPath(category)));

// A judged row still to grade: its judge failed, or its verdict is not from this judge.
export const needsJudge = (row) => usesJudge(row.category) && (judgeFailed(row) || row.judge !== judge.name);

// Grade one row with the judge and record which judge it was. Null when the row cannot be
// graded (failed generation, or the test has changed since).
export async function judgeRow(row, today) {
  const { groups, evaluate } = await import(categoryPath(row.category));
  const currentTest = findCurrentTest(groups, row);
  if (!regradeEligibility(row, currentTest).ok) return null;
  const { row: updated } = await regradeRow(row, currentTest, evaluate, today);
  return { ...updated, judge: judge.name };
}

async function regradeRun(runDir) {
  const resultFile = fs.readdirSync(runDir).find((f) => f.endsWith("_full_results.json"));
  const filePath = path.join(runDir, resultFile);
  const data = JSON.parse(fs.readFileSync(filePath, "utf8"));
  const today = new Date().toISOString().slice(0, 10);

  let regraded = 0;
  for (let i = 0; i < data.results.length; i++) {
    if (!needsJudge(data.results[i])) continue;
    const updated = await judgeRow(data.results[i], today);
    if (!updated) continue;
    data.results[i] = updated;
    regraded++;
    // Save as we go: a judge that dies part way loses nothing.
    fs.writeFileSync(filePath, JSON.stringify(data, null, 2));
  }

  const stillFailed = data.results.filter(judgeFailed).length;
  console.log(`${path.basename(runDir)}: graded ${regraded} rows, ${stillFailed} still without a verdict`);
  const marker = path.join(runDir, NEEDS_REGRADE);
  if (stillFailed > 0 || !fs.existsSync(marker)) return;

  const pending = JSON.parse(fs.readFileSync(marker, "utf8"));
  fs.rmSync(marker);
  summarizeRun(runDir, pending);
}

async function main() {
  const targets = process.argv.includes("--all")
    ? fs.readdirSync(path.join(archiveRoot, "runs"))
        .map((d) => path.join(archiveRoot, "runs", d))
        .filter((d) => fs.existsSync(path.join(d, NEEDS_REGRADE)))
    : process.argv.slice(2);
  if (targets.length === 0) return console.log("Nothing to grade.");

  const handle = await startJudge();
  try {
    for (const dir of targets) await regradeRun(dir);
  } finally {
    await stopJudge(handle);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
