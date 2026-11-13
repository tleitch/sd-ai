// Grade the LLM-judged rows of bench runs with the judge (bench/judge.js), then re-summarise.
//
//   node bench/regrade.js /Volumes/Data/sd-ai-bench/runs/<alias>_discuss_quick
//   node bench/regrade.js --all       # every run directory marked NEEDS_REGRADE
//   node bench/regrade.js --judged    # every run with a judged row not yet graded by this judge
//   node bench/regrade.js --judged --judge gpt-oss-120b-q8        # second judge
//
// The primary judge's verdict is the row's verdict; a verdict it replaces moves to
// row.otherJudges[<judge name>]. A secondary judge only adds row.otherJudges[<its name>],
// so the score never changes and the two judges can be compared row by row.
// The model under test is not needed. Uses the same per-row helper as evals/regrade.js,
// which only works on the published leaderboards.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import { categoryUsesLlmJudge, findCurrentTest, regradeEligibility, regradeRow } from "../evals/regradeHelpers.js";
import { isPrimary, judge, startJudge, stopJudge } from "./judge.js";
import { judgeFailed, resummarize, summarizeRun, NEEDS_REGRADE } from "./report.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
process.loadEnvFile(path.join(repoRoot, ".env"));
process.env.SDAI_TEST_MODE = "true";

const categoryPath = (category) => path.join(repoRoot, "evals/categories", `${category}.js`);
const judged = {};
export const usesJudge = (category) => (judged[category] ??= categoryUsesLlmJudge(categoryPath(category)));

// A judged row still to grade by this judge: as primary, its judge failed or its verdict is
// another judge's; as secondary, it has no verdict from this judge yet.
export const needsJudge = (row) =>
  usesJudge(row.category) &&
  (isPrimary ? judgeFailed(row) || row.judge !== judge.name : !row.otherJudges?.[judge.name]);

const verdictOf = (row) => ({ pass: row.pass, failures: row.failures });

// Merge a fresh grading into the stored row (see the header for which verdict goes where).
function mergeVerdict(row, graded) {
  if (!isPrimary) {
    if (judgeFailed(graded)) return null; // judge failed; retried next time
    return { ...row, otherJudges: { ...row.otherJudges, [judge.name]: verdictOf(graded) } };
  }
  const otherJudges = { ...row.otherJudges };
  if (row.judge && row.judge !== judge.name && !judgeFailed(row)) otherJudges[row.judge] = verdictOf(row);
  delete otherJudges[judge.name];
  return { ...graded, ...(Object.keys(otherJudges).length && { otherJudges }) };
}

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
    const graded = await judgeRow(data.results[i], today);
    const updated = graded && mergeVerdict(data.results[i], graded);
    if (!updated) continue;
    data.results[i] = updated;
    regraded++;
    // Save as we go: a judge that dies part way loses nothing.
    fs.writeFileSync(filePath, JSON.stringify(data, null, 2));
  }

  const stillFailed = data.results.filter(judgeFailed).length;
  console.log(`${path.basename(runDir)}: graded ${regraded} rows, ${stillFailed} still without a verdict`);
  const marker = path.join(runDir, NEEDS_REGRADE);
  if (stillFailed > 0) {
    process.exitCode = 1; // the queue retries on its next pass
    return;
  }
  if (!fs.existsSync(marker)) {
    // A finished run whose verdicts the primary judge just replaced: score it again.
    if (isPrimary && regraded > 0) resummarize(runDir);
    return;
  }

  const pending = JSON.parse(fs.readFileSync(marker, "utf8"));
  fs.rmSync(marker);
  summarizeRun(runDir, pending);
}

async function main() {
  const runDirs = () =>
    fs.readdirSync(path.join(archiveRoot, "runs"))
      .filter((d) => !d.startsWith("_"))
      .map((d) => path.join(archiveRoot, "runs", d));
  const hasUngraded = (d) => {
    const f = fs.readdirSync(d).find((x) => x.endsWith("_full_results.json"));
    return f && JSON.parse(fs.readFileSync(path.join(d, f), "utf8")).results.some(needsJudge);
  };
  const targets = process.argv.includes("--all")
    ? runDirs().filter((d) => fs.existsSync(path.join(d, NEEDS_REGRADE)))
    : process.argv.includes("--judged")
      ? runDirs().filter(hasUngraded)
      : process.argv.slice(2).filter((a, i, all) => a !== "--judge" && all[i - 1] !== "--judge");
  if (targets.length === 0) return console.log("Nothing to grade.");

  const handle = await startJudge();
  try {
    for (const dir of targets) await regradeRun(dir);
  } finally {
    await stopJudge(handle);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
