// Score benchmark runs and compare them with each other and with the published cloud
// leaderboard.
//
//   node bench/report.js                 # table of every local run in bench/history.csv
//   node bench/report.js --board cld --cloud   # ...with the cloud leaderboard alongside
//
// A score is the pass rate per category; "overall" is the unweighted mean of the
// category rates, so a large category does not swamp a small one.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import yargs from "yargs";
import { hideBin } from "yargs/helpers";

import { leaderboardResultsPath, readLeaderboardFile } from "../evals/leaderboardFile.js";
import { judge } from "./judge.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const historyFile = path.join(repoRoot, "bench/history.csv");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
// Written by bench/calibrate-judge.js: published cloud rows re-graded by the local judge,
// one file per published leaderboard mode.
export const calibrationPath = (mode) => path.join(archiveRoot, "calibration", `${mode}.json`);
const HISTORY_COLUMNS = ["date", "alias", "board", "tier", "engineConfig", "category", "passed", "total", "minutes"];

// The board names sweep.js uses, mapped to the published leaderboard modes.
export const PUBLISHED_MODE = { cld: "cld", discuss: "discussion", sfd: "sfd" };
// Boards with LLM-judged categories (all of Discussion; two SFD categories).
export const JUDGED_BOARDS = ["discuss", "sfd"];

export function scoreResults(results) {
  const byConfig = {};
  for (const r of results) {
    const cats = (byConfig[r.engineConfigName] ??= {});
    const c = (cats[r.category] ??= { passed: 0, total: 0 });
    c.total += 1;
    if (r.pass) c.passed += 1;
  }
  return byConfig;
}

function overall(categories) {
  const rates = Object.values(categories).map((c) => c.passed / c.total);
  return rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : 0;
}

const pct = (x) => `${Math.round(x * 100)}%`;

function markdownTable(byConfig) {
  const categories = [...new Set(Object.values(byConfig).flatMap((c) => Object.keys(c)))].sort();
  const rows = Object.entries(byConfig)
    .map(([name, cats]) => ({ name, cats, overall: overall(cats) }))
    .sort((a, b) => b.overall - a.overall);
  const lines = [
    `| Engine config | ${categories.join(" | ")} | Overall |`,
    `|---|${categories.map(() => "---").join("|")}|---|`,
    ...rows.map(
      ({ name, cats, overall: o }) =>
        `| ${name} | ${categories.map((c) => (cats[c] ? pct(cats[c].passed / cats[c].total) : "—")).join(" | ")} | **${pct(o)}** |`
    ),
  ];
  return lines.join("\n");
}

// Marker left in a run directory whose LLM judge failed; bench/regrade.js clears it.
export const NEEDS_REGRADE = "NEEDS_REGRADE.json";

// The judge (a cloud model) could not grade this row — say nothing about the local model.
export const judgeFailed = (row) => (row.failures ?? []).some((f) => f.type === "Evaluation error");

// Called by sweep.js when a board finishes: writes summary.md next to the results and
// appends the scores to bench/history.csv, which is small and committed. A run whose
// judge failed is held back from the history until bench/regrade.js has re-graded it.
export function summarizeRun(runDir, { profile, board, tier, minutes }) {
  const resultFiles = fs.readdirSync(runDir).filter((f) => f.endsWith("_full_results.json"));
  if (resultFiles.length === 0) throw new Error(`no _full_results.json in ${runDir}`);
  // File names start with a random id, so pick the newest by time, not by name.
  const mtime = (f) => fs.statSync(path.join(runDir, f)).mtimeMs;
  const latest = resultFiles.sort((a, b) => mtime(a) - mtime(b)).at(-1);
  const { results } = JSON.parse(fs.readFileSync(path.join(runDir, latest), "utf8"));

  const judgeFailures = results.filter(judgeFailed).length;
  if (judgeFailures > 0) {
    fs.writeFileSync(path.join(runDir, NEEDS_REGRADE), JSON.stringify({ profile, board, tier, minutes }, null, 2));
    console.log(`\n${judgeFailures} of ${results.length} rows could not be graded (judge unavailable).`);
    console.log(`Answers are kept; once the judge works: node bench/regrade.js ${runDir}`);
    return;
  }
  const byConfig = scoreResults(results);

  const date = new Date().toISOString().slice(0, 10);
  const summary = [
    `# ${profile.alias} — ${board} (${tier})`,
    "",
    `${date} · ${profile.backend} · ${profile.quant ?? ""} · ctx ${profile.context} · ${Math.round(minutes)} min · ${results.length} tests` +
      (JUDGED_BOARDS.includes(board) ? ` · judge ${judge.name}` : ""),
    "",
    markdownTable(byConfig),
    "",
  ].join("\n");
  fs.writeFileSync(path.join(runDir, "summary.md"), summary);
  console.log("\n" + summary);

  if (!fs.existsSync(historyFile)) fs.writeFileSync(historyFile, HISTORY_COLUMNS.join(",") + "\n");
  const rows = Object.entries(byConfig).flatMap(([config, cats]) =>
    Object.entries(cats).map(([category, c]) =>
      [date, profile.alias, board, tier, config, category, c.passed, c.total, Math.round(minutes)].join(",")
    )
  );
  fs.appendFileSync(historyFile, rows.join("\n") + "\n");
}

function readHistory() {
  if (!fs.existsSync(historyFile)) return [];
  const [header, ...lines] = fs.readFileSync(historyFile, "utf8").trim().split("\n");
  const cols = header.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}

// The published cloud scores. On judged boards, configs the local judge has re-graded use
// its verdicts on the judged rows (other rows are deterministic and kept as published), so
// they share a grader with the local runs; the rest are marked as still carrying the
// upstream cloud judge's verdicts.
function cloudScores(board) {
  const mode = PUBLISHED_MODE[board];
  const { results } = readLeaderboardFile(leaderboardResultsPath(mode));
  if (!JUDGED_BOARDS.includes(board)) return scoreResults(results);

  const file = calibrationPath(mode);
  const calibration = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : null;
  const rejudged = calibration?.judge === judge.name ? calibration.rows : {};
  const regraded = new Set(Object.values(rejudged).map((r) => r.engineConfigName));
  const rowKey = (r) => [r.engineConfigName, r.category, r.group, r.name].join("|");
  return scoreResults(
    results.map((r) =>
      regraded.has(r.engineConfigName)
        ? rejudged[rowKey(r)] ?? r
        : { ...r, engineConfigName: `${r.engineConfigName} (upstream judge)` }
    )
  );
}

async function main() {
  const argv = yargs(hideBin(process.argv))
    .option("board", { alias: "b", type: "string", default: "cld" })
    .option("cloud", { type: "boolean", default: false, description: "include the published cloud leaderboard" })
    .help().argv;

  const byConfig = {};
  // Later runs of the same engine config replace earlier ones.
  for (const r of readHistory().filter((r) => r.board === argv.board && r.tier !== "smoke")) {
    const cats = (byConfig[`${r.engineConfig} (${r.date})`] ??= {});
    cats[r.category] = { passed: Number(r.passed), total: Number(r.total) };
  }
  if (argv.cloud) Object.assign(byConfig, cloudScores(argv.board));
  console.log(markdownTable(byConfig));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
