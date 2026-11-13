// Grade the published cloud rows of a judged board with a judge (bench/judge.json;
// BENCH_JUDGE picks a non-primary one, e.g. BENCH_JUDGE=gpt-oss-120b-q8).
//
//   node bench/calibrate-judge.js                  # Discussion, the calibration set below
//   node bench/calibrate-judge.js --board sfd      # SFD's judged categories, same models
//   node bench/calibrate-judge.js --all            # every current-generation config
//   node bench/calibrate-judge.js --configs seldon-kimi-k3 seldon-glm-5.3
//
// Agreement with the published verdicts (graded by upstream's Gemini Flash judge) says how
// far a judge can be trusted; bench/judge-calibration.csv keeps it per judge and config.
// For Gemini 3.8 Flash itself it measures how repeatable upstream's grading is. When the
// primary judge is not upstream's, its re-judged rows are also the cloud baselines that
// `report.js --cloud` compares local models against.
//
// The published leaderboard file is never written. Results go to
// $BENCH_ARCHIVE/calibration/<mode>-<judge key>.json and are resumable: rows already graded by this
// judge are skipped. Only rows of LLM-judged categories are graded.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import yargs from "yargs";
import { hideBin } from "yargs/helpers";

import { leaderboardResultsPath, readLeaderboardFile } from "../evals/leaderboardFile.js";
import { allJudges, judge, startJudge, stopJudge } from "./judge.js";
import { judgeRow, usesJudge } from "./regrade.js";
import { calibrationPath, judgeFailed, JUDGED_BOARDS, PUBLISHED_MODE } from "./report.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const csvFile = path.join(repoRoot, "bench/judge-calibration.csv");

// Frontier to small open models, one per vendor, so agreement is measured across the
// range of answer quality the judge will see. Prefixed with each board's engine.
const CALIBRATION_MODELS = ["claude-opus-5-5", "gpt-6.1-sol", "gemini-3.8-flash", "deepseek-v4-flash", "glm-5.3", "qwen3.6-27b"];
const ENGINE = { discuss: "seldon", sfd: "quantitative" };

export const rowKey = (r) => [r.engineConfigName, r.category, r.group, r.name].join("|");

export function readCalibration(file, name = judge.name) {
  if (!fs.existsSync(file)) return { judge: name, rows: {} };
  const data = JSON.parse(fs.readFileSync(file, "utf8"));
  // Verdicts from a different judge are not comparable; start over.
  return data.judge === name ? data : { judge: name, rows: {} };
}

// Agreement per config, from every board's calibration file.
function tally(calibration) {
  const byConfig = {};
  for (const r of Object.values(calibration.rows)) {
    const c = (byConfig[r.engineConfigName] ??= { rows: 0, agree: 0, published: 0, local: 0 });
    c.rows += 1;
    c.agree += Number(r.publishedPass === r.pass);
    c.published += Number(r.publishedPass);
    c.local += Number(r.pass);
  }
  return byConfig;
}

function writeCsv() {
  const lines = ["judge,board,engineConfig,rows,agree,publishedPass,judgePass"];
  for (const j of allJudges) for (const board of JUDGED_BOARDS) {
    const file = calibrationPath(PUBLISHED_MODE[board], j.key);
    if (!fs.existsSync(file)) continue;
    const calibration = readCalibration(file, j.name);
    for (const [config, c] of Object.entries(tally(calibration)).sort()) {
      lines.push([JSON.stringify(calibration.judge), board, config, c.rows, c.agree, c.published, c.local].join(","));
    }
  }
  fs.writeFileSync(csvFile, lines.join("\n") + "\n");
}

async function main() {
  const argv = yargs(hideBin(process.argv))
    .option("board", { choices: JUDGED_BOARDS, default: "discuss" })
    .option("all", { type: "boolean", default: false, description: "every current-generation config" })
    .option("configs", { type: "array", description: "engine config names" })
    .option("judge", { type: "string", description: "judge key from bench/judge.json (read by judge.js)" })
    .help().argv;

  const calibrationFile = calibrationPath(PUBLISHED_MODE[argv.board]);
  const { results } = readLeaderboardFile(leaderboardResultsPath(PUBLISHED_MODE[argv.board]));
  const newest = results.reduce((g, r) => (r.generation > g ? r.generation : g), "");
  const configs = new Set(
    argv.configs ??
      (argv.all
        ? results.filter((r) => r.generation === newest).map((r) => r.engineConfigName)
        : CALIBRATION_MODELS.map((m) => `${ENGINE[argv.board]}-${m}`))
  );

  const calibration = readCalibration(calibrationFile);
  fs.mkdirSync(path.dirname(calibrationFile), { recursive: true });
  const todo = results.filter(
    (r) => configs.has(r.engineConfigName) && usesJudge(r.category) && !calibration.rows[rowKey(r)]
  );
  console.log(`${argv.board}: ${todo.length} rows to grade across ${configs.size} configs with ${judge.name}`);
  if (todo.length === 0) return writeCsv();

  const today = new Date().toISOString().slice(0, 10);
  const handle = await startJudge();
  try {
    for (const [i, row] of todo.entries()) {
      const graded = await judgeRow(row, today);
      // Ungradable rows (failed generation) keep their published verdict.
      const out = graded ?? { ...row, judge: judge.name };
      if (judgeFailed(out)) {
        process.exitCode = 1; // the judge itself failed; retried next time
        continue;
      }
      calibration.rows[rowKey(row)] = {
        engineConfigName: row.engineConfigName,
        category: row.category,
        group: row.group,
        name: row.name,
        publishedPass: Boolean(row.pass),
        pass: Boolean(out.pass),
        failures: out.failures,
      };
      if (i % 5 === 4 || i === todo.length - 1) {
        fs.writeFileSync(calibrationFile, JSON.stringify(calibration));
        console.log(`  ${i + 1}/${todo.length}`);
      }
    }
  } finally {
    fs.writeFileSync(calibrationFile, JSON.stringify(calibration));
    await stopJudge(handle);
  }

  writeCsv();
  const byConfig = tally(calibration);
  const total = Object.values(byConfig).reduce((a, c) => ({ rows: a.rows + c.rows, agree: a.agree + c.agree }), { rows: 0, agree: 0 });
  console.log(`\nAgreement with published verdicts: ${total.agree}/${total.rows} (${Math.round((100 * total.agree) / total.rows)}%)`);
  for (const [config, c] of Object.entries(byConfig)) {
    console.log(`  ${config}: agree ${c.agree}/${c.rows}, pass published ${c.published} → ${judge.name} ${c.local}`);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
