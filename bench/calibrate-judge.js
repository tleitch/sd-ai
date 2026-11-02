// Grade the published cloud Discussion rows with the local judge (bench/judge.json).
//
//   node bench/calibrate-judge.js                  # the calibration set below
//   node bench/calibrate-judge.js --all            # every current-generation config
//   node bench/calibrate-judge.js --configs seldon-kimi-k3 seldon-glm-5.3
//
// Two uses. Agreement with the published verdicts (graded by upstream's cloud judge)
// says how far the local judge can be trusted; bench/judge-calibration.csv keeps it per
// config. And the re-judged rows are the cloud baselines that `report.js --board discuss
// --cloud` compares local models against, so both sides have the same grader.
//
// The published leaderboard file is never written. Results go to
// $BENCH_ARCHIVE/calibration/discussion.json and are resumable: rows already graded by
// this judge are skipped.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import yargs from "yargs";
import { hideBin } from "yargs/helpers";

import { leaderboardResultsPath, readLeaderboardFile } from "../evals/leaderboardFile.js";
import { judge, startJudge, stopJudge } from "./judge.js";
import { judgeRow } from "./regrade.js";
import { judgeFailed } from "./report.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";
export const calibrationFile = path.join(archiveRoot, "calibration/discussion.json");
const csvFile = path.join(repoRoot, "bench/judge-calibration.csv");

// Frontier to small open models, one per vendor, so agreement is measured across the
// range of answer quality the judge will see.
const CALIBRATION_SET = [
  "seldon-claude-opus-5-5",
  "seldon-gpt-6.1-sol",
  "seldon-gemini-3.8-flash",
  "seldon-deepseek-v4-flash",
  "seldon-glm-5.3",
  "seldon-qwen3.6-27b",
];

export const rowKey = (r) => [r.engineConfigName, r.category, r.group, r.name].join("|");

export function readCalibration() {
  if (!fs.existsSync(calibrationFile)) return { judge: judge.name, rows: {} };
  const data = JSON.parse(fs.readFileSync(calibrationFile, "utf8"));
  // Verdicts from a different judge are not comparable; start over.
  return data.judge === judge.name ? data : { judge: judge.name, rows: {} };
}

function writeCsv(calibration) {
  const byConfig = {};
  for (const r of Object.values(calibration.rows)) {
    const c = (byConfig[r.engineConfigName] ??= { rows: 0, agree: 0, published: 0, local: 0 });
    c.rows += 1;
    c.agree += Number(r.publishedPass === r.pass);
    c.published += Number(r.publishedPass);
    c.local += Number(r.pass);
  }
  const lines = ["judge,engineConfig,rows,agree,publishedPass,localPass"];
  for (const [config, c] of Object.entries(byConfig).sort()) {
    lines.push([JSON.stringify(calibration.judge), config, c.rows, c.agree, c.published, c.local].join(","));
  }
  fs.writeFileSync(csvFile, lines.join("\n") + "\n");
  return byConfig;
}

async function main() {
  const argv = yargs(hideBin(process.argv))
    .option("all", { type: "boolean", default: false, description: "every current-generation config" })
    .option("configs", { type: "array", description: "engine config names" })
    .help().argv;

  const { results } = readLeaderboardFile(leaderboardResultsPath("discussion"));
  const newest = results.reduce((g, r) => (r.generation > g ? r.generation : g), "");
  const configs = new Set(
    argv.configs ?? (argv.all ? results.filter((r) => r.generation === newest).map((r) => r.engineConfigName) : CALIBRATION_SET)
  );

  const calibration = readCalibration();
  fs.mkdirSync(path.dirname(calibrationFile), { recursive: true });
  const todo = results.filter((r) => configs.has(r.engineConfigName) && !calibration.rows[rowKey(r)]);
  console.log(`${todo.length} rows to grade across ${configs.size} configs with ${judge.name}`);
  if (todo.length === 0) return writeCsv(calibration);

  const today = new Date().toISOString().slice(0, 10);
  const handle = await startJudge();
  try {
    for (const [i, row] of todo.entries()) {
      const graded = await judgeRow(row, today);
      // Ungradable rows (failed generation) keep their published verdict.
      const out = graded ?? { ...row, judge: judge.name };
      if (judgeFailed(out)) continue; // the judge itself failed; retried next time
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

  const byConfig = writeCsv(calibration);
  const total = Object.values(byConfig).reduce((a, c) => ({ rows: a.rows + c.rows, agree: a.agree + c.agree }), { rows: 0, agree: 0 });
  console.log(`\nAgreement with published verdicts: ${total.agree}/${total.rows} (${Math.round((100 * total.agree) / total.rows)}%)`);
  for (const [config, c] of Object.entries(byConfig)) {
    console.log(`  ${config}: agree ${c.agree}/${c.rows}, pass published ${c.published} → local ${c.local}`);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
