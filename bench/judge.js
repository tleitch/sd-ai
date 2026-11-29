// The LLM judge that grades the judged categories (all of Discussion, two SFD categories).
//
// bench/judge.json lists the judges. The primary is upstream's own judge
// (config.evalModel, Gemini 3.8 Flash), so local rows are graded exactly as the published
// cloud rows are. The local gpt-oss-120b judge is kept as a second judge: it re-grades
// with BENCH_JUDGE=gpt-oss-120b-q8 and records its verdicts beside the primary's; Claude
// Opus 5.5 (BENCH_JUDGE=claude-opus-5-5) is a third judge, recorded the same way
// (bench/regrade.js), and in its own calibration file (bench/calibrate-judge.js).
//
// A cloud judge needs its provider's key (GEMINI_API_KEY or GOOGLE_API_KEY for Gemini,
// ANTHROPIC_API_KEY for Claude), read from the environment or from $BENCH_ARCHIVE/judge.env. A local judge runs on its own port, never on the server
// of the model under test, and only between runs.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import { startServer, stopServer } from "./server.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";

const envFile = path.join(archiveRoot, "judge.env");
if (fs.existsSync(envFile)) process.loadEnvFile(envFile);

const config = JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/judge.json"), "utf8"));
// --judge <key> on the command line, else BENCH_JUDGE, else the primary.
const argIndex = process.argv.indexOf("--judge");
export const judgeKey = (argIndex > 0 ? process.argv[argIndex + 1] : undefined) ?? process.env.BENCH_JUDGE ?? config.primary;
if (!config.judges[judgeKey]) throw new Error(`Unknown judge ${judgeKey}; see bench/judge.json`);

export const judge = config.judges[judgeKey];
export const primaryKey = config.primary;
export const primaryJudge = config.judges[config.primary];
export const isPrimary = judgeKey === config.primary;
export const isLocal = Boolean(judge.profile);
export const allJudges = Object.entries(config.judges).map(([key, j]) => ({ key, ...j }));

const profile = isLocal
  ? JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/profiles", `${judge.profile}.json`), "utf8"))
  : null;
const baseURL = isLocal ? `http://127.0.0.1:${judge.port}` : null;

// Environment that routes LLMWrapper.EVAL_MODEL to the judge. A cloud judge must not
// carry SDAI_EVAL_BASE_URL, or LLMWrapper would send it to a local server.
export const judgeEnv = isLocal
  ? { SDAI_EVAL_MODEL: profile.modelId, SDAI_EVAL_BASE_URL: baseURL }
  : { SDAI_EVAL_MODEL: judge.model };

// True only when the server on the judge's port is serving the judge model, so a judge
// started by hand is reused but some other service on that port never is.
async function judgeIsUp() {
  try {
    const res = await fetch(`${baseURL}/v1/models`);
    if (!res.ok) return false;
    const { data = [] } = await res.json();
    return data.some((m) => m.id === profile.modelId.replace(/^local:/, ""));
  } catch {
    return false;
  }
}

// Starts the judge unless it is already up (or is a cloud model); returns a handle for stopJudge.
export async function startJudge() {
  Object.assign(process.env, judgeEnv);
  if (!isLocal) {
    delete process.env.SDAI_EVAL_BASE_URL;
    const claude = judge.model.toLowerCase().includes("claude");
    const hasKey = claude ? process.env.ANTHROPIC_API_KEY : process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY;
    if (!hasKey) {
      throw new Error(`Judge ${judge.name} needs ${claude ? "ANTHROPIC_API_KEY" : "GEMINI_API_KEY"}; put it in ${envFile}`);
    }
    return { external: true };
  }
  if (await judgeIsUp()) return { external: true };
  return startServer({ ...profile, serverArgs: judge.serverArgs }, { port: judge.port });
}

export async function stopJudge(handle) {
  if (!handle.external) await stopServer(handle);
}
