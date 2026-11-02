// The local LLM judge that grades the Discussion board (bench/judge.json).
//
// Upstream grades with a cloud model (config.evalModel). Here every Discussion verdict,
// local and cloud alike, comes from one local judge, so scores stay comparable whatever
// happens to a cloud account. The judge runs on its own port, never on the server of the
// model under test, and only between runs: sweeps leave Discussion answers ungraded
// (NEEDS_REGRADE) and bench/regrade.js grades them.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import { startServer, stopServer } from "./server.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export const judge = JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/judge.json"), "utf8"));
const profile = JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/profiles", `${judge.profile}.json`), "utf8"));
const baseURL = `http://127.0.0.1:${judge.port}`;

// Environment that routes LLMWrapper.EVAL_MODEL to the judge's server.
export const judgeEnv = { SDAI_EVAL_MODEL: profile.modelId, SDAI_EVAL_BASE_URL: baseURL };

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

// Starts the judge unless it is already up; returns a handle for stopJudge.
export async function startJudge() {
  Object.assign(process.env, judgeEnv);
  if (await judgeIsUp()) return { external: true };
  return startServer({ ...profile, serverArgs: judge.serverArgs }, { port: judge.port });
}

export async function stopJudge(handle) {
  if (!handle.external) await stopServer(handle);
}
