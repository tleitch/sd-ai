// Run one local model through one or more leaderboards.
//
//   node bench/sweep.js --profile bench/profiles/<name>.json [--board cld,discuss,sfd] [--tier quick|full] [--no-serve]
//
// For each board this generates an ordinary evals experiment (one engine config per
// engine x sampling variation), starts the model's inference server, runs
// `evals/run.js` on it inside the archive directory, then writes a summary. Results
// never land in the repo: everything goes to $BENCH_ARCHIVE (default
// /Volumes/Data/sd-ai-bench). Re-running the same command resumes an interrupted
// board from its _in_progress.jsonl, exactly as evals/run.js does, and skips a board
// that already finished with the same experiment (--redo runs it again).

import { spawn } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import yargs from "yargs";
import { hideBin } from "yargs/helpers";

import { startServer, stopServer } from "./server.js";
import { summarizeRun } from "./report.js";
import { judgeEnv } from "./judge.js";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const archiveRoot = process.env.BENCH_ARCHIVE ?? "/Volumes/Data/sd-ai-bench";

export const SEED = 4242;

// The paper's four variations are the "full" tier; "quick" keeps the greedy reference
// and the best-performing setting from the paper (nucleus + top-k).
export const TIERS = {
  quick: [
    { temperature: 0, top_p: 1.0 },
    { temperature: 0, top_p: 0.9, top_k: 20 },
  ],
  full: [
    { temperature: 0, top_p: 1.0 },
    { temperature: 0, top_p: 0.9, top_k: 20 },
    { temperature: 0, top_p: 0.95 },
    { temperature: 0.1, top_p: 0.95 },
  ],
  // Plumbing check for a new model or backend: one variation, first group of each category.
  smoke: [{ temperature: 0, top_p: 1.0 }],
};

export const BOARDS = {
  cld: {
    baseExperiment: "evals/experiments/leaderboardCLD.json",
    engines: { smoke: ["qualitative"], quick: ["qualitative"], full: ["qualitative", "qualitative-zero"] },
  },
  discuss: {
    baseExperiment: "evals/experiments/leaderboardDiscuss.json",
    engines: { smoke: ["seldon"], quick: ["seldon"], full: ["seldon"] },
  },
  sfd: {
    baseExperiment: "evals/experiments/leaderboardSFD.json",
    engines: { smoke: ["quantitative"], quick: ["quantitative"], full: ["quantitative"] },
    // SFD is 93 long tests per variation; a reasoning model spends ~20 min on some of
    // them, so it runs one variation here: the vendor's recommended sampling (marked
    // `vendor: true` in the profile), since low temperature sends some models into
    // reasoning loops that hit the token cap.
    reasoningVariations: 1,
  },
};

// Local servers answer one request at a time; the token budget only paces the queue.
const LOCAL_LIMITS = { tokensPerMinute: 1_000_000, requestsPerMinute: 1000, baselineTokenUsage: 8000 };

export function variationSuffix(v) {
  const parts = [`t${v.temperature}`, `p${v.top_p}`];
  if (v.top_k !== undefined) parts.push(`k${v.top_k}`);
  return parts.join("-");
}

// `variation` (a suffix such as "t1-p1") runs just that setting; `seed` replaces SEED, for
// repeat runs that take a second sample (the config names then carry "-s<seed>").
export function buildExperiment(profile, board, tier, { variation, seed = SEED } = {}) {
  const base = JSON.parse(fs.readFileSync(path.join(repoRoot, BOARDS[board].baseExperiment), "utf8"));
  const allVariations = profile.variations?.[tier] ?? TIERS[tier];
  const limit = profile.type === "reasoning" ? BOARDS[board].reasoningVariations : undefined;
  let variations = limit
    ? [...allVariations.filter((v) => v.vendor), ...allVariations.filter((v) => !v.vendor)].slice(0, limit)
    : allVariations;
  if (variation) {
    variations = allVariations.filter((v) => variationSuffix(v) === variation);
    if (variations.length === 0) throw new Error(`${profile.alias} has no ${tier} variation ${variation}`);
  }
  const seedSuffix = seed === SEED ? "" : `-s${seed}`;
  const exclude = new Set(profile.excludeGroups?.[board] ?? []);

  const engineConfigs = {};
  for (const engine of BOARDS[board].engines[tier]) {
    for (const v of variations) {
      engineConfigs[`${engine}-${profile.alias}-${variationSuffix(v)}${seedSuffix}`] = {
        engine,
        additionalParameters: {
          underlyingModel: profile.modelId,
          temperature: v.temperature,
          top_p: v.top_p,
          ...(v.top_k !== undefined && { top_k: v.top_k }),
          seed,
          ...(profile.maxTokens !== undefined && { max_tokens: profile.maxTokens }),
          ...(profile.timeoutMinutes !== undefined && { timeoutMinutes: profile.timeoutMinutes }),
          ...(profile.structuredOutput === false && { structuredOutput: false }),
          ...(profile.mergeSystemMessages && { mergeSystemMessages: true }),
        },
        limits: LOCAL_LIMITS,
      };
    }
  }

  return { exclude, experiment: { engineConfigs, categories: { ...base.categories }, sequential: true, verbose: false } };
}

// evals/run.js only understands include-lists, so exclusions (and the smoke tier's
// first-group-only cut) are resolved against the category's group names here.
async function applyGroupFilters(experiment, exclude, tier) {
  if (exclude.size === 0 && tier !== "smoke") return experiment;
  for (const [category, filter] of Object.entries(experiment.categories)) {
    if (filter !== true) continue;
    const { groups } = await import(path.join(repoRoot, "evals/categories", `${category}.js`));
    let kept = Object.keys(groups).filter((g) => !exclude.has(g));
    if (tier === "smoke") kept = kept.slice(0, 1);
    if (kept.length === 0) delete experiment.categories[category];
    else experiment.categories[category] = kept;
  }
  return experiment;
}

function runEvals(experimentFile, cwd, baseURL) {
  return new Promise((resolve) => {
    const child = spawn("node", // PATH node; see queue.js
       [path.join(repoRoot, "evals/run.js"), "-e", experimentFile], {
      cwd,
      stdio: "inherit",
      env: {
        ...process.env,
        LM_STUDIO_BASE_URL: baseURL,
        SDAI_NONINTERACTIVE: "1",
        DOTENV_CONFIG_PATH: path.join(repoRoot, ".env"),
        // Judged rows go to the primary judge: a cloud judge grades them as they run; a
        // local judge is down during a sweep, so they are left for bench/regrade.js.
        ...judgeEnv,
      },
    });
    child.on("exit", (code) => resolve(code ?? 1));
  });
}

// A board is finished when evals/run.js wrote its results for this same experiment and
// left no _in_progress.jsonl (it removes that file when every test is done).
export function isFinished(runDir, experimentFile, experiment) {
  if (!fs.existsSync(runDir) || !fs.existsSync(experimentFile)) return false;
  const files = fs.readdirSync(runDir);
  if (files.some((f) => f.endsWith("_in_progress.jsonl"))) return false;
  if (!files.some((f) => f.endsWith("_full_results.json"))) return false;
  try {
    return JSON.stringify(JSON.parse(fs.readFileSync(experimentFile, "utf8"))) === JSON.stringify(experiment);
  } catch {
    return false;
  }
}

async function main() {
  const argv = yargs(hideBin(process.argv))
    .option("profile", { alias: "p", type: "string", demandOption: true })
    .option("board", { alias: "b", type: "string", default: "cld,discuss" })
    .option("tier", { alias: "t", choices: Object.keys(TIERS), default: "quick" })
    .option("serve", { type: "boolean", default: true, description: "start/stop the inference server" })
    .option("variation", { type: "string", description: "run only this setting, e.g. t1-p1" })
    .option("seed", { type: "number", default: SEED })
    .option("run", { type: "string", description: "label for a repeat run; kept apart from the first run as tier <tier>-<run>" })
    .option("parallel", { type: "number", description: "tests in flight at once (server slots); default the profile's `parallel`, else 1" })
    .option("redo", { type: "boolean", default: false, description: "run boards that already finished again" })
    .help().argv;
  // A labelled run gets its own directory and its own tier in the history, e.g. quick-r2.
  const tierLabel = argv.run ? `${argv.tier}-${argv.run}` : argv.tier;

  const profile = JSON.parse(fs.readFileSync(argv.profile, "utf8"));
  const boards = argv.board.split(",").map((b) => b.trim());
  for (const b of boards) if (!BOARDS[b]) throw new Error(`Unknown board ${b}`);

  // Parallel runs are opt-in per profile (`"parallel": N`), set only for the models we rerun most.
  // Batched decoding does not reproduce a serial run's tokens exactly, so the run records it.
  const parallel = argv.parallel ?? profile.parallel ?? 1;
  if (!Number.isInteger(parallel) || parallel < 1) throw new Error(`--parallel must be a positive integer, got ${parallel}`);
  const runProfile = { ...profile, parallel };
  if (parallel > 1 && !["llamacpp", "mlx"].includes(profile.backend)) throw new Error(`--parallel needs the llamacpp or mlx backend; ${profile.alias} uses ${profile.backend}`);

  // Build every board's experiment first, so finished boards are skipped without starting
  // the server.
  const todo = [];
  for (const board of boards) {
    const name = `${profile.alias}_${board}_${tierLabel}`;
    const runDir = path.join(archiveRoot, "runs", name);
    const { experiment, exclude } = buildExperiment(profile, board, argv.tier, { variation: argv.variation, seed: argv.seed });
    await applyGroupFilters(experiment, exclude, argv.tier);
    if (parallel > 1) {
      experiment.sequential = false;
      experiment.concurrency = parallel;
    }
    const experimentFile = path.join(runDir, `${name}.json`);
    if (!argv.redo && isFinished(runDir, experimentFile, experiment)) {
      console.log(`=== ${name} already finished; skipping (--redo runs it again)`);
      continue;
    }
    todo.push({ board, name, runDir, experiment, experimentFile });
  }
  if (todo.length === 0) process.exit(0);

  const server = argv.serve ? await startServer(runProfile) : { baseURL: profile.baseURL ?? "http://127.0.0.1:1234" };
  let failed = false;
  try {
    for (const { board, name, runDir, experiment, experimentFile } of todo) {
      fs.mkdirSync(runDir, { recursive: true });
      fs.writeFileSync(experimentFile, JSON.stringify(experiment, null, 2));
      fs.writeFileSync(path.join(runDir, "profile.json"), JSON.stringify(runProfile, null, 2));

      console.log(`\n=== ${name} — ${Object.keys(experiment.engineConfigs).length} engine configs → ${runDir}\n`);
      const started = Date.now();
      const code = await runEvals(experimentFile, runDir, server.baseURL);
      if (code !== 0) {
        console.error(`evals/run.js exited ${code} for ${name}; resume by re-running this command.`);
        failed = true;
        break;
      }
      summarizeRun(runDir, { profile: runProfile, board, tier: tierLabel, minutes: (Date.now() - started) / 60000 });
    }
  } finally {
    if (argv.serve) await stopServer(server);
  }
  process.exit(failed ? 1 : 0);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
