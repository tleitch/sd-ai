// Bring a new model onto the model drive and write its profile, or remove one.
//
//   node bench/intake.js add --repo unsloth/Some-Model-GGUF --include "*Q4_K_M*" \
//        --alias Some-Model-Q4KM --name some-model-q4km --backend llamacpp --quant Q4_K_M
//   node bench/intake.js remove --profile bench/profiles/some-model-q4km.json
//
// `add` checks the drive has room (keeping HEADROOM_GB free), downloads with the `hf`
// CLI into $BENCH_MODELS/<name>, and writes bench/profiles/<name>.json. `remove`
// deletes a profile's weights unless the profile is marked "reference": true.

import { execFileSync } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

import yargs from "yargs";
import { hideBin } from "yargs/helpers";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelsRoot = process.env.BENCH_MODELS ?? "/Volumes/AI_Model_Drive/bench";
const HEADROOM_GB = 50;

function freeGB(dir) {
  const { bavail, bsize } = fs.statfsSync(dir);
  return (bavail * bsize) / 1e9;
}

// Size of the files a download would fetch, from the Hub's tree listing.
async function repoSizeGB(repo, include) {
  const res = await fetch(`https://huggingface.co/api/models/${repo}/tree/main?recursive=true`);
  if (!res.ok) throw new Error(`cannot list ${repo}: HTTP ${res.status}`);
  const files = await res.json();
  const pattern = include ? new RegExp("^" + include.split("*").map((s) => s.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*") + "$") : null;
  const bytes = files
    .filter((f) => f.type === "file" && (!pattern || pattern.test(f.path)))
    .reduce((sum, f) => sum + (f.lfs?.size ?? f.size ?? 0), 0);
  return bytes / 1e9;
}

async function add(argv) {
  fs.mkdirSync(modelsRoot, { recursive: true });
  const dest = path.join(modelsRoot, argv.name);
  const needGB = await repoSizeGB(argv.repo, argv.include);
  // An interrupted download resumes, so what is already in dest is not needed again.
  const doneGB = fs.existsSync(dest) ? Number(execFileSync("du", ["-sk", dest], { encoding: "utf8" }).split("\t")[0]) * 1024 / 1e9 : 0;
  const haveGB = freeGB(modelsRoot);
  console.log(`${argv.repo}: ${(needGB - doneGB).toFixed(0)} GB to download, ${haveGB.toFixed(0)} GB free`);
  if (needGB - doneGB + HEADROOM_GB > haveGB) {
    throw new Error(`not enough room: remove a model first (node bench/intake.js remove --profile ...)`);
  }

  const args = ["download", argv.repo, "--local-dir", dest];
  if (argv.include) args.push("--include", argv.include);
  execFileSync("hf", args, { stdio: "inherit" });

  // GGUF repos keep each quant in its own subfolder; point the profile at the folder
  // that actually holds the shards.
  let weights = dest;
  if (argv.backend === "llamacpp") {
    const ggufs = execFileSync("find", [dest, "-name", "*.gguf"], { encoding: "utf8" }).trim().split("\n").filter(Boolean);
    if (ggufs.length === 0) throw new Error(`no .gguf files downloaded into ${dest}`);
    weights = path.dirname(ggufs.sort()[0]);
  }

  const profile = {
    alias: argv.alias,
    family: argv.family ?? argv.alias,
    modelId: argv.backend === "mlx" ? "local:default_model" : `local:${argv.name}`,
    backend: argv.backend,
    weights,
    quant: argv.quant,
    source: argv.repo,
    sizeGB: Math.round(needGB),
    context: 131072,
    maxTokens: 16000,
    timeoutMinutes: 60,
    ...(argv.backend === "mlx" && { structuredOutput: false }),
    added: new Date().toISOString().slice(0, 10),
  };
  // `--like <profile>` copies the run settings of another build of the same model (reasoning
  // type, sampling variations, context, token budget, timeout, parallel slots, chat template
  // args), so an MLX build is run exactly as its GGUF twin.
  if (argv.like) {
    const twin = JSON.parse(fs.readFileSync(path.join(repoRoot, "bench/profiles", `${argv.like}.json`), "utf8"));
    for (const k of ["family", "type", "variations", "context", "maxTokens", "timeoutMinutes", "parallel", "excludeGroups"]) {
      if (twin[k] !== undefined) profile[k] = twin[k];
    }
    if (twin.serverArgs) {
      const flag = argv.backend === "mlx" ? "--chat-template-args" : "--chat-template-kwargs";
      profile.serverArgs = twin.serverArgs.map((a) => (/^--chat-template-(kwargs|args)$/.test(a) ? flag : a));
    }
    profile.notes = `Run settings copied from ${argv.like}.json.`;
  }
  const profilePath = path.join(repoRoot, "bench/profiles", `${argv.name}.json`);
  fs.writeFileSync(profilePath, JSON.stringify(profile, null, 2) + "\n");
  console.log(`Wrote ${path.relative(repoRoot, profilePath)}`);
}

function remove(argv) {
  const profile = JSON.parse(fs.readFileSync(argv.profile, "utf8"));
  if (profile.reference) {
    console.log(`${profile.alias} is the reference model; keeping its weights.`);
    return;
  }
  if (!profile.weights || !fs.existsSync(profile.weights)) {
    console.log(`${profile.alias}: no weights on disk.`);
    return;
  }
  // Remove the whole download folder, not just the quant subfolder llama.cpp points at.
  const target = profile.weights.startsWith(modelsRoot + "/")
    ? path.join(modelsRoot, path.relative(modelsRoot, profile.weights).split(path.sep)[0])
    : profile.weights;
  console.log(`Deleting ${target}`);
  fs.rmSync(target, { recursive: true, force: true });
  console.log(`${freeGB(path.dirname(target)).toFixed(0)} GB free`);
}

const argv = yargs(hideBin(process.argv))
  .command("add", "download a model and write its profile", (y) =>
    y
      .option("repo", { type: "string", demandOption: true })
      .option("include", { type: "string", description: "glob of files to fetch, e.g. *Q4_K_M*" })
      .option("name", { type: "string", demandOption: true, description: "profile/folder name" })
      .option("alias", { type: "string", demandOption: true, description: "name used in results" })
      .option("family", { type: "string" })
      .option("backend", { choices: ["llamacpp", "mlx", "lmstudio"], demandOption: true })
      .option("quant", { type: "string", demandOption: true })
      .option("like", { type: "string", description: "copy run settings from this profile, e.g. muse-spark-open-q3kxl" })
  )
  .command("remove", "delete a profile's weights", (y) => y.option("profile", { type: "string", demandOption: true }))
  .demandCommand(1)
  .help().argv;

if (argv._[0] === "add") await add(argv);
else if (argv._[0] === "remove") remove(argv);
