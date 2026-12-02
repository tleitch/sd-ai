// Start and stop the inference server a profile names.
//
// backend "llamacpp": llama-server on the GGUF (first shard) at profile.weights
// backend "mlx":      mlx_lm.server from $MLX_LM_SERVER (default ~/venvs/mlx) on the weights dir
// backend "lmstudio": LM Studio's own server; the model is loaded by profile.lmStudioModelId
//
// Every backend is reached through the OpenAI-compatible /v1 API; sweep.js hands the
// returned baseURL to evals/run.js as LM_STUDIO_BASE_URL.

import { spawn, execFileSync } from "child_process";
import fs from "fs";
import os from "os";
import path from "path";
import { fileURLToPath } from "url";

const PORT = Number(process.env.BENCH_PORT ?? 8089);
const LMSTUDIO_URL = process.env.LMSTUDIO_URL ?? "http://127.0.0.1:1234";
const LMS = process.env.LMS_BIN ?? path.join(os.homedir(), ".lmstudio/bin/lms");
const MLX_SERVER = process.env.MLX_LM_SERVER ?? path.join(os.homedir(), "venvs/mlx/bin/mlx_lm.server");
const MLX_JSON_SERVER = path.join(path.dirname(fileURLToPath(import.meta.url)), "mlx_json_server.py");
// Loading several hundred GB from an external drive can take a long time.
const READY_TIMEOUT_MS = 45 * 60 * 1000;

async function waitForReady(baseURL, child) {
  const deadline = Date.now() + READY_TIMEOUT_MS;
  while (Date.now() < deadline) {
    if (child && child.exitCode !== null) throw new Error(`server exited with code ${child.exitCode} while loading`);
    try {
      const res = await fetch(`${baseURL}/v1/models`);
      // llama-server answers 503 while the model is still loading.
      if (res.ok) return;
    } catch {
      // not listening yet
    }
    await new Promise((r) => setTimeout(r, 5000));
  }
  throw new Error(`server at ${baseURL} not ready after ${READY_TIMEOUT_MS / 60000} minutes`);
}

function firstShard(weights) {
  if (!fs.statSync(weights).isDirectory()) return weights;
  const ggufs = fs.readdirSync(weights).filter((f) => f.endsWith(".gguf")).sort();
  if (ggufs.length === 0) throw new Error(`no .gguf files in ${weights}`);
  return path.join(weights, ggufs[0]);
}

export async function startServer(profile, { logDir = os.tmpdir(), port = PORT } = {}) {
  const baseURL = `http://127.0.0.1:${port}`;
  const log = fs.openSync(path.join(logDir, `bench-server-${profile.alias}.log`), "a");

  if (profile.backend === "lmstudio") {
    execFileSync(LMS, ["server", "start"], { stdio: "inherit" });
    execFileSync(LMS, ["unload", "--all"], { stdio: "inherit" });
    execFileSync(
      LMS,
      ["load", profile.lmStudioModelId, "--context-length", String(profile.context), "--identifier", profile.modelId.replace(/^local:/, ""), "-y"],
      { stdio: "inherit" }
    );
    await waitForReady(LMSTUDIO_URL);
    return { baseURL: LMSTUDIO_URL, lmstudio: true };
  }

  let cmd;
  let args;
  if (profile.backend === "llamacpp") {
    // A profile can name its own build, for models that need an unreleased llama.cpp PR.
    cmd = profile.serverBin ?? "llama-server";
    args = [
      "-m", firstShard(profile.weights),
      "--alias", profile.modelId.replace(/^local:/, ""),
      // Serial runs keep the original command. A parallel run gets one slot per test in flight,
      // each with the profile's full context window, so no test has less room than it would alone.
      ...(profile.parallel > 1
        ? ["-np", String(profile.parallel), "--kv-unified-per-slot", String(profile.context)]
        : ["-c", String(profile.context)]),
      "-ngl", "999",
      "--jinja",
      "--seed", "4242",
      "--host", "127.0.0.1",
      "--port", String(port),
      ...(profile.serverArgs ?? []),
    ];
  } else if (profile.backend === "mlx") {
    // mlx_lm.server batches decoding across requests; prompts are prefilled one at a time so
    // several long prompts never sit in memory together.
    // mlx_lm.server batches only requests without a seed, so a parallel run drops it.
    const parallelArgs = profile.parallel > 1
      ? ["--decode-concurrency", String(profile.parallel), "--prompt-concurrency", "1", "--batch-ignore-seed"]
      : [];
    // bench/mlx_json_server.py is mlx_lm.server plus JSON-schema output (needed for SFD) and
    // gpt-oss channel parsing; it runs in the same venv as mlx_lm.server.
    cmd = path.join(path.dirname(MLX_SERVER), "python");
    args = [
      MLX_JSON_SERVER, "--model", profile.weights, "--host", "127.0.0.1", "--port", String(port),
      ...parallelArgs,
      ...(profile.jsonAfter ? ["--json-after", profile.jsonAfter] : []),
      ...(profile.serverArgs ?? []),
    ];
  } else {
    throw new Error(`unknown backend ${profile.backend}`);
  }

  console.log(`Starting ${profile.backend}: ${cmd} ${args.join(" ")}`);
  const child = spawn(cmd, args, { stdio: ["ignore", log, log] });
  await waitForReady(baseURL, child);
  console.log(`Server ready at ${baseURL}`);
  return { baseURL, child };
}

export async function stopServer(server) {
  if (server.lmstudio) {
    execFileSync(LMS, ["unload", "--all"], { stdio: "inherit" });
    return;
  }
  if (!server.child || server.child.exitCode !== null) return;
  server.child.kill("SIGTERM");
  await new Promise((r) => {
    const t = setTimeout(() => {
      server.child.kill("SIGKILL");
      r();
    }, 30000);
    server.child.on("exit", () => {
      clearTimeout(t);
      r();
    });
  });
}
