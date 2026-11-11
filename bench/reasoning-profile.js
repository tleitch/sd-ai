// Apply the reasoning-model settings to a profile written by intake.js.
//
//   node bench/reasoning-profile.js bench/profiles/<name>.json '<chat template args JSON>' [vendorTemp] [vendorTopP]
//
// Greedy decoding sends thinking models into loops, so `quick` uses the paper's
// reasoning setting (0.1 / 0.95) plus the vendor's recommended sampling. The chat
// template args pin reasoning effort so models are compared at the same effort
// (llama-server: --chat-template-kwargs, mlx_lm.server: --chat-template-args).

import fs from "fs";

const [file, templateArgs, vendorTemp = "1.0", vendorTopP = "1.0"] = process.argv.slice(2);
const profile = JSON.parse(fs.readFileSync(file, "utf8"));

profile.type = "reasoning";
profile.variations = {
  quick: [
    { temperature: 0.1, top_p: 0.95 },
    { temperature: Number(vendorTemp), top_p: Number(vendorTopP), vendor: true },
  ],
};
const flag = profile.backend === "mlx" ? "--chat-template-args" : "--chat-template-kwargs";
profile.serverArgs = [flag, templateArgs];
// The longest Discussion prompt is ~153k tokens; both current reasoning models support
// far more than this natively.
profile.context = Math.max(profile.context ?? 0, 196608);
// Thinking eats output budget; give it room and time.
profile.maxTokens = 32000;
profile.timeoutMinutes = 90;

fs.writeFileSync(file, JSON.stringify(profile, null, 2) + "\n");
console.log(`${profile.alias}: reasoning settings applied`);
