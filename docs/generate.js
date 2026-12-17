#!/usr/bin/env node
/**
 * Generates docs/data/leaderboard.json: local models run on a Mac Studio M3 Ultra beside
 * the cloud models on UB-IAD/sd-ai's published leaderboard, on the CLD, Discussion and
 * SFD boards.
 *
 *   node docs/generate.js --history <bench/history.csv> --runs <archive>/runs \
 *        --published <dir with leaderboard_{cld,discussion,sfd}_full_results.json.gz>
 *
 * Scoring follows the paper: a score is the pass rate per category, and "overall" is the
 * unweighted mean of the category rates. Each local model shows the best setting of its
 * first run; each cloud model its published config. Cloud rows are the published
 * leaderboard's current generation (v2) of the plain engines: qualitative (CLD), seldon
 * (Discussion) and quantitative (SFD). Local Discussion and SFD answers were graded by
 * Gemini 3.8 Flash, the judge upstream uses.
 */

import { readFileSync, writeFileSync, readdirSync, existsSync, statSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';
import { gunzipSync } from 'zlib';

const __dirname = dirname(fileURLToPath(import.meta.url));

function arg(name, fallback) {
    const i = process.argv.indexOf(`--${name}`);
    return i > 0 ? process.argv[i + 1] : fallback;
}
const historyFile = arg('history', join(__dirname, '../bench/history.csv'));
const runsDir = arg('runs', '/Volumes/Data/sd-ai-bench/runs');
const publishedDir = arg('published', join(__dirname, '../evals/results'));

const BOARDS = ['cld', 'discuss', 'sfd'];
const PUBLISHED = {
    cld: { file: 'leaderboard_cld_full_results.json.gz', prefix: 'qualitative-' },
    discuss: { file: 'leaderboard_discussion_full_results.json.gz', prefix: 'seldon-' },
    sfd: { file: 'leaderboard_sfd_full_results.json.gz', prefix: 'quantitative-' },
};
// A model's first run: the serial run if there is one, else the parallel run (for the
// Muse Spark Open MLX build, the rerun with the mlx_lm memory fix).
const FIRST_RUN_TIERS = ['quick', 'quick-p4fix', 'quick-p4'];
const BACKEND = { llamacpp: 'llama.cpp', mlx: 'MLX' };
// Settings experiments on a build that already has a row (the paper reports them apart):
// DeepSeek V4 Flash at OpenRouter's default settings, gpt-oss-120b SFD at medium effort.
const SETTINGS_RERUNS = ['DeepSeek-V4-Flash-Q8KXL-OR', 'gpt-oss-120b-Q8-effmed'];

// The cloud models the paper compares against, with display names. The published
// leaderboard's other v2 configs (Claude Opus 5 and Sonnet 5, GPT-6 Astra and Luna,
// GLM-5.3, Qwen3.8 Max, Qwen3.6 27B, Qwen3 8B) are left out.
const CLOUD_NAMES = {
    'claude-opus-5-5': 'Claude Opus 5.5', 'claude-fable-5-2': 'Claude Fable 5.2',
    'claude-sonnet-5-5': 'Claude Sonnet 5.5', 'claude-haiku-5-5': 'Claude Haiku 5.5',
    'gemini-3.7-flash': 'Gemini 3.7 Flash', 'gemini-3.8-flash': 'Gemini 3.8 Flash', 'gemini-4-hydrogen': 'Gemini 4 Hydrogen',
    'gemini-4-argon': 'Gemini 4 Argon', 'gemini-4-neon': 'Gemini 4 Neon', 'gemini-4-carbon': 'Gemini 4 Carbon',
    'gpt-6.1-sol': 'GPT-6.1', 'kimi-k3': 'Kimi K3',
    'deepseek-v4-pro': 'DeepSeek V4 Pro', 'deepseek-v4-flash': 'DeepSeek V4 Flash (hosted)',
};

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const median = (xs) => {
    const s = [...xs].sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
// Four decimals, so a percentage rounds once, from the exact rate.
const r3 = (x) => +x.toFixed(4);

function score(cats) {
    const rates = Object.fromEntries(Object.entries(cats).map(([c, v]) => [c, v.passed / v.total]));
    return {
        overall: r3(mean(Object.values(rates))),
        categories: Object.fromEntries(Object.entries(rates).map(([c, v]) => [c, r3(v)])),
    };
}

function byConfig(rows) {
    const out = {};
    for (const r of rows) {
        const c = ((out[r.engineConfigName] ??= {})[r.category] ??= { passed: 0, total: 0 });
        c.total += 1;
        if (r.pass) c.passed += 1;
    }
    return out;
}

function timing(rows) {
    const secs = rows.map((r) => (r.duration || 0) / 1000);
    return { medianSeconds: +median(secs).toFixed(1), hours: +(secs.reduce((a, b) => a + b, 0) / 3600).toFixed(2) };
}

const models = {};
const categories = Object.fromEntries(BOARDS.map((b) => [b, new Set()]));

// ── Cloud: the published leaderboard ─────────────────────────────────────────

for (const board of BOARDS) {
    const { file, prefix } = PUBLISHED[board];
    const raw = JSON.parse(gunzipSync(readFileSync(join(publishedDir, file))).toString('utf8'));
    const rows = (raw.results ?? raw).filter((r) => r.generation === 'v2' && r.engineConfigName.startsWith(prefix) && !r.engineConfigName.startsWith(prefix + 'sdcode-'));
    for (const [config, cats] of Object.entries(byConfig(rows))) {
        const alias = config.slice(prefix.length);
        if (!CLOUD_NAMES[alias]) continue;
        const configRows = rows.filter((r) => r.engineConfigName === config);
        const m = (models['cloud:' + alias] ??= { alias, family: CLOUD_NAMES[alias], type: 'cloud', backend: 'cloud API' });
        m[board] = {
            ...score(cats),
            ...timing(configRows),
            cost: +configRows.reduce((a, r) => a + (r.cost?.total ?? 0), 0).toFixed(2),
            testCount: configRows.length,
            bestConfig: config,
        };
        Object.keys(cats).forEach((c) => categories[board].add(c));
    }
}
for (const alias of Object.keys(CLOUD_NAMES)) if (!models['cloud:' + alias]) throw new Error(`no published results for ${alias}`);

// ── Local: bench/history.csv and the run archive ─────────────────────────────

const [header, ...lines] = readFileSync(historyFile, 'utf8').trim().split('\n');
const cols = header.split(',');
const history = lines.map((l) => Object.fromEntries(l.split(',').map((v, i) => [cols[i], v])));

function readRun(alias, board, tier) {
    const dir = join(runsDir, `${alias}_${board}_${tier}`);
    if (!existsSync(dir)) return null;
    const files = readdirSync(dir).filter((f) => f.endsWith('_full_results.json'));
    if (!files.length) return null;
    const mtime = (f) => statSync(join(dir, f)).mtimeMs;
    const latest = files.sort((a, b) => mtime(a) - mtime(b)).at(-1);
    const profilePath = join(dir, 'profile.json');
    return {
        rows: JSON.parse(readFileSync(join(dir, latest), 'utf8')).results,
        profile: existsSync(profilePath) ? JSON.parse(readFileSync(profilePath, 'utf8')) : {},
    };
}

for (const alias of new Set(history.map((r) => r.alias).filter((a) => !SETTINGS_RERUNS.includes(a)))) {
    for (const board of BOARDS) {
        const mine = (t) => history.filter((r) => r.alias === alias && r.board === board && r.tier === t);
        const tier = FIRST_RUN_TIERS.find((t) => mine(t).length);
        if (!tier) continue;
        const configs = {};
        for (const r of mine(tier)) (configs[r.engineConfig] ??= {})[r.category] = { passed: +r.passed, total: +r.total };
        const [config, cats] = Object.entries(configs).sort((a, b) => score(b[1]).overall - score(a[1]).overall)[0];
        const run = readRun(alias, board, tier);
        const m = (models['local:' + alias] ??= { alias, family: alias, type: 'local' });
        if (run?.profile.alias) {
            const p = run.profile;
            Object.assign(m, {
                family: p.family ?? alias,
                quantization: p.quant ?? '',
                sizeGB: p.sizeGB ?? null,
                backend: BACKEND[p.backend] ?? p.backend,
                source: p.source ?? '',
            });
        }
        const configRows = run ? run.rows.filter((r) => r.engineConfigName === config) : [];
        const parallel = tier === 'quick' ? 1 : 4;
        // Hours: summed test time for a serial run (as for cloud); wall time for a parallel
        // run, where four tests overlap.
        const wallHours = Math.max(...mine(tier).map((r) => +r.minutes)) / 60;
        const t = configRows.length ? timing(configRows) : {};
        if (parallel > 1) t.hours = +wallHours.toFixed(2);
        m[board] = {
            ...score(cats),
            ...t,
            cost: null,
            testCount: Object.values(cats).reduce((a, c) => a + c.total, 0),
            bestConfig: config,
            run: tier,
            parallel,
        };
        Object.keys(cats).forEach((c) => categories[board].add(c));
    }
}

const list = Object.values(models).map((m) => {
    for (const b of BOARDS) m[b] ??= null;
    const scored = BOARDS.filter((b) => m[b]);
    return { ...m, mean: scored.length === BOARDS.length ? r3(mean(scored.map((b) => m[b].overall))) : null };
});
list.sort((a, b) => (b.mean ?? -1) - (a.mean ?? -1));

const output = {
    generated: new Date().toISOString().split('T')[0],
    publishedAsOf: '2026-11-30',
    hardware: 'Mac Studio M3 Ultra, 512 GB',
    judge: 'gemini-3.8-flash',
    categories: Object.fromEntries(BOARDS.map((b) => [b, [...categories[b]].sort()])),
    models: list,
};
const outPath = join(__dirname, 'data/leaderboard.json');
writeFileSync(outPath, JSON.stringify(output, null, 2));
const n = (t) => list.filter((m) => m.type === t).length;
console.log(`Written ${list.length} models to ${outPath}: ${n('local')} local, ${n('cloud')} cloud`);
