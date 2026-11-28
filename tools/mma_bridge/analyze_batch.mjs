#!/usr/bin/env node
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";

const CORE_NAMES = ["Stream", "Chordstream", "Jacks", "Coordination", "Density", "Wildcard"];
const SUBTYPE_NAMES = [
  "Rolls", "Trills", "Minitrills", "Handstream", "Split Trill", "Jumptrill",
  "Jumpstream", "Brackets", "Double Stream", "Dense Chordstream", "Light Chordstream",
  "Chord Rolls", "Longjacks", "Quadstream", "Gluts", "Chordjacks", "Minijacks",
  "Column Lock", "Release", "Shield", "JS Density", "HS Density", "DS Density",
  "LCS Density", "DCS Density", "Inverse", "Jacky WC", "Speedy WC",
];
const MAX_CURVE_SEC = 600;

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--mma-dir" && i + 1 < argv.length) out.mmaDir = argv[++i];
    else if (argv[i] === "--input-jsonl" && i + 1 < argv.length) out.inputJsonl = argv[++i];
    else if (argv[i] === "--output-jsonl" && i + 1 < argv.length) out.outputJsonl = argv[++i];
    else if (argv[i] === "--workers" && i + 1 < argv.length) {
      const w = Number.parseInt(argv[++i], 10);
      if (Number.isFinite(w) && w >= 1) out.workers = w;
    }
  }
  return out;
}

function resolveMmaRoot(mmaDir) {
  const candidate = path.join(mmaDir, "ManiaMapAnalyser by Leo_Black");
  return fs.existsSync(candidate) ? candidate : mmaDir;
}

function extractPatternVectors(report) {
  const core = Object.fromEntries(CORE_NAMES.map((n) => [n, 0.0]));
  const sub = Object.fromEntries(SUBTYPE_NAMES.map((n) => [n, 0.0]));
  const clusters = Array.isArray(report?.Clusters) ? report.Clusters : [];

  let coreSum = 0.0;
  for (const c of clusters) {
    const imp = Number(c?.Importance ?? c?.Amount ?? 0);
    if (!Number.isFinite(imp) || imp <= 0) continue;
    const pName = String(c?.Pattern ?? "");
    if (pName in core) {
      core[pName] += imp;
      coreSum += imp;
    }
    const specs = Array.isArray(c?.SpecificTypes) ? c.SpecificTypes : [];
    for (const pair of specs) {
      if (!Array.isArray(pair) || pair.length < 2) continue;
      const sName = String(pair[0]);
      const ratio = Number(pair[1]);
      if (sName in sub && Number.isFinite(ratio) && ratio > 0) {
        sub[sName] += imp * ratio;
      }
    }
  }

  if (coreSum > 0) {
    for (const k of CORE_NAMES) core[k] = Number((core[k] / coreSum).toFixed(6));
  }
  const subSum = Object.values(sub).reduce((a, b) => a + b, 0.0);
  if (subSum > 0) {
    for (const k of SUBTYPE_NAMES) sub[k] = Number((sub[k] / subSum).toFixed(6));
  }
  return { core, sub };
}

function downsampleGraphTo1Hz(graph) {
  const times = Array.isArray(graph?.times) ? graph.times : null;
  const values = Array.isArray(graph?.values) ? graph.values : null;
  if (!times || !values || times.length === 0 || values.length === 0) return null;

  const n = Math.min(times.length, values.length);
  const sums = new Float64Array(MAX_CURVE_SEC);
  const counts = new Int32Array(MAX_CURVE_SEC);
  let maxSec = -1;

  for (let i = 0; i < n; i++) {
    const tMs = Number(times[i]);
    const val = Number(values[i]);
    if (!Number.isFinite(tMs) || !Number.isFinite(val)) continue;
    const sec = Math.max(0, Math.min(MAX_CURVE_SEC - 1, Math.floor(tMs / 1000.0)));
    sums[sec] += val;
    counts[sec] += 1;
    if (sec > maxSec) maxSec = sec;
  }

  if (maxSec < 0) return null;
  const len = maxSec + 1;
  const curve = new Array(len).fill(null);
  const populated = [];
  for (let s = 0; s < len; s++) {
    if (counts[s] > 0) {
      curve[s] = sums[s] / counts[s];
      populated.push(s);
    }
  }
  if (populated.length === 0) return null;

  const first = populated[0];
  for (let s = 0; s < first; s++) curve[s] = curve[first];
  for (let p = 0; p < populated.length - 1; p++) {
    const a = populated[p];
    const b = populated[p + 1];
    const va = curve[a];
    const vb = curve[b];
    const span = b - a;
    for (let s = a + 1; s < b; s++) {
      curve[s] = va + ((vb - va) * (s - a)) / span;
    }
  }
  const last = populated[populated.length - 1];
  for (let s = last + 1; s < len; s++) curve[s] = curve[last];

  return curve.map((v) => Number(v.toFixed(3)));
}

async function loadMmaModules(mmaRoot) {
  const { analyzePatternFromText } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "patterns", "service.js")).href
  );
  const { runMixedEstimatorFromText } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "estimator", "mixedEstimator.js")).href
  );
  const { detectVibroFromLongjackPattern } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "patterns", "chartVibro.js")).href
  );
  const { PATTERNS_CONFIG } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "patterns", "config.js")).href
  );
  return {
    analyzePatternFromText,
    runMixedEstimatorFromText,
    detectVibroFromLongjackPattern,
    PATTERNS_CONFIG,
  };
}

function analyzeSingleItem(mods, item) {
  const beatmapId = String(item.beatmap_id ?? "");
  const osuHash = String(item.osu_hash ?? "");
  const osuPath = String(item.osu_path ?? "");
  try {
    const osuText = fs.readFileSync(osuPath, "utf8");
    const patRes = mods.analyzePatternFromText(osuText, 1.0);
    const report = patRes?.report;
    const mixRes = mods.runMixedEstimatorFromText(osuText, {
      withGraph: true,
      extendedEstimationRange: true,
    });

    const lnRatio = Number(mixRes?.lnRatio ?? report?.LNPercent ?? 0);
    const danNumeric = Number(mixRes?.numericDifficulty);
    const { core, sub } = extractPatternVectors(report);
    const svAmount = Number(report?.SVAmount ?? 0);
    const isVibro = Boolean(
      mods.detectVibroFromLongjackPattern(
        report,
        mods.PATTERNS_CONFIG.LONGJACK_VIBRO_RATIO_THRESHOLD,
        mods.PATTERNS_CONFIG.LONGJACK_VIBRO_MIN_BPM
      )
    );
    const diffCurve1Hz = downsampleGraphTo1Hz(mixRes?.graph);

    return JSON.stringify({
      beatmap_id: beatmapId,
      osu_hash: osuHash,
      ok: true,
      dan_label: String(mixRes?.estDiff ?? ""),
      dan_numeric: Number.isFinite(danNumeric) ? danNumeric : null,
      dan_is_ln: Number.isFinite(lnRatio) ? lnRatio > 0.15 : false,
      estimator_algo: String(mixRes?.actualEstimatorAlgorithm ?? ""),
      mode_tag: String(report?.ModeTag ?? "RC"),
      category: String(report?.Category ?? ""),
      ln_ratio: Number.isFinite(lnRatio) ? Number(lnRatio.toFixed(6)) : 0.0,
      sv_amount: Number.isFinite(svAmount) ? Number(svAmount.toFixed(2)) : 0.0,
      is_vibro: isVibro,
      core_6d: core,
      subtype_28d: sub,
      diff_curve_1hz: diffCurve1Hz,
    });
  } catch (err) {
    return JSON.stringify({
      beatmap_id: beatmapId,
      osu_hash: osuHash,
      ok: false,
      error: String(err?.message ?? err),
    });
  }
}

async function runPool(items, mmaRoot, numWorkers) {
  if (items.length === 0) return [];
  const results = new Array(items.length);
  const actualWorkers = Math.min(numWorkers, items.length);

  if (actualWorkers <= 1) {
    const mods = await loadMmaModules(mmaRoot);
    for (let i = 0; i < items.length; i++) {
      results[i] = analyzeSingleItem(mods, items[i]);
    }
    return results;
  }

  let nextIdx = 0;
  let completed = 0;
  await new Promise((resolve, reject) => {
    let settled = false;
    const workers = [];

    const dispatch = (worker) => {
      if (nextIdx < items.length) {
        const idx = nextIdx++;
        worker.postMessage({ idx, item: items[idx] });
      } else {
        worker.postMessage(null);
      }
    };

    for (let w = 0; w < actualWorkers; w++) {
      const worker = new Worker(new URL(import.meta.url), {
        workerData: { mmaRoot },
      });
      workers.push(worker);
      worker.on("message", (msg) => {
        if (settled) return;
        results[msg.idx] = msg.line;
        completed += 1;
        if (completed === items.length) {
          settled = true;
          for (const wk of workers) wk.terminate().catch(() => {});
          resolve();
        } else {
          dispatch(worker);
        }
      });
      worker.on("error", (err) => {
        if (settled) return;
        settled = true;
        for (const wk of workers) wk.terminate().catch(() => {});
        reject(err);
      });
      dispatch(worker);
    }
  });

  return results;
}

async function main() {
  if (!isMainThread) {
    const mods = await loadMmaModules(workerData.mmaRoot);
    parentPort.on("message", (msg) => {
      if (msg === null) {
        parentPort.close();
        return;
      }
      const line = analyzeSingleItem(mods, msg.item);
      parentPort.postMessage({ idx: msg.idx, line });
    });
    return;
  }

  const args = parseArgs(process.argv);
  if (!args.mmaDir || !args.inputJsonl || !args.outputJsonl) {
    console.error("Usage: analyze_batch.mjs --mma-dir <dir> --input-jsonl <in.jsonl> --output-jsonl <out.jsonl> [--workers N]");
    process.exit(1);
  }

  const mmaRoot = resolveMmaRoot(args.mmaDir);
  const pkgPath = path.join(mmaRoot, "package.json");
  if (!fs.existsSync(pkgPath)) {
    fs.writeFileSync(pkgPath, '{"type":"module"}\n', "utf8");
  }

  const rl = readline.createInterface({
    input: fs.createReadStream(args.inputJsonl, { encoding: "utf8" }),
    crlfDelay: Infinity,
  });
  const items = [];
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    items.push(JSON.parse(trimmed));
  }

  const defaultWorkers = Math.max(1, Math.min(Math.max(1, os.cpus().length - 2), 24));
  const numWorkers = args.workers ?? defaultWorkers;
  const results = await runPool(items, mmaRoot, numWorkers);

  fs.mkdirSync(path.dirname(path.resolve(args.outputJsonl)), { recursive: true });
  const outStream = fs.createWriteStream(args.outputJsonl, { encoding: "utf8" });
  for (const line of results) {
    outStream.write(line + "\n");
  }
  await new Promise((resolve) => outStream.end(resolve));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
