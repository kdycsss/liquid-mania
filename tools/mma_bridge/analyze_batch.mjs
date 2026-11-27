#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

const CORE_NAMES = ["Stream", "Chordstream", "Jacks", "Coordination", "Density", "Wildcard"];
const SUBTYPE_NAMES = [
  "Rolls", "Trills", "Minitrills", "Handstream", "Split Trill", "Jumptrill",
  "Jumpstream", "Brackets", "Double Stream", "Dense Chordstream", "Light Chordstream",
  "Chord Rolls", "Longjacks", "Quadstream", "Gluts", "Chordjacks", "Minijacks",
  "Column Lock", "Release", "Shield", "JS Density", "HS Density", "DS Density",
  "LCS Density", "DCS Density", "Inverse", "Jacky WC", "Speedy WC",
];

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--mma-dir" && i + 1 < argv.length) out.mmaDir = argv[++i];
    else if (argv[i] === "--input-jsonl" && i + 1 < argv.length) out.inputJsonl = argv[++i];
    else if (argv[i] === "--output-jsonl" && i + 1 < argv.length) out.outputJsonl = argv[++i];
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

async function main() {
  const args = parseArgs(process.argv);
  if (!args.mmaDir || !args.inputJsonl || !args.outputJsonl) {
    console.error("Usage: analyze_batch.mjs --mma-dir <dir> --input-jsonl <in.jsonl> --output-jsonl <out.jsonl>");
    process.exit(1);
  }

  const mmaRoot = resolveMmaRoot(args.mmaDir);
  const pkgPath = path.join(mmaRoot, "package.json");
  if (!fs.existsSync(pkgPath)) {
    fs.writeFileSync(pkgPath, '{"type":"module"}\n', "utf8");
  }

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

  fs.mkdirSync(path.dirname(path.resolve(args.outputJsonl)), { recursive: true });
  const outStream = fs.createWriteStream(args.outputJsonl, { encoding: "utf8" });
  const rl = readline.createInterface({
    input: fs.createReadStream(args.inputJsonl, { encoding: "utf8" }),
    crlfDelay: Infinity,
  });

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const item = JSON.parse(trimmed);
    const beatmapId = String(item.beatmap_id ?? "");
    const osuPath = String(item.osu_path ?? "");
    try {
      const osuText = fs.readFileSync(osuPath, "utf8");
      const patRes = analyzePatternFromText(osuText, 1.0);
      const report = patRes?.report;
      const mixRes = runMixedEstimatorFromText(osuText, {
        withGraph: false,
        extendedEstimationRange: true,
      });

      const lnRatio = Number(mixRes?.lnRatio ?? report?.LNPercent ?? 0);
      const danNumeric = Number(mixRes?.numericDifficulty);
      const { core, sub } = extractPatternVectors(report);
      const svAmount = Number(report?.SVAmount ?? 0);
      const isVibro = Boolean(
        detectVibroFromLongjackPattern(
          report,
          PATTERNS_CONFIG.LONGJACK_VIBRO_RATIO_THRESHOLD,
          PATTERNS_CONFIG.LONGJACK_VIBRO_MIN_BPM
        )
      );

      outStream.write(
        JSON.stringify({
          beatmap_id: beatmapId,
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
        }) + "\n"
      );
    } catch (err) {
      outStream.write(
        JSON.stringify({
          beatmap_id: beatmapId,
          ok: false,
          error: String(err?.message ?? err),
        }) + "\n"
      );
    }
  }

  outStream.end();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
