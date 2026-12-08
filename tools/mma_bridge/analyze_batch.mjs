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
const SUBTYPE_20D_NAMES = [
  "Rolls", "Trills", "Minitrills", "Handstream", "Split Trill", "Jumptrill",
  "Jumpstream", "Longjacks", "Quadstream", "Gluts", "Chordjacks", "Minijacks",
  "Column Lock", "Release", "Shield", "JS Density", "HS Density", "Inverse",
  "Jacky WC", "Speedy WC",
];
const MAX_CURVE_SEC = 600;
const ETTERNA_VIBRO_RATIO = 0.95;
const ETTERNA_MIN_OVERALL = 15.0;

const GREEK_BASE_MAP = {
  alpha: 11,
  beta: 12,
  gamma: 13,
  delta: 14,
  epsilon: 15,
  zeta: 16,
  eta: 17,
  theta: 18,
  iota: 19,
  kappa: 20,
};

const VIBRO_POS_RE = /\bvibro\b|vibrojack|vibromania|震指|纯震/i;
const VIBRO_NEG_RE = /(?:less|no|non|anti|without|un|de)[\s\-_]*vibro|去震|非震指|无震指/i;

function parseArgs(argv) {
  const out = { withEtterna: true, patternsOnly: false };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--mma-dir" && i + 1 < argv.length) out.mmaDir = argv[++i];
    else if (argv[i] === "--input-jsonl" && i + 1 < argv.length) out.inputJsonl = argv[++i];
    else if (argv[i] === "--output-jsonl" && i + 1 < argv.length) out.outputJsonl = argv[++i];
    else if (argv[i] === "--no-etterna") out.withEtterna = false;
    else if (argv[i] === "--patterns-only") {
      out.patternsOnly = true;
      out.withEtterna = false;
    } else if (argv[i] === "--workers" && i + 1 < argv.length) {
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

function parseTierAdjustment(textLower) {
  if (/\bmid\s*[/-]\s*high\b|\bmidhigh\b/i.test(textLower)) return 0.2;
  if (/\bmid\s*[/-]\s*low\b|\bmidlow\b/i.test(textLower)) return -0.2;
  if (/\blow\b/i.test(textLower)) return -0.4;
  if (/\bhigh\b/i.test(textLower)) return 0.4;
  if (/\bmid\b/i.test(textLower)) return 0.0;
  return 0.0;
}

function parseRcDanPart(part) {
  let text = String(part ?? "").replace(/\s+/g, " ").trim();
  if (!text) return null;
  let low = text.toLowerCase();
  if (/\bln\s*\d/i.test(low)) return null;
  if (/^(?:invalid|unknown|unsupported|n\/a|-)\b/i.test(low)) return null;

  let boundAdj = 0.0;
  if (low.startsWith("<")) {
    boundAdj = -0.3;
    low = low.slice(1).trim();
  } else if (low.startsWith(">")) {
    boundAdj = 0.3;
    low = low.slice(1).trim();
  }

  let base = null;
  const intro = low.match(/\bintro\s*([123])\b/i);
  if (intro) base = Number(intro[1]) - 3;

  if (base == null) {
    const ref = low.match(/\b(?:reform|rework|regular)\s*(-?\d+(?:\.\d+)?)\b/i);
    if (ref) base = Number(ref[1]);
  }
  if (base == null && /\bfinish\b|\bstellium\b/i.test(low)) {
    base = 10;
  }
  if (base == null) {
    for (const [word, val] of Object.entries(GREEK_BASE_MAP)) {
      if (new RegExp(`\\b${word}\\b`, "i").test(low)) {
        base = val;
        break;
      }
    }
  }
  if (base == null) {
    const plain = low.match(/(?:^|\s)(-?\d+(?:\.\d+)?)(?:\s|$)/);
    if (plain) base = Number(plain[1]);
  }
  if (base == null || !Number.isFinite(base)) return null;
  return Number((base + parseTierAdjustment(low) + boundAdj).toFixed(3));
}

function parseLnDanPart(part) {
  const text = String(part ?? "").replace(/\s+/g, " ").trim();
  if (!text) return null;
  const low = text.toLowerCase();
  const m = low.match(/\bln\s*(\d+(?:\.\d+)?)/i);
  if (!m) return null;
  let boundAdj = 0.0;
  if (low.startsWith("<")) boundAdj = -0.3;
  else if (low.startsWith(">")) boundAdj = 0.3;
  const base = Number(m[1]);
  if (!Number.isFinite(base)) return null;
  return Number((base + parseTierAdjustment(low) + boundAdj).toFixed(3));
}

function parseDualDanLabel(estDiff, rawNumeric, lnRatio) {
  const parts = String(estDiff ?? "")
    .split("||")
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
  let rcLabel = "";
  let lnLabel = "";
  let rcNum = null;
  let lnNum = null;

  for (const part of parts) {
    const lnVal = parseLnDanPart(part);
    if (lnVal !== null) {
      lnLabel = part;
      lnNum = lnVal;
    } else {
      const rcVal = parseRcDanPart(part);
      if (rcVal !== null) {
        rcLabel = part;
        rcNum = rcVal;
      }
    }
  }

  // Strictly avoid BUG-A: Number(null) === 0
  if (
    rcNum === null
    && rawNumeric !== null
    && rawNumeric !== undefined
    && rawNumeric !== ""
    && Number.isFinite(Number(rawNumeric))
  ) {
    const rv = Number(rawNumeric);
    if (rv !== 0 || (lnRatio <= 0.15 && /intro\s*3/i.test(String(estDiff ?? "")))) {
      if (lnNum === null || lnRatio <= 0.15) {
        rcNum = Number(rv.toFixed(3));
      }
    }
  }

  return { rcLabel, rcNum, lnLabel, lnNum };
}

function extractOsuMeta(osuText) {
  let title = "";
  let version = "";
  let inMeta = false;
  for (const rawLine of osuText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.startsWith("[") && line.endsWith("]")) {
      inMeta = line === "[Metadata]";
      continue;
    }
    if (!inMeta) continue;
    if (line.startsWith("Title:")) title = line.slice(6).trim();
    else if (line.startsWith("Version:")) version = line.slice(8).trim();
  }
  return { title, version };
}

function detectVibroMetadataSafe(title, version) {
  const haystack = `${title ?? ""} ${version ?? ""}`;
  if (!VIBRO_POS_RE.test(haystack)) return false;
  const cleaned = haystack.replace(VIBRO_NEG_RE, " ");
  return VIBRO_POS_RE.test(cleaned);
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

  // Valid 20D 4K-only projection (drops 8 dead 7K dimensions)
  const sub20 = Object.fromEntries(SUBTYPE_20D_NAMES.map((n) => [n, sub[n] ?? 0.0]));
  const sub20Sum = Object.values(sub20).reduce((a, b) => a + b, 0.0);
  if (sub20Sum > 0) {
    for (const k of SUBTYPE_20D_NAMES) sub20[k] = Number((sub20[k] / sub20Sum).toFixed(6));
  }
  return { core, sub, sub20 };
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

function stripLnTailsAndDedupeOsuText(osuText) {
  const lines = osuText.split(/\r?\n/);
  let keys = 4;
  let section = "";
  for (const raw of lines) {
    const t = raw.trim();
    if (t.startsWith("[") && t.endsWith("]")) {
      section = t;
      continue;
    }
    if (section === "[Difficulty]" && t.startsWith("CircleSize:")) {
      const parsed = Number.parseInt(t.slice(11).trim(), 10);
      if (Number.isFinite(parsed) && parsed >= 1 && parsed <= 18) keys = parsed;
      break;
    }
  }

  let hadLn = false;
  let dedupedNotes = 0;
  const seen = new Set();
  const outLines = [];
  section = "";

  for (const raw of lines) {
    const trimmed = raw.trim();
    if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
      section = trimmed;
      outLines.push(raw);
      continue;
    }
    if (section !== "[HitObjects]" || !trimmed || trimmed.startsWith("//")) {
      outLines.push(raw);
      continue;
    }
    const parts = trimmed.split(",");
    if (parts.length < 5) continue;
    const x = Number(parts[0]);
    const y = parts[1];
    const timeMs = Number(parts[2]);
    const typeBits = Number.parseInt(parts[3], 10);
    const hitSound = parts[4];
    if (!Number.isFinite(x) || !Number.isFinite(timeMs) || !Number.isFinite(typeBits)) continue;

    const lane = Math.max(0, Math.min(keys - 1, Math.floor((x * keys) / 512)));
    const key = `${Math.round(timeMs)}:${lane}`;
    if (seen.has(key)) {
      dedupedNotes += 1;
      continue;
    }
    seen.add(key);

    if ((typeBits & 128) !== 0) {
      hadLn = true;
      outLines.push(`${parts[0]},${y},${Math.round(timeMs)},1,${hitSound},0:0:0:0:`);
    } else {
      outLines.push(`${parts[0]},${y},${Math.round(timeMs)},1,${hitSound},0:0:0:0:`);
    }
  }

  return { text: outLines.join("\n"), hadLn, dedupedNotes };
}

function serializeImportantClusters(report) {
  const imp = Array.isArray(report?.ImportantClusters) ? report.ImportantClusters : [];
  const source = imp.length > 0 ? imp : (Array.isArray(report?.Clusters) ? report.Clusters.slice(0, 1) : []);
  const out = [];
  for (const c of source) {
    const specs = Array.isArray(c?.SpecificTypes) ? c.SpecificTypes : [];
    const topSpec = specs.length > 0 && Array.isArray(specs[0]) && Number(specs[0][1]) > 0.05
      ? String(specs[0][0])
      : null;
    const topRatio = specs.length > 0 && Array.isArray(specs[0]) ? Number(Number(specs[0][1] ?? 0).toFixed(4)) : 0.0;
    out.push({
      pattern: String(c?.Pattern ?? ""),
      subtype: topSpec,
      subtype_ratio: topRatio,
      mixed: Boolean(c?.Mixed),
      importance: Number(Number(c?.Importance ?? 0).toFixed(4)),
      amount: Number(Number(c?.Amount ?? 0).toFixed(4)),
      bpm: Number(Number(c?.BPM ?? 0).toFixed(2)),
      specific_types: specs.slice(0, 3).map((pair) => [String(pair[0]), Number(Number(pair[1] ?? 0).toFixed(4))]),
    });
  }
  return out;
}

async function loadMmaModules(mmaRoot, withEtterna = true, patternsOnly = false) {
  const { analyzePatternFromText } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "patterns", "service.js")).href
  );
  if (patternsOnly) {
    return { analyzePatternFromText };
  }
  const { runMixedEstimatorFromText } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "estimator", "mixedEstimator.js")).href
  );
  const { detectVibroFromLongjackPattern } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "patterns", "chartVibro.js")).href
  );
  const { PATTERNS_CONFIG } = await import(
    pathToFileURL(path.join(mmaRoot, "js", "patterns", "config.js")).href
  );
  let analyzeEtternaFromText = null;
  if (withEtterna) {
    try {
      const ettMod = await import(
        pathToFileURL(path.join(mmaRoot, "js", "ett", "index.js")).href
      );
      analyzeEtternaFromText = ettMod.analyzeEtternaFromText;
    } catch {
      analyzeEtternaFromText = null;
    }
  }
  return {
    analyzePatternFromText,
    runMixedEstimatorFromText,
    detectVibroFromLongjackPattern,
    PATTERNS_CONFIG,
    analyzeEtternaFromText,
  };
}

async function analyzePatternsOnlyItem(mods, item) {
  const chartId = String(item.chart_id ?? item.osu_hash ?? "");
  const osuHash = String(item.osu_hash ?? chartId);
  const beatmapId = String(item.beatmap_id ?? "");
  try {
    const osuText = typeof item.osu_text === "string"
      ? item.osu_text
      : fs.readFileSync(String(item.osu_path ?? ""), "utf8");
    const { text: rcText, hadLn, dedupedNotes } = stripLnTailsAndDedupeOsuText(osuText);
    const rcRes = mods.analyzePatternFromText(rcText, 1.0);
    const report = rcRes?.report;
    const rcCategory = String(report?.Category ?? "Uncategorised");
    const impClusters = serializeImportantClusters(report);
    const topCluster = impClusters.length > 0 ? impClusters[0] : null;
    const { core, sub20 } = extractPatternVectors(report);

    let rawCategory = rcCategory;
    if (hadLn || dedupedNotes > 0) {
      try {
        const rawRes = mods.analyzePatternFromText(osuText, 1.0);
        rawCategory = String(rawRes?.report?.Category ?? "");
      } catch {
        rawCategory = null;
      }
    }

    return JSON.stringify({
      chart_id: chartId,
      osu_hash: osuHash,
      beatmap_id: beatmapId,
      ok: true,
      raw_category: rawCategory,
      rc_category: rcCategory,
      rc_major: topCluster ? (topCluster.pattern || null) : null,
      rc_subtype: topCluster ? topCluster.subtype : null,
      rc_mixed: Boolean(topCluster?.mixed),
      rc_important_clusters: impClusters,
      rc_core_6d: core,
      rc_subtype_20d: sub20,
      had_ln: hadLn,
      deduped_notes: dedupedNotes,
      error: null,
    });
  } catch (err) {
    return JSON.stringify({
      chart_id: chartId,
      osu_hash: osuHash,
      beatmap_id: beatmapId,
      ok: false,
      raw_category: null,
      rc_category: null,
      rc_major: null,
      rc_subtype: null,
      rc_mixed: false,
      rc_important_clusters: [],
      rc_core_6d: null,
      rc_subtype_20d: null,
      had_ln: false,
      deduped_notes: 0,
      error: String(err?.message ?? err),
    });
  }
}

async function analyzeSingleItem(mods, item) {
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

    const lnRatioRaw = Number(mixRes?.lnRatio ?? report?.LNPercent ?? 0);
    const lnRatio = Number.isFinite(lnRatioRaw) ? lnRatioRaw : 0.0;
    const hbRowRatioRaw = Number(report?.HBRowRatio ?? 0);
    const hbRowRatio = Number.isFinite(hbRowRatioRaw) ? hbRowRatioRaw : 0.0;

    // BUG-A FIX: strictly parse dual RC + LN Dan scales without Number(null) === 0
    const danLabel = String(mixRes?.estDiff ?? "");
    const { rcLabel, rcNum, lnLabel, lnNum } = parseDualDanLabel(
      danLabel,
      mixRes?.numericDifficulty,
      lnRatio
    );
    const legacyDanNumeric = lnRatio > 0.15 ? (lnNum ?? rcNum) : (rcNum ?? lnNum);

    const { core, sub, sub20 } = extractPatternVectors(report);
    const svAmount = Number(report?.SVAmount ?? 0);
    const rawModeTag = String(report?.ModeTag ?? (lnRatio <= 0.15 ? "RC" : lnRatio >= 0.9 ? "LN" : "HB"));
    const modeTagV3 = lnRatio <= 0.15 ? "RC" : lnRatio >= 0.9 ? "LN" : "HB";

    // Layers 1-3 Vibro clearing (Layer 4 pure-Python physics runs on Python side)
    const isVibroLongjack = Boolean(
      mods.detectVibroFromLongjackPattern(
        report,
        mods.PATTERNS_CONFIG.LONGJACK_VIBRO_RATIO_THRESHOLD,
        mods.PATTERNS_CONFIG.LONGJACK_VIBRO_MIN_BPM
      )
    );

    const metaFromFile = extractOsuMeta(osuText);
    const title = String(item.title ?? metaFromFile.title ?? "");
    const version = String(item.version ?? metaFromFile.version ?? "");
    const isVibroMetadata = detectVibroMetadataSafe(title, version);

    let etterna8d = null;
    let etternaJsRatio = null;
    let isVibroEtterna = false;
    if (mods.analyzeEtternaFromText) {
      try {
        const ettRes = await mods.analyzeEtternaFromText(osuText, { etternaVersion: "0.72.3" });
        const v = ettRes?.values;
        if (v && Number.isFinite(Number(v.Overall))) {
          etterna8d = {
            Overall: Number(Number(v.Overall ?? 0).toFixed(3)),
            Stream: Number(Number(v.Stream ?? 0).toFixed(3)),
            Jumpstream: Number(Number(v.Jumpstream ?? 0).toFixed(3)),
            Handstream: Number(Number(v.Handstream ?? 0).toFixed(3)),
            Stamina: Number(Number(v.Stamina ?? 0).toFixed(3)),
            JackSpeed: Number(Number(v.JackSpeed ?? 0).toFixed(3)),
            Chordjack: Number(Number(v.Chordjack ?? 0).toFixed(3)),
            Technical: Number(Number(v.Technical ?? 0).toFixed(3)),
          };
          if (etterna8d.Overall > 0) {
            etternaJsRatio = Number((etterna8d.JackSpeed / etterna8d.Overall).toFixed(4));
            if (etterna8d.Overall >= ETTERNA_MIN_OVERALL && etternaJsRatio >= ETTERNA_VIBRO_RATIO) {
              isVibroEtterna = true;
            }
          }
        }
      } catch {
        // MinaCalc abort on extreme/malformed charts is handled cleanly by Python Layer 4
      }
    }

    const vibroReasons = [];
    if (isVibroEtterna) vibroReasons.push("etterna_msd");
    if (isVibroLongjack) vibroReasons.push("mma_longjack");
    if (isVibroMetadata) vibroReasons.push("metadata");
    const isVibro = vibroReasons.length > 0;

    const diffCurve1Hz = downsampleGraphTo1Hz(mixRes?.graph);
    const sunnyStarRaw = Number(mixRes?.star);

    return JSON.stringify({
      beatmap_id: beatmapId,
      osu_hash: osuHash,
      ok: true,
      dan_label: danLabel,
      dan_numeric: legacyDanNumeric,
      rc_dan_label: rcLabel,
      rc_dan_numeric: rcNum,
      ln_dan_label: lnLabel,
      ln_dan_numeric: lnNum,
      dan_is_ln: lnRatio > 0.15,
      estimator_algo: String(mixRes?.actualEstimatorAlgorithm ?? ""),
      sunny_star: Number.isFinite(sunnyStarRaw) ? Number(sunnyStarRaw.toFixed(4)) : null,
      mode_tag: rawModeTag,
      mode_tag_v3: modeTagV3,
      hb_row_ratio: Number(hbRowRatio.toFixed(6)),
      category: String(report?.Category ?? ""),
      ln_ratio: Number(lnRatio.toFixed(6)),
      sv_amount: Number.isFinite(svAmount) ? Number(svAmount.toFixed(2)) : 0.0,
      is_vibro: isVibro,
      is_vibro_etterna: isVibroEtterna,
      is_vibro_longjack: isVibroLongjack,
      is_vibro_metadata: isVibroMetadata,
      vibro_reasons: vibroReasons,
      etterna_js_ratio: etternaJsRatio,
      etterna_8d: etterna8d,
      core_6d: core,
      subtype_28d: sub,
      subtype_20d: sub20,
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

async function runPool(items, mmaRoot, numWorkers, withEtterna, patternsOnly = false) {
  if (items.length === 0) return [];
  const results = new Array(items.length);
  const actualWorkers = Math.min(numWorkers, items.length);

  if (actualWorkers <= 1) {
    const mods = await loadMmaModules(mmaRoot, withEtterna, patternsOnly);
    for (let i = 0; i < items.length; i++) {
      results[i] = patternsOnly
        ? await analyzePatternsOnlyItem(mods, items[i])
        : await analyzeSingleItem(mods, items[i]);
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
        workerData: { mmaRoot, withEtterna, patternsOnly },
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
    const mods = await loadMmaModules(workerData.mmaRoot, workerData.withEtterna, Boolean(workerData.patternsOnly));
    parentPort.on("message", async (msg) => {
      if (msg === null) {
        parentPort.close();
        return;
      }
      const line = workerData.patternsOnly
        ? await analyzePatternsOnlyItem(mods, msg.item)
        : await analyzeSingleItem(mods, msg.item);
      parentPort.postMessage({ idx: msg.idx, line });
    });
    return;
  }

  const args = parseArgs(process.argv);
  if (!args.mmaDir || !args.inputJsonl || !args.outputJsonl) {
    console.error("Usage: analyze_batch.mjs --mma-dir <dir> --input-jsonl <in.jsonl> --output-jsonl <out.jsonl> [--workers N] [--no-etterna] [--patterns-only]");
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

  const defaultWorkers = Math.max(1, Math.min(Math.max(1, os.cpus().length - 2), 16));
  const numWorkers = args.workers ?? defaultWorkers;
  const results = await runPool(items, mmaRoot, numWorkers, args.withEtterna, args.patternsOnly);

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
