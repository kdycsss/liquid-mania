"""Pure-stdlib vendored 4K pattern fingerprinting, leak-proof clustering, and Step-1 rate-clone collapse.

Zero torch, beat_this, ncps, liquid_mania.data, or liquid_mania.protocol imports.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

import yaml

from liquid_mania.v4.dataset.schema import SOURCE_TIER_PRIORITY

# Widened [0.50, 2.00] rate regexes (dot & comma decimals, 50%..200%, parens/brackets, DT/HT/NC)
_DEC_NUM = r"0[.,][5-9]\d?|1[.,]\d\d?|2[.,]0\d?"
_PCT_NUM = r"[5-9]\d|1\d\d|200"

_RATE_DECIMAL_POST_RE = re.compile(
    rf"(?:^|[\s\[\(\-_~|/])({_DEC_NUM})\s*[x×](?=$|[\s\]\)\-_~|/,])",
    re.IGNORECASE,
)
_RATE_DECIMAL_PRE_RE = re.compile(
    rf"(?:^|[\s\[\(\-_~|/])[x×]\s*({_DEC_NUM})(?=$|[\s\]\)\-_~|/,])",
    re.IGNORECASE,
)
_RATE_WORD_RE = re.compile(
    rf"(?:\brate\s*({_DEC_NUM})\b|\b({_DEC_NUM})\s*rate\b)",
    re.IGNORECASE,
)
_RATE_PCT_RE = re.compile(
    rf"(?:^|[\s\[\(\-_~|/])({_PCT_NUM})%(?=$|[\s\]\)\-_~|/,])",
    re.IGNORECASE,
)
_RATE_PAREN_BARE_RE = re.compile(
    rf"[\(\[]\s*({_DEC_NUM})\s*[\)\]]",
    re.IGNORECASE,
)
_RATE_DT_HT_RE = re.compile(
    r"(?:^|[\s\[\(\-_~|/])(DT|HT|NC|Nightcore|Sped\s*Up|Slowed)(?=$|[\s\]\)\-_~|/])",
    re.IGNORECASE,
)
_RATE_STRIP_RE = re.compile(
    rf"(?:"
    rf"[\[\(]\s*(?:[x×]\s*)?(?:{_DEC_NUM})\s*[x×]?(?:\s*rate)?\s*[\]\)]"
    rf"|[\[\(]\s*(?:{_PCT_NUM})%\s*[\]\)]"
    rf"|(?:^|(?<=[\s\-_~|/]))(?:[x×]\s*)?(?:{_DEC_NUM})\s*[x×](?=$|[\s\]\)\-_~|/,])"
    rf"|(?:^|(?<=[\s\-_~|/]))[x×]\s*(?:{_DEC_NUM})(?=$|[\s\]\)\-_~|/,])"
    rf"|\brate\s*(?:{_DEC_NUM})\b"
    rf"|\b(?:{_DEC_NUM})\s*rate\b"
    rf"|(?:^|(?<=[\s\[\(\-_~|/]))(?:{_PCT_NUM})%(?=$|[\s\]\)\-_~|/,])"
    rf"|[\[\(]\s*(?:DT|HT|NC|Nightcore|Sped\s*Up|Slowed)\s*[\]\)]"
    rf")",
    re.IGNORECASE,
)
_BPM_TAG_RE = re.compile(
    r"(?:[\[\(]\s*\d{2,3}(?:\.\d+)?\s*bpm\s*[\]\)]|\b\d{2,3}(?:\.\d+)?\s*bpm\b)",
    re.IGNORECASE,
)
_PACK_TITLE_RE = re.compile(
    r"\b(?:pack|packs|vol\.?\s*\d*|volume|dump|anthology|compilation|mappack|tournament|mwc|4kwc|omln|collection)\b",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

_TOURNAMENT_RE = re.compile(
    r"\bmwc\b|\b4kwc\b|\bomwc\b|world\s*cup|\bcontest\b|\btourney\b|\btournament\b"
    r"|\bqual(?:ifiers?)?\b|\bro(?:16|32|64)\b|\b(?:quarter|semi|grand)\s*finals?\b"
    r"|\btiebreaker\b|\bjhc\d*\b|\b4mbc\b",
    re.IGNORECASE,
)

_GENERIC_ARTISTS = frozenset(
    {
        "",
        "various",
        "variousartist",
        "variousartists",
        "va",
        "unknown",
        "unknownartist",
        "none",
        "null",
        "osu",
        "mania",
    }
)

_TIER_RANK: dict[str, int] = {t: idx for idx, t in enumerate(SOURCE_TIER_PRIORITY)}


def _mirror_4k_row_byte(b: int) -> int:
    out = 0
    for k in range(4):
        mk = 3 - k
        if b & (1 << k):
            out |= 1 << mk
        if b & (1 << (4 + k)):
            out |= 1 << (4 + mk)
    return out


_MIRROR_BYTE_LUT = bytes(_mirror_4k_row_byte(i) for i in range(256))


def detect_tournament_trait(
    title: str,
    version: str,
    creator: str,
    archive_name: str = "",
) -> bool:
    """Detect tournament/contest beatmaps without false-matching bare 'cup'."""
    haystack = f"{title} {version} {creator} {archive_name.replace('_', ' ')}"
    return bool(_TOURNAMENT_RE.search(haystack))


def extract_rate_factor(title: str, version: str = "") -> tuple[float, bool]:
    """Return `(rate_multiplier, has_explicit_rate_tag)` in [0.50, 2.00] from version/title."""
    for text in (version or "", title or ""):
        if not text:
            continue
        m = _RATE_DECIMAL_POST_RE.search(text)
        if m:
            r = float(m.group(1).replace(",", "."))
            if 0.50 <= r <= 2.00:
                return r, True
        m = _RATE_DECIMAL_PRE_RE.search(text)
        if m:
            r = float(m.group(1).replace(",", "."))
            if 0.50 <= r <= 2.00:
                return r, True
        m = _RATE_WORD_RE.search(text)
        if m:
            r = float((m.group(1) or m.group(2)).replace(",", "."))
            if 0.50 <= r <= 2.00:
                return r, True
        m = _RATE_PCT_RE.search(text)
        if m:
            r = float(m.group(1)) / 100.0
            if 0.50 <= r <= 2.00:
                return r, True
        m = _RATE_PAREN_BARE_RE.search(text)
        if m:
            r = float(m.group(1).replace(",", "."))
            if 0.50 <= r <= 2.00:
                return r, True
        m = _RATE_DT_HT_RE.search(text)
        if m:
            tok = m.group(1).lower()
            if tok in ("ht", "slowed"):
                return 0.75, True
            if tok in ("dt", "nc", "nightcore"):
                return 1.50, True
            return 1.20, True
    return 1.0, False


def strip_rate_and_normalize(text: str) -> str:
    """Strip [0.50, 2.00] rate/BPM tags and normalize to lowercase alphanumeric/CJK."""
    if not text:
        return ""
    s = _RATE_STRIP_RE.sub(" ", text)
    s = _BPM_TAG_RE.sub(" ", s)
    s = _NON_ALNUM_RE.sub("", s.lower())
    return s.strip()


def compute_rate_invariant_pattern_fps(notes: Sequence[Any], keycount: int = 4) -> dict[str, Any]:
    """Compute rate- & mirror-invariant 4K pattern fingerprints anchor-grouped at <= 3.0 ms."""
    if keycount != 4 or not notes:
        return {"pattern_fp": "", "pattern_mid80_fp": "", "pattern_anchors": []}

    ordered = sorted(notes, key=lambda n: (float(n.start_time_ms), int(n.lane)))
    row_bytes = bytearray()
    anchor_t = -1e18
    for n in ordered:
        t = float(n.start_time_ms)
        lane = int(n.lane)
        if not (0 <= lane < 4):
            continue
        bit = (1 << (4 + lane)) if bool(n.is_ln) else (1 << lane)
        if row_bytes and (t - anchor_t) <= 3.0:
            row_bytes[-1] |= bit
        else:
            row_bytes.append(bit)
            anchor_t = t

    n_rows = len(row_bytes)
    if n_rows < 24:
        return {"pattern_fp": "", "pattern_mid80_fp": "", "pattern_anchors": []}

    fwd = bytes(row_bytes)
    mir = fwd.translate(_MIRROR_BYTE_LUT)

    h_fwd = hashlib.sha256(fwd).hexdigest()[:24]
    h_mir = hashlib.sha256(mir).hexdigest()[:24]
    pattern_fp = h_fwd if h_fwd <= h_mir else h_mir

    pattern_mid80_fp = ""
    if n_rows >= 100:
        lo = n_rows // 10
        hi = n_rows - lo
        mf = hashlib.sha256(fwd[lo:hi]).hexdigest()[:24]
        mm = hashlib.sha256(mir[lo:hi]).hexdigest()[:24]
        pattern_mid80_fp = mf if mf <= mm else mm

    anchors: list[str] = []
    win = 48
    if n_rows >= win + 16:
        seen_a: set[str] = set()
        for frac in (0.15, 0.30, 0.50, 0.70, 0.85):
            st = max(0, min(n_rows - win, int(round(frac * (n_rows - win)))))
            sf = hashlib.sha256(fwd[st : st + win]).hexdigest()[:16]
            sm = hashlib.sha256(mir[st : st + win]).hexdigest()[:16]
            anc = sf if sf <= sm else sm
            if anc not in seen_a:
                seen_a.add(anc)
                anchors.append(anc)

    return {
        "pattern_fp": pattern_fp,
        "pattern_mid80_fp": pattern_mid80_fp,
        "pattern_anchors": anchors,
    }


@dataclass(frozen=True)
class HoldoutEntry:
    id: str
    title_regex: re.Pattern[str] | None
    version_regex: re.Pattern[str] | None
    audio_sha256: frozenset[str]
    chart_id: frozenset[str]


@dataclass(frozen=True)
class HoldoutManifest:
    schema_version: int
    max_holdout_fraction: float
    entries: tuple[HoldoutEntry, ...]
    selection_policy: str = ""


def _coerce_str_set(val: Any) -> frozenset[str]:
    if val is None:
        return frozenset()
    if isinstance(val, str):
        s = val.strip().lower()
        return frozenset({s}) if s else frozenset()
    if isinstance(val, (list, tuple, set)):
        out = {str(x).strip().lower() for x in val if x is not None and str(x).strip()}
        return frozenset(out)
    raise ValueError(f"Expected string, list[str], or null in holdout manifest, got {type(val).__name__}")


def load_holdout_manifest(source: Path | str | Mapping[str, Any]) -> HoldoutManifest:
    """Load and strictly validate configs/v4/benchmark_holdout.yaml (schema_version == 1)."""
    if isinstance(source, Mapping):
        raw = dict(source)
    else:
        path = Path(source)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Holdout manifest must be a YAML mapping: {path}")

    sv = raw.get("schema_version")
    if type(sv) is not int or sv != 1:
        raise ValueError(f"Unsupported holdout manifest schema_version={sv!r} (require 1)")

    max_frac_raw = raw.get("max_holdout_fraction")
    if max_frac_raw is None:
        raise ValueError("Holdout manifest missing max_holdout_fraction")
    max_frac = float(max_frac_raw)
    if not (math.isfinite(max_frac) and 0.0 < max_frac <= 1.0):
        raise ValueError(f"max_holdout_fraction must be in (0, 1], got {max_frac!r}")

    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) == 0:
        raise ValueError("Holdout manifest must define a non-empty entries list")

    seen_ids: set[str] = set()
    entries: list[HoldoutEntry] = []
    for item in raw_entries:
        if not isinstance(item, Mapping):
            raise ValueError(f"Holdout entry must be a mapping, got {type(item).__name__}")
        eid = str(item.get("id") or "").strip()
        if not eid or eid in seen_ids:
            raise ValueError(f"Invalid or duplicate holdout entry id={eid!r}")
        seen_ids.add(eid)

        t_pat_raw = item.get("title_regex")
        v_pat_raw = item.get("version_regex")
        t_pat = re.compile(str(t_pat_raw)) if (t_pat_raw is not None and str(t_pat_raw) != "") else None
        v_pat = re.compile(str(v_pat_raw)) if (v_pat_raw is not None and str(v_pat_raw) != "") else None
        aud_set = _coerce_str_set(item.get("audio_sha256"))
        cid_set = _coerce_str_set(item.get("chart_id"))

        if t_pat is None and v_pat is None and not aud_set and not cid_set:
            raise ValueError(f"Holdout entry {eid!r} has all 4 matchers null/empty")

        entries.append(
            HoldoutEntry(
                id=eid,
                title_regex=t_pat,
                version_regex=v_pat,
                audio_sha256=aud_set,
                chart_id=cid_set,
            )
        )

    return HoldoutManifest(
        schema_version=1,
        max_holdout_fraction=max_frac,
        entries=tuple(entries),
        selection_policy=str(raw.get("selection_policy") or ""),
    )


def match_holdout_entries(
    record: Mapping[str, Any],
    manifest: HoldoutManifest,
) -> tuple[list[str], bool]:
    """Return `(matched_entry_ids, is_explicitly_pinned)` for a chart record."""
    title = str(record.get("title") or "")
    title_u = str(record.get("title_unicode") or "")
    version = str(record.get("version") or "")
    aud = str(record.get("audio_sha256") or "").strip().lower()
    cid = str(record.get("chart_id") or "").strip().lower()

    matched: list[str] = []
    pinned = False
    for entry in manifest.entries:
        hit_pin = (bool(cid) and cid in entry.chart_id) or (bool(aud) and aud in entry.audio_sha256)
        hit_title = entry.title_regex is not None and (
            bool(entry.title_regex.search(title)) or bool(entry.title_regex.search(title_u))
        )
        hit_ver = entry.version_regex is not None and bool(entry.version_regex.search(version))
        if hit_pin or hit_title or hit_ver:
            matched.append(entry.id)
            if hit_pin:
                pinned = True
    return matched, pinned


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _stage_d_keys(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Extract normalized non-generic Stage-D (artist, title) keys for ASCII and Unicode pairs."""
    keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    pairs = (
        (str(record.get("artist") or ""), str(record.get("title") or "")),
        (str(record.get("artist_unicode") or ""), str(record.get("title_unicode") or "")),
    )
    for raw_artist, raw_title in pairs:
        if not raw_title or _PACK_TITLE_RE.search(raw_title):
            continue
        a_norm = strip_rate_and_normalize(raw_artist)
        t_norm = strip_rate_and_normalize(raw_title)
        if not t_norm or a_norm in _GENERIC_ARTISTS:
            continue
        min_len = 2 if _CJK_RE.search(t_norm) else 4
        if len(t_norm) < min_len:
            continue
        key = (a_norm, t_norm)
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def _build_stage_ad_graph(
    records: Sequence[Mapping[str, Any]],
    direct_holdout_flags: Sequence[bool],
) -> tuple[_UnionFind, dict[str, list[list[int]]]]:
    """Shared deterministic Stage A–D clustering helper used by BOTH splitting and post-Step-3 audit.

    Returns `(uf, edge_groups_by_type)` where `edge_groups_by_type` lists every active edge group
    across Stages A–D so zero-leak auditing uses the exact same rules with zero divergence.
    """
    n = len(records)
    pre_uf = _UnionFind(n)
    edge_groups: dict[str, list[list[int]]] = {
        "audio_sha256": [],
        "pattern_fp": [],
        "pattern_mid80_fp": [],
        "pattern_anchors": [],
        "stage_d_artist_title": [],
    }
    if n == 0:
        return pre_uf, edge_groups

    # Stage A: Exact equivalence pre-union (audio_sha256 & non-empty pattern_fp)
    by_audio: dict[str, list[int]] = defaultdict(list)
    by_pfp: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        aud = str(r.get("audio_sha256") or "").strip().lower()
        if aud:
            by_audio[aud].append(i)
        pfp = str(r.get("pattern_fp") or "").strip()
        if pfp:
            by_pfp[pfp].append(i)

    for idxs in by_audio.values():
        if len(idxs) >= 2:
            edge_groups["audio_sha256"].append(idxs)
            for j in idxs[1:]:
                pre_uf.union(idxs[0], j)

    for idxs in by_pfp.values():
        if len(idxs) >= 2:
            edge_groups["pattern_fp"].append(idxs)
            for j in idxs[1:]:
                pre_uf.union(idxs[0], j)

    # Copy Stage-A unions into full cluster UF
    uf = _UnionFind(n)
    uf.parent = list(pre_uf.parent)

    # Map each record -> its Stage-A pre-cluster root
    pre_roots = [pre_uf.find(i) for i in range(n)]

    # Stage B: pattern_mid80_fp with note_count proximity guard
    by_mid80: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        mfp = str(r.get("pattern_mid80_fp") or "").strip()
        if mfp:
            by_mid80[mfp].append(i)

    for idxs in by_mid80.values():
        if len(idxs) < 2:
            continue
        for p in range(len(idxs)):
            ia = idxs[p]
            na = int(records[ia].get("note_count") or 0)
            for q in range(p + 1, len(idxs)):
                ib = idxs[q]
                nb = int(records[ib].get("note_count") or 0)
                if min(na, nb) >= 80 and abs(na - nb) <= max(10, int(0.05 * min(na, nb))):
                    uf.union(ia, ib)
                    edge_groups["pattern_mid80_fp"].append([ia, ib])

    # Stage C: pattern_anchors unconditional cap <= 12 distinct Stage-A pre-clusters, >= 2 hits
    anchor_pre_clusters: dict[str, set[int]] = defaultdict(set)
    for i, r in enumerate(records):
        pr = pre_roots[i]
        for anc in (r.get("pattern_anchors") or ()):
            a_s = str(anc).strip()
            if a_s:
                anchor_pre_clusters[a_s].add(pr)

    pair_hits: Counter[tuple[int, int]] = Counter()
    for pre_set in anchor_pre_clusters.values():
        if len(pre_set) < 2 or len(pre_set) > 12:
            continue
        sorted_pre = sorted(pre_set)
        for p in range(len(sorted_pre)):
            pa = sorted_pre[p]
            for q in range(p + 1, len(sorted_pre)):
                pair_hits[(pa, sorted_pre[q])] += 1

    for (pa, pb), hits in pair_hits.items():
        if hits >= 2:
            uf.union(pa, pb)
            edge_groups["pattern_anchors"].append([pa, pb])

    # Stage D: Dual ASCII + Unicode (artist, title) with <= 16 Stage-A pre-clusters cap
    # (lifted for the entire bucket ONLY when >= 1 direct benchmark_holdout.yaml match exists)
    stage_d_buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        for k in _stage_d_keys(r):
            stage_d_buckets[k].append(i)

    for idxs in stage_d_buckets.values():
        distinct_pre = {pre_roots[i] for i in idxs}
        if len(distinct_pre) < 2:
            continue
        has_holdout = any(direct_holdout_flags[i] for i in idxs)
        if len(distinct_pre) <= 16 or has_holdout:
            edge_groups["stage_d_artist_title"].append(idxs)
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    return uf, edge_groups


def audit_zero_leak(
    records: Sequence[Mapping[str, Any]],
    manifest: HoldoutManifest,
) -> tuple[bool, list[dict[str, Any]]]:
    """Run post-Step-3 zero-leak verification using the exact Stage A–D clustering helper."""
    direct_flags: list[bool] = []
    leak_details: list[dict[str, Any]] = []

    for r in records:
        matched_ids, _ = match_holdout_entries(r, manifest)
        is_ho = bool(matched_ids)
        direct_flags.append(is_ho)
        if is_ho and str(r.get("split")) != "benchmark_holdout":
            leak_details.append(
                {
                    "edge_type": "holdout_matcher",
                    "cluster_id": str(r.get("cluster_id") or ""),
                    "splits": sorted({str(r.get("split") or ""), "benchmark_holdout"}),
                    "sample_chart_ids": [str(r.get("chart_id") or "")],
                }
            )

    _, edge_groups = _build_stage_ad_graph(records, direct_flags)
    for edge_type, groups in edge_groups.items():
        for idxs in groups:
            splits = sorted({str(records[i].get("split") or "") for i in idxs})
            if len(splits) > 1:
                cids = sorted(str(records[i].get("chart_id") or "") for i in idxs)
                leak_details.append(
                    {
                        "edge_type": edge_type,
                        "cluster_id": str(records[idxs[0]].get("cluster_id") or cids[0]),
                        "splits": splits,
                        "sample_chart_ids": cids[:6],
                    }
                )

    return (len(leak_details) == 0), leak_details


def assign_splits_and_collapse_rates(
    records: Sequence[Mapping[str, Any]],
    manifest: HoldoutManifest,
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
    allow_unmatched_holdout: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute strict 4-step leak-proof clustering, 3-way split, Step-1 rate-clone collapse & audit."""
    n = len(records)
    raw_items = [dict(r) for r in records]

    matched_per_rec: list[list[str]] = []
    pinned_per_rec: list[bool] = []
    direct_ho_flags: list[bool] = []
    for r in raw_items:
        m_ids, is_pin = match_holdout_entries(r, manifest)
        matched_per_rec.append(m_ids)
        pinned_per_rec.append(is_pin)
        direct_ho_flags.append(bool(m_ids))

    # Step 1: Pre-clustered transitive clustering & provisional cluster_id + holdout marking
    uf, _ = _build_stage_ad_graph(raw_items, direct_ho_flags)
    root_to_indices: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        root_to_indices[uf.find(i)].append(i)

    prov_cluster_id: dict[int, str] = {}
    prov_cluster_split: dict[int, str] = {}
    non_holdout_roots: list[tuple[str, int]] = []

    for root, idxs in root_to_indices.items():
        cid_min = min(str(raw_items[i]["chart_id"]) for i in idxs)
        prov_cluster_id[root] = cid_min
        if any(direct_ho_flags[i] for i in idxs):
            prov_cluster_split[root] = "benchmark_holdout"
        else:
            non_holdout_roots.append((cid_min, root))

    # Step 2: Deterministic 3-way split of non-holdout clusters sorted by provisional cluster_id
    non_holdout_roots.sort(key=lambda item: item[0])
    k_non_ho = len(non_holdout_roots)
    n_val = max(1, int(round(k_non_ho * val_ratio))) if k_non_ho >= 2 else 0
    rng = random.Random(seed)
    shuffled_roots = [root for _, root in non_holdout_roots]
    rng.shuffle(shuffled_roots)
    for pos, root in enumerate(shuffled_roots):
        prov_cluster_split[root] = "val" if pos < n_val else "train"

    for root, idxs in root_to_indices.items():
        sp = prov_cluster_split[root]
        pcid = prov_cluster_id[root]
        for i in idxs:
            raw_items[i]["split"] = sp
            raw_items[i]["_prov_root"] = root
            raw_items[i]["cluster_id"] = pcid

    # Step 3: Non-canonical rate-clone collapse within each (provisional_cluster_id, pattern_fp)
    subgroups: dict[tuple[int, str], list[int]] = defaultdict(list)
    singleton_indices: list[int] = []
    for i, r in enumerate(raw_items):
        pfp = str(r.get("pattern_fp") or "").strip()
        if not pfp:
            singleton_indices.append(i)
        else:
            subgroups[(int(r["_prov_root"]), pfp)].append(i)

    kept_indices: set[int] = set(singleton_indices)
    raw_drop_samples: list[tuple[str, str, float, int]] = []  # (kept_cid, dropped_cid, rate, prov_root)
    dropped_count = 0

    def _rep_sort_key(idx: int) -> tuple[Any, ...]:
        rec = raw_items[idx]
        rate, has_tag = extract_rate_factor(str(rec.get("title") or ""), str(rec.get("version") or ""))
        tier = str(rec.get("source_tier") or "unsubmitted")
        origin = str(rec.get("source_origin") or "lazer")
        bid = rec.get("beatmap_id")
        return (
            0 if direct_ho_flags[idx] else 1,
            round(abs(rate - 1.0), 3),
            1 if has_tag else 0,
            _TIER_RANK.get(tier, len(SOURCE_TIER_PRIORITY)),
            0 if origin == "lazer" else 1,
            1 if bid is None else 0,
            str(rec["chart_id"]),
        )

    for (prov_root, _pfp), idxs in sorted(subgroups.items()):
        if len(idxs) == 1:
            kept_indices.add(idxs[0])
            continue

        pinned_idxs = sorted(
            [i for i in idxs if pinned_per_rec[i]],
            key=lambda i: str(raw_items[i]["chart_id"]),
        )
        if pinned_idxs:
            for pi in pinned_idxs:
                kept_indices.add(pi)
            rep_cid = str(raw_items[pinned_idxs[0]]["chart_id"])
            dropped_idxs = [i for i in idxs if not pinned_per_rec[i]]
        else:
            ordered = sorted(idxs, key=_rep_sort_key)
            best_i = ordered[0]
            kept_indices.add(best_i)
            rep_cid = str(raw_items[best_i]["chart_id"])
            dropped_idxs = ordered[1:]

        for di in dropped_idxs:
            dropped_count += 1
            d_rec = raw_items[di]
            d_rate, _ = extract_rate_factor(str(d_rec.get("title") or ""), str(d_rec.get("version") or ""))
            raw_drop_samples.append((rep_cid, str(d_rec["chart_id"]), round(d_rate, 3), prov_root))

    # Recompute exact post-Step-3 clusters via Stage A–D on surviving charts so any Stage-C/D bucket
    # that shrank across the cap due to cross-pack rate-clone removal is unified into one split
    # with exact cluster_id = min(surviving chart_id).
    surviving: list[dict[str, Any]] = []
    for i in sorted(kept_indices):
        rec = raw_items[i]
        rec.pop("_prov_root", None)
        surviving.append(rec)
    surviving.sort(key=lambda r: str(r["chart_id"]))

    surv_direct_ho = [bool(match_holdout_entries(r, manifest)[0]) for r in surviving]
    post_uf, _ = _build_stage_ad_graph(surviving, surv_direct_ho)
    post_groups: dict[int, list[int]] = defaultdict(list)
    for idx_s in range(len(surviving)):
        post_groups[post_uf.find(idx_s)].append(idx_s)

    final_cid_by_chart: dict[str, str] = {}
    for idxs_s in post_groups.values():
        final_cid = min(str(surviving[j]["chart_id"]) for j in idxs_s)
        splits_in_grp = [str(surviving[j]["split"]) for j in idxs_s]
        if any(surv_direct_ho[j] for j in idxs_s) or ("benchmark_holdout" in splits_in_grp):
            unified_split = "benchmark_holdout"
        else:
            votes = Counter(splits_in_grp)
            unified_split = "val" if votes.get("val", 0) > votes.get("train", 0) else "train"
        for j in idxs_s:
            surviving[j]["cluster_id"] = final_cid
            surviving[j]["split"] = unified_split
            final_cid_by_chart[str(surviving[j]["chart_id"])] = final_cid

    # Deterministic rate_clone_samples (up to 50)
    raw_drop_samples.sort(key=lambda item: (item[0], item[1]))
    rate_clone_samples = [
        {
            "kept_chart_id": k_cid,
            "dropped_chart_id": d_cid,
            "rate": rate,
            "cluster_id": final_cid_by_chart.get(k_cid, ""),
        }
        for k_cid, d_cid, rate, _pr in raw_drop_samples[:50]
    ]

    # Post-Step-3 holdout match counts & dual guards (lower zero-match + upper runaway fraction)
    holdout_entry_match_counts: dict[str, int] = {e.id: 0 for e in manifest.entries}
    for rec in surviving:
        m_ids, _ = match_holdout_entries(rec, manifest)
        for eid in m_ids:
            holdout_entry_match_counts[eid] += 1

    zero_entries = [eid for eid, cnt in holdout_entry_match_counts.items() if cnt == 0]
    if zero_entries and not allow_unmatched_holdout:
        raise ValueError(
            f"Holdout manifest entries matched 0 surviving canonical charts: {zero_entries}"
        )

    counts_by_split: Counter[str] = Counter(str(r["split"]) for r in surviving)
    counts_by_source_tier: Counter[str] = Counter(str(r.get("source_tier") or "unsubmitted") for r in surviving)

    ho_count = counts_by_split.get("benchmark_holdout", 0)
    ho_frac = ho_count / float(max(1, len(surviving)))
    if surviving and ho_frac > manifest.max_holdout_fraction:
        raise ValueError(
            f"Holdout fraction {ho_frac:.4f} ({ho_count}/{len(surviving)}) exceeds "
            f"max_holdout_fraction={manifest.max_holdout_fraction:.4f}"
        )

    # Post-Step-3 zero-leak verification using exact Stage A–D rules
    zero_leak_pass, leak_details = audit_zero_leak(surviving, manifest)

    report = {
        "zero_leak_pass": zero_leak_pass,
        "raw_4k_candidates": n,
        "dropped_rate_clones": dropped_count,
        "retained_canonical_charts": len(surviving),
        "rate_clone_samples": rate_clone_samples,
        "holdout_entry_match_counts": holdout_entry_match_counts,
        "counts_by_split": dict(counts_by_split),
        "counts_by_source_tier": dict(counts_by_source_tier),
        "leak_details": leak_details,
    }
    return surviving, report
