"""Rate-mod clone deduplication and zero-leakage song-cluster train/val splitting for Liquid-Mania v3.

Graveyard/Loved 4K libraries frequently contain osu!trainer rate-mod packs (e.g. 0.9x, 1.0x, 1.05x,
1.1x, 1.15x, 1.2x, 1.3x) that duplicate the exact same note chart across multiple tempos. Training
on clones inflates effective dataset size, biases RC jack/tech distributions, and causes severe
train/val leakage when different rates of the same chart land in opposite splits.

Rules implemented here:
1. Solo rate-tagged charts (cluster size == 1) are KEPT (unique patterns in the library).
2. Multi-rate exact clone clusters (same underlying note count + LN ratio + HB ratio within the
   same beatmapset or matching rate-stripped title/version) are collapsed to ONE canonical
   representative (priority: closest rate to 1.0x -> already packed -> Core -> higher quality).
3. Train/val splits are assigned at the song-group level (same audio_hash or same non-generic
   artist + rate-stripped title), eliminating train/val song & rate-clone leakage (0.0%).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import random
import re
from typing import Any, Mapping, Sequence


# Match explicit rate tags such as: 1.1x, 1,15x, 0.95x, x1.2, 1.25×, 1.1 rate, 115%, 1.0x
_RATE_DECIMAL_POST_RE = re.compile(
    r"(?:^|[\s\[\(\-_~|/])(0[.,][6-9]\d?|1[.,][0-6]\d?)\s*[x×](?:$|[\s\]\)\-_~|/,])",
    re.IGNORECASE,
)
_RATE_DECIMAL_PRE_RE = re.compile(
    r"(?:^|[\s\[\(\-_~|/])[x×]\s*(0[.,][6-9]\d?|1[.,][0-6]\d?)(?:$|[\s\]\)\-_~|/,])",
    re.IGNORECASE,
)
_RATE_WORD_RE = re.compile(
    r"(?:\brate\s*(0[.,][6-9]\d?|1[.,][0-6]\d?)\b|\b(0[.,][6-9]\d?|1[.,][0-6]\d?)\s*rate\b)",
    re.IGNORECASE,
)
_RATE_PCT_RE = re.compile(
    r"(?:^|[\s\[\(\-_~|/])(65|70|75|80|85|90|95|100|105|110|115|120|125|130|135|140|145|150|155|160)%(?:$|[\s\]\)\-_~|/,])",
    re.IGNORECASE,
)
_RATE_PAREN_BARE_RE = re.compile(
    r"[\(\[]\s*(0\.[6-9]\d?|1\.[0-6]\d?)\s*[\)\]]",
    re.IGNORECASE,
)
_RATE_DT_HT_RE = re.compile(
    r"(?:^|[\s\[\(\-_~|/])(DT|HT|NC|Nightcore|Sped\s*Up|Slowed)(?:$|[\s\]\)\-_~|/])",
    re.IGNORECASE,
)
_PACK_TITLE_RE = re.compile(
    r"\b(?:pack|packs|vol\.?\s*\d*|volume|dump|anthology|compilation|mappack|tournament|mwc|4kwc|omln|collection)\b",
    re.IGNORECASE,
)
_BPM_TAG_RE = re.compile(
    r"(?:[\[\(]\s*\d{2,3}(?:\.\d+)?\s*bpm\s*[\]\)]|\b\d{2,3}(?:\.\d+)?\s*bpm\b)",
    re.IGNORECASE,
)
_RATE_STRIP_RE = re.compile(
    r"(?:"
    r"[\[\(]\s*(?:[x×]\s*)?(?:0\.[6-9]\d?|1\.[0-6]\d?)\s*[x×]?(?:\s*rate)?\s*[\]\)]"
    r"|\b(?:[x×]\s*)?(?:0\.[6-9]\d?|1\.[0-6]\d?)\s*[x×]\b"
    r"|\b[x×]\s*(?:0\.[6-9]\d?|1\.[0-6]\d?)\b"
    r"|\brate\s*(?:0\.[6-9]\d?|1\.[0-6]\d?)\b"
    r"|\b(?:0\.[6-9]\d?|1\.[0-6]\d?)\s*rate\b"
    r"|\b(?:65|70|75|80|85|90|95|100|105|110|115|120|125|130|135|140|145|150|155|160)%\b"
    r"|[\[\(]\s*(?:DT|HT|NC|Nightcore|Sped\s*Up|Slowed)\s*[\]\)]"
    r")",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")

_GENERIC_ARTISTS = frozenset(
    {
        "",
        "various",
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


def extract_rate_factor(title: str, version: str = "") -> tuple[float, bool]:
    """Return `(rate_multiplier, has_explicit_rate_tag)` parsed from title/version."""
    for text in (version or "", title or ""):
        if not text:
            continue
        m = _RATE_DECIMAL_POST_RE.search(text)
        if m:
            r = float(m.group(1).replace(",", "."))
            if 0.60 <= r <= 1.65:
                return r, True
        m = _RATE_DECIMAL_PRE_RE.search(text)
        if m:
            r = float(m.group(1).replace(",", "."))
            if 0.60 <= r <= 1.65:
                return r, True
        m = _RATE_WORD_RE.search(text)
        if m:
            r = float((m.group(1) or m.group(2)).replace(",", "."))
            if 0.60 <= r <= 1.65:
                return r, True
        m = _RATE_PCT_RE.search(text)
        if m:
            r = float(m.group(1)) / 100.0
            if 0.60 <= r <= 1.65:
                return r, True
        m = _RATE_PAREN_BARE_RE.search(text)
        if m:
            r = float(m.group(1))
            if 0.65 <= r <= 1.65:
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
    """Strip rate/BPM suffixes and normalize text for cross-rate chart & song matching."""
    if not text:
        return ""
    s = _RATE_STRIP_RE.sub(" ", text)
    s = _BPM_TAG_RE.sub(" ", s)
    s = _NON_ALNUM_RE.sub("", s.lower())
    return s.strip()


def _mirror_4k_row_byte(b: int) -> int:
    """Mirror a 4K row byte (low 4 bits = taps, high 4 bits = LN heads) across lanes 0<->3, 1<->2."""
    out = 0
    for k in range(4):
        mk = 3 - k
        if b & (1 << k):
            out |= 1 << mk
        if b & (1 << (4 + k)):
            out |= 1 << (4 + mk)
    return out


_MIRROR_BYTE_LUT = bytes(_mirror_4k_row_byte(i) for i in range(256))


def compute_rate_invariant_pattern_fps(notes: Sequence[Any], keycount: int = 4) -> dict[str, Any]:
    """Compute 100% rate-invariant and mirror-invariant 4K pattern fingerprints.

    When osu!trainer / pack compilers create a 0.8x..1.8x rate copy (or mirror it, or move it into
    an unrelated mega-pack with a totally different title/creator/audio), timestamps scale by 1/rate
    but the exact ordered sequence of per-row `(tap_mask_4bit, ln_head_mask_4bit)` bytes is bit-for-bit
    identical. This detects cross-pack hidden solo-rate clones with zero false positives.
    """
    if keycount != 4 or not notes:
        return {"pattern_fp": "", "pattern_mid80_fp": "", "pattern_anchors": []}

    ordered = sorted(notes, key=lambda n: (int(n.start_time_ms), int(n.lane)))
    row_bytes = bytearray()
    last_t = -10**9
    cur_byte = 0
    for n in ordered:
        t = int(n.start_time_ms)
        lane = int(n.lane)
        if not (0 <= lane < 4):
            continue
        bit = (1 << (4 + lane)) if bool(n.is_ln) else (1 << lane)
        if row_bytes and (t - last_t) <= 3:
            row_bytes[-1] |= bit
        else:
            row_bytes.append(bit)
            last_t = t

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

    # 5 mirror-invariant 48-row contiguous anchors (catches Cut Ver. cross-pack split leakage)
    anchors: list[str] = []
    win = 48
    if n_rows >= win + 16:
        seen_a: set[str] = set()
        for frac in (0.15, 0.30, 0.50, 0.70, 0.85):
            st = max(0, min(n_rows - win, int(round(frac * (n_rows - win)))))
            sf = hashlib.sha256(fwd[st : st + win]).hexdigest()[:16]
            sm = hashlib.sha256(mir[st : st + win]).hexdigest()[:16]
            a = sf if sf <= sm else sm
            if a not in seen_a:
                seen_a.add(a)
                anchors.append(a)

    return {
        "pattern_fp": pattern_fp,
        "pattern_mid80_fp": pattern_mid80_fp,
        "pattern_anchors": anchors,
    }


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


def _are_exact_rate_clones(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Conservative physics+metadata predicate for exact rate-mod clones of the same chart."""
    na = int(a.get("num_notes") or 0)
    nb = int(b.get("num_notes") or 0)
    if na < 80 or nb < 80:
        return False
    if abs(na - nb) > 2:
        return False

    lna = float(a.get("ln_ratio") or 0.0)
    lnb = float(b.get("ln_ratio") or 0.0)
    if abs(lna - lnb) > 0.02:
        return False

    hba = float(a.get("hb_row_ratio") or 0.0)
    hbb = float(b.get("hb_row_ratio") or 0.0)
    if abs(hba - hbb) > 0.045:
        return False

    # If note counts are not strictly identical (1-2 note rounding diff), require at least one rate tag
    # or significant proportional duration shift.
    if na != nb:
        _, tag_a = extract_rate_factor(str(a.get("title", "")), str(a.get("version", "")))
        _, tag_b = extract_rate_factor(str(b.get("title", "")), str(b.get("version", "")))
        if not (tag_a or tag_b):
            return False

    return True


def cluster_rate_clones(records: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """Group exact rate-mod clones (including cross-pack solo-rate copies!) using Union-Find.

    Layer 0 (Exact mathematical match, 0% false positives):
      - Identical rate- & mirror-invariant `pattern_fp` (catches ANY cross-pack rate/mirror clone!)
      - Identical `pattern_mid80_fp` with note count within ±5% (catches intro/outro-trimmed clones)
    Layer 1 (Fallback metadata+physics match):
      - Same `(beatmapset_id, num_notes)`, `(rate_stripped_title, num_notes)`, or `(rate_stripped_version, num_notes)`
    """
    n = len(records)
    if n == 0:
        return []
    uf = _UnionFind(n)

    # Layer 0: Exact rate+mirror-invariant pattern fingerprints (works across totally different packs!)
    by_pat_fp: dict[str, list[int]] = defaultdict(list)
    by_mid80_fp: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        pfp = str(r.get("pattern_fp") or "").strip()
        if pfp:
            by_pat_fp[pfp].append(i)
        mfp = str(r.get("pattern_mid80_fp") or "").strip()
        if mfp:
            by_mid80_fp[mfp].append(i)

    for idxs in by_pat_fp.values():
        if len(idxs) >= 2:
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    for idxs in by_mid80_fp.values():
        if len(idxs) < 2:
            continue
        for p in range(len(idxs)):
            ia = idxs[p]
            na = int(records[ia].get("num_notes") or 0)
            for q in range(p + 1, len(idxs)):
                ib = idxs[q]
                if uf.find(ia) == uf.find(ib):
                    continue
                nb = int(records[ib].get("num_notes") or 0)
                if min(na, nb) >= 80 and abs(na - nb) <= max(10, int(0.05 * min(na, nb))):
                    uf.union(ia, ib)

    by_set_notes: dict[tuple[str, int], list[int]] = defaultdict(list)
    by_title_notes: dict[tuple[str, int], list[int]] = defaultdict(list)
    by_ver_notes: dict[tuple[str, int], list[int]] = defaultdict(list)

    for i, r in enumerate(records):
        nn = int(r.get("num_notes") or 0)
        if nn < 80:
            continue
        # Bucket by note count and ±1 neighbor for rounding tolerance via exact+adjacent buckets
        bset = str(r.get("beatmapset_id") or "").strip()
        if bset and bset not in ("0", "-1", "None"):
            by_set_notes[(bset, nn)].append(i)
            by_set_notes[(bset, nn + 1)].append(i)

        t_norm = strip_rate_and_normalize(str(r.get("title", "")))
        if len(t_norm) >= 4:
            by_title_notes[(t_norm, nn)].append(i)
            by_title_notes[(t_norm, nn + 1)].append(i)

        v_norm = strip_rate_and_normalize(str(r.get("version", "")))
        if len(v_norm) >= 8:
            # Catches multi-song packs where song name lives in Version ("Artist - Song 1.1x")
            by_ver_notes[(v_norm, nn)].append(i)

    def _merge_bucket(bucket_map: Mapping[Any, list[int]], require_same_title_or_ver: bool = False) -> None:
        for idxs in bucket_map.values():
            if len(idxs) < 2:
                continue
            # Small buckets; pairwise compare against first member and among members
            m = len(idxs)
            for p in range(m):
                ia = idxs[p]
                ra = records[ia]
                for q in range(p + 1, m):
                    ib = idxs[q]
                    if uf.find(ia) == uf.find(ib):
                        continue
                    rb = records[ib]
                    if not _are_exact_rate_clones(ra, rb):
                        continue
                    if require_same_title_or_ver:
                        ta = strip_rate_and_normalize(str(ra.get("title", "")))
                        tb = strip_rate_and_normalize(str(rb.get("title", "")))
                        va = strip_rate_and_normalize(str(ra.get("version", "")))
                        vb = strip_rate_and_normalize(str(rb.get("version", "")))
                        _, tag_a = extract_rate_factor(str(ra.get("title", "")), str(ra.get("version", "")))
                        _, tag_b = extract_rate_factor(str(rb.get("title", "")), str(rb.get("version", "")))
                        if not (
                            (ta and ta == tb)
                            or (va and va == vb)
                            or tag_a
                            or tag_b
                        ):
                            continue
                    uf.union(ia, ib)

    _merge_bucket(by_set_notes, require_same_title_or_ver=True)
    _merge_bucket(by_title_notes, require_same_title_or_ver=False)
    _merge_bucket(by_ver_notes, require_same_title_or_ver=False)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return list(groups.values())


def _canonical_sort_key(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    """Lower tuple = better canonical representative inside a rate-clone cluster."""
    rate, has_tag = extract_rate_factor(str(rec.get("title", "")), str(rec.get("version", "")))
    rate_dist = round(abs(rate - 1.0), 3)
    # 1. Native 1.0x beats non-1.0x rate clones; untagged native beats explicit 1.0x slightly
    # 2. Within same rate proximity, prefer already packed (zero re-Demucs!)
    # 3. Prefer Core (Ranked/Loved/Tournament)
    # 4. Higher quality_score
    # 5. Prefer positive beatmap_id, deterministic osu_hash
    in_pack = bool(rec.get("in_existing_pack", False))
    is_core = bool(rec.get("is_core", False))
    q_score = float(rec.get("quality_score", 0.5))
    bid = str(rec.get("beatmap_id") or "")
    has_valid_bid = bid.isdigit() and int(bid) > 0
    return (
        rate_dist,
        1 if (has_tag and rate_dist > 0.005) else 0,
        0 if in_pack else 1,
        0 if is_core else 1,
        -round(q_score, 4),
        0 if has_valid_bid else 1,
        str(rec.get("osu_hash", "")),
    )


def deduplicate_rate_clones(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Collapse multi-rate clone clusters to 1 canonical representative while keeping solo rate charts.

    Returns `(kept_records, dropped_records, stats_dict)`.
    """
    clusters = cluster_rate_clones(records)
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    multi_clusters = 0
    dropped_by_mode: Counter[str] = Counter()
    solo_rate_kept = 0
    sample_clusters: list[dict[str, Any]] = []

    for cl in clusters:
        if len(cl) == 1:
            rec = dict(records[cl[0]])
            rate, has_tag = extract_rate_factor(str(rec.get("title", "")), str(rec.get("version", "")))
            rec["rate_factor"] = round(rate, 3)
            rec["has_rate_tag"] = bool(has_tag)
            rec["rate_cluster_size"] = 1
            if has_tag and abs(rate - 1.0) > 0.01:
                solo_rate_kept += 1
            kept.append(rec)
            continue

        multi_clusters += 1
        ordered = sorted(cl, key=lambda idx: _canonical_sort_key(records[idx]))
        best_idx = ordered[0]
        best_rec = dict(records[best_idx])
        best_rate, best_tag = extract_rate_factor(str(best_rec.get("title", "")), str(best_rec.get("version", "")))
        best_rec["rate_factor"] = round(best_rate, 3)
        best_rec["has_rate_tag"] = bool(best_tag)
        best_rec["rate_cluster_size"] = len(cl)
        kept.append(best_rec)

        dropped_versions = []
        for idx in ordered[1:]:
            d_rec = dict(records[idx])
            dropped.append(d_rec)
            dropped_by_mode[str(d_rec.get("mode_tag", "RC"))] += 1
            dropped_versions.append(f"{d_rec.get('title', '')} [{d_rec.get('version', '')}]")

        if len(sample_clusters) < 15:
            sample_clusters.append(
                {
                    "cluster_size": len(cl),
                    "kept": f"{best_rec.get('title', '')} [{best_rec.get('version', '')}] (rate={best_rate:.2f}x, packed={best_rec.get('in_existing_pack')})",
                    "dropped_count": len(cl) - 1,
                    "dropped_sample": dropped_versions[:4],
                }
            )

    stats = {
        "input_charts": len(records),
        "kept_unique_charts": len(kept),
        "dropped_rate_clones": len(dropped),
        "multi_rate_clusters": multi_clusters,
        "solo_rate_charts_kept": solo_rate_kept,
        "dropped_by_mode": dict(dropped_by_mode),
        "sample_clusters": sample_clusters,
    }
    return kept, dropped, stats


def _song_group_key_artist_title(rec: Mapping[str, Any]) -> tuple[str, str] | None:
    raw_title = str(rec.get("title", ""))
    if _PACK_TITLE_RE.search(raw_title):
        return None
    artist = strip_rate_and_normalize(str(rec.get("artist", "")))
    title = strip_rate_and_normalize(raw_title)
    if not title or len(title) < 4:
        return None
    if artist in _GENERIC_ARTISTS:
        # Still protect exact long distinct song titles (e.g. "freedomdive") when artist is missing
        if len(title) >= 8 and "pack" not in title and "marathon" not in title and "compilation" not in title:
            return ("", title)
        return None
    return (artist, title)


def assign_zero_leak_splits(
    records: list[dict[str, Any]],
    existing_audio_split: Mapping[str, str],
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Assign `split` ('train'|'val') in-place with 0.0% audio/song/rate-clone leakage.

    Unions charts by:
      1. Identical `audio_hash`
      2. Identical non-generic `(norm_artist, rate_stripped_title)` (excluding giant generic packs > 30 charts)
      3. Identical non-empty `beatmapset_id` ONLY when titles match (prevents merging unrelated songs inside mega-packs)

    Existing pack splits are preserved whenever consistent within a song group; conflicting legacy
    groups are resolved deterministically to one side (majority vote, tie -> 'train') so `v3_sidecar.pt`
    can mask out legacy leaked shards without touching old `.pt` shard files.
    """
    n = len(records)
    if n == 0:
        return {"train_count": 0, "val_count": 0, "resolved_legacy_conflicts": 0}

    uf = _UnionFind(n)
    by_audio: dict[str, list[int]] = defaultdict(list)
    by_artist_title: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_set_title: dict[tuple[str, str], list[int]] = defaultdict(list)

    for i, r in enumerate(records):
        ah = str(r.get("audio_hash") or "").strip()
        if ah:
            by_audio[ah].append(i)
        at = _song_group_key_artist_title(r)
        if at is not None:
            by_artist_title[at].append(i)
        bset = str(r.get("beatmapset_id") or "").strip()
        raw_title = str(r.get("title", ""))
        tnorm = strip_rate_and_normalize(raw_title)
        if bset and bset not in ("0", "-1", "None") and len(tnorm) >= 3 and not _PACK_TITLE_RE.search(raw_title):
            by_set_title[(bset, tnorm)].append(i)

    for idxs in by_audio.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
    for idxs in by_artist_title.values():
        distinct_aud = {str(records[i].get("audio_hash") or "") for i in idxs}
        if len(idxs) <= 25 and len(distinct_aud) <= 8:  # safeguard against multi-song packs
            for j in idxs[1:]:
                uf.union(idxs[0], j)
    for idxs in by_set_title.values():
        distinct_aud = {str(records[i].get("audio_hash") or "") for i in idxs}
        if len(distinct_aud) <= 4:  # multi-song packs have 10+ distinct audio files; do not merge unrelated songs
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    # Also union any exact rate clones (defensive) and Cut-Ver charts sharing >=2 identical 48-row anchors
    for cl in cluster_rate_clones(records):
        for j in cl[1:]:
            uf.union(cl[0], j)

    by_anchor: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        for anc in (r.get("pattern_anchors") or ()):
            if anc:
                by_anchor[str(anc)].append(i)
    pair_anchor_hits: Counter[tuple[int, int]] = Counter()
    for idxs in by_anchor.values():
        if 2 <= len(idxs) <= 12:
            for p in range(len(idxs)):
                for q in range(p + 1, len(idxs)):
                    a, b = (idxs[p], idxs[q]) if idxs[p] < idxs[q] else (idxs[q], idxs[p])
                    pair_anchor_hits[(a, b)] += 1
    for (a, b), hits in pair_anchor_hits.items():
        if hits >= 2:
            uf.union(a, b)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    resolved_conflicts = 0
    reassigned_charts = 0
    new_group_ids: list[int] = []
    group_split: dict[int, str] = {}

    for gid, idxs in sorted(groups.items()):
        votes = Counter()
        for i in idxs:
            ah = str(records[i].get("audio_hash") or "")
            if ah in existing_audio_split:
                votes[existing_audio_split[ah]] += 1
        if not votes:
            new_group_ids.append(gid)
            continue
        if len(votes) == 1:
            chosen = next(iter(votes.keys()))
        else:
            resolved_conflicts += 1
            # Majority vote; tie -> 'train' to preserve maximum training data
            chosen = "val" if votes.get("val", 0) > votes.get("train", 0) else "train"
            for i in idxs:
                ah = str(records[i].get("audio_hash") or "")
                if ah in existing_audio_split and existing_audio_split[ah] != chosen:
                    reassigned_charts += 1
        group_split[gid] = chosen

    # Assign newly discovered song groups to keep overall val fraction near val_ratio
    rng = random.Random(seed)
    rng.shuffle(new_group_ids)
    cur_val = sum(len(groups[g]) for g, sp in group_split.items() if sp == "val")
    target_val = int(round(n * val_ratio))
    needed_val = max(0, target_val - cur_val)
    # Always put ~val_ratio of brand-new groups (including crawled HB/LN!) into val for representative val metrics
    min_new_val_groups = max(1, int(round(len(new_group_ids) * val_ratio))) if len(new_group_ids) >= 10 else 0

    assigned_new_val_groups = 0
    assigned_new_val_charts = 0
    for gid in new_group_ids:
        if assigned_new_val_groups < min_new_val_groups or assigned_new_val_charts < needed_val:
            group_split[gid] = "val"
            assigned_new_val_groups += 1
            assigned_new_val_charts += len(groups[gid])
        else:
            group_split[gid] = "train"

    for gid, idxs in groups.items():
        sp = group_split[gid]
        for i in idxs:
            records[i]["split"] = sp

    train_cnt = sum(1 for r in records if r.get("split") == "train")
    val_cnt = sum(1 for r in records if r.get("split") == "val")
    return {
        "total_song_groups": len(groups),
        "train_count": train_cnt,
        "val_count": val_cnt,
        "val_ratio_achieved": round(val_cnt / float(max(1, n)), 5),
        "resolved_legacy_conflicts": resolved_conflicts,
        "reassigned_legacy_charts": reassigned_charts,
    }


def audit_split_leakage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify 0.0% leakage across train/val for audio_hash, exact rate-clones, and artist+title."""
    audio_splits: dict[str, set[str]] = defaultdict(set)
    at_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    at_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        sp = str(r.get("split", "train"))
        ah = str(r.get("audio_hash") or "")
        if ah:
            audio_splits[ah].add(sp)
        at = _song_group_key_artist_title(r)
        if at is not None:
            at_splits[at].add(sp)
            at_rows[at].append(r)

    audio_leaks = sum(1 for s in audio_splits.values() if len(s) > 1)
    at_leaks = 0
    for k, s in at_splits.items():
        if len(s) > 1:
            rows = at_rows[k]
            distinct_aud = {str(r.get("audio_hash") or "") for r in rows}
            if len(rows) <= 25 and len(distinct_aud) <= 8:
                at_leaks += 1

    clone_leaks = 0
    for cl in cluster_rate_clones(records):
        if len(cl) < 2:
            continue
        sps = {str(records[i].get("split", "train")) for i in cl}
        if len(sps) > 1:
            clone_leaks += 1

    return {
        "audio_hash_cross_split": audio_leaks,
        "rate_clone_cross_split": clone_leaks,
        "song_title_cross_split": at_leaks,
        "zero_leak_pass": (audio_leaks == 0 and clone_leaks == 0 and at_leaks == 0),
    }
