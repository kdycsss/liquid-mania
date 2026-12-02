"""Targeted 4K HB/LN (Native 1.0x, LN Dan 10-16.5) Supplement Crawler & 4-Stage Filter.

Discovers, filters, and downloads ONLY missing high-SNR native 1.0x 4K HB/LN beatmaps from
public osu! mirrors (`osu.direct` primary, `catboy.best` fallback) without duplicating ANY
chart already in the user's local F:\\osufile catalog (including all 1,422 shadiaojunshi charts).

Bandwidth-saving 2-phase design:
  - Phase 0 (Zero download): Search metadata already exposes `cs`, `mode_int`, `count_sliders`,
    `count_circles`, `difficulty_rating`, `total_length`, `creator`, `title`, `version`.
    Immediately filters out pure RC (ln_ratio <= 0.16), non-4K, rate-mod packs, Vibro, Dan
    marathons, shadiaojunshi, and any beatmapset/beatmap already in local catalog_4k.json.
  - Phase A (~30KB `.osu` only): Fetches `.osu` text, verifies 4K physics (hand imbalance,
    micro-LN, Layer-4 Vibro wall), runs MMA v3 + Etterna 0.72.3 WASM, clears 100% Vibro,
    computes exact native 1.0x LN Dan, and fills exact Gate 1 per-bin quotas (caps at LN 16.5).
  - Phase B (`.osz` ONLY for accepted sets): Downloads full `.osz` solely for accepted charts,
    extracts matched `.osu` + audio, computes SHA-256 `osu_hash`/`audio_hash`, and writes
    `supplement_manifest.json` ready for `curate_v3_dataset.py --supplement-manifest ...`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

from tqdm import tqdm

from liquid_mania.data.lazer_cleaner import (
    DEFAULT_MMA_BRIDGE,
    detect_tournament_trait,
    is_excluded_dan_or_practice,
    is_whitelisted_ln_pack,
)
from liquid_mania.data.rate_dedup import extract_rate_factor, strip_rate_and_normalize
from liquid_mania.data.sampler_v3 import HB_LN_DAN_BINS, LN_DAN_BINS
from liquid_mania.protocol.osu_parser import parse_osu_file
from liquid_mania.protocol.pattern_taxonomy_v3 import (
    compute_hb_row_ratio,
    detect_vibro_4layer,
    detect_vibro_metadata,
    detect_vibro_physics_wall,
    normalize_mode_v3,
    parse_dual_dan_label,
)
from liquid_mania.protocol.sunny_rebirth import analyze_beatmap_sunny


USER_AGENT = "LiquidManiaResearch/3.0 (4K-HB-LN-Dataset-Supplement)"

# Creators already heavily present locally that user explicitly asked not to duplicate
EXCLUDED_CREATORS = frozenset({"shadiaojunshi"})

# Renowned 4K LN / Hybrid / Tournament mappers (all non-shadiaojunshi)
HIGH_SNR_MAPPERS: tuple[str, ...] = (
    "Hylotl",
    "Beajek",
    "-mint-",
    "Yuiesta",
    "cherrychou",
    "nayeonie bunny",
    "nayeonie",
    "SaltedFISSH",
    "juankristal",
    "Touru0711",
    "Hydria",
    "lemonguy",
    "Seiran-",
    "kilotek",
    "Ycloki",
    "Zark RV",
    "Night Bunny 7",
    "Scitra",
    "Istaroth",
    "_underjoy",
    "Jinjin",
    "Kamikho",
    "Raveille",
    "Evening",
    "Blocko",
    "Kura",
    "CutPaper",
    "Salty",
    "DannyPX",
    "XeoStyle",
    "Halogen-",
    "Shooby",
    "Davvy",
    "Penguinosity",
    "stupud man",
    "Tidek",
    "Lirai",
    "Kommisar",
    "Misure",
    "Wh1teh",
    "Kuo Kyoka",
    "Poko",
    "Toaph Daddy",
    "Shoegazer",
    "Arcwinolivirus",
    "Inteliser",
    "Akaishi",
    "Crysarlene",
    "V1do-",
    "Myuka",
    "Bubb1es",
    "LNP-",
    "LN release",
    "Polytetral",
    "Fresh Chicken",
    "Aistre",
    "Abraxas",
    "Riana",
    "Keller",
    "_miruro",
    "Begin",
    "Zanex",
    "Yauxo",
    "Kuroise",
    "Nivrad00",
    "SillyFangirl",
    "Xinely",
    "Maid",
    "Icekalt",
    "Zeklewa",
    "Pichu",
    "Jhown",
    "eZmmR",
    "remity_",
)

SEARCH_KEYWORDS: tuple[str, ...] = (
    "4K LN",
    "LN 12",
    "LN 13",
    "LN 14",
    "LN 15",
    "LN 16",
    "LN12",
    "LN13",
    "LN14",
    "LN15",
    "LN16",
    "LN Collection",
    "LN Pack",
    "LN Course",
    "Stellium LN",
    "Hybrid 4K",
    "4K Hybrid",
    "Release LN",
    "Inverse LN",
    "LN Cup",
    "OMLN",
    "MWC 4K",
    "4KWC",
    "LN Feast",
    "Full LN",
    "Timing Hell",
    "Over Delta",
    "Long Note",
)

AUDIO_EXTS = frozenset({".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus"})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_bytes(url: str, timeout: float = 25.0, retries: int = 3) -> bytes | None:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (404, 410, 400):
                return None
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    _ = last_exc
    return None


def _search_osu_direct(query: str = "", status: int | None = None, amount: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"mode": 3, "amount": amount, "offset": offset}
    if query:
        params["q"] = query
    if status is not None:
        params["status"] = status
    url = f"https://osu.direct/api/v2/search?{urllib.parse.urlencode(params)}"
    raw = _http_get_bytes(url, timeout=20.0, retries=3)
    if not raw:
        return []
    try:
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _bin_name_for_hb_ln(mode: str, ln_dan: float) -> str:
    bins = HB_LN_DAN_BINS if mode == "HB" else LN_DAN_BINS
    for name, lo, hi, _ in bins:
        if lo <= ln_dan < hi:
            return name
    return bins[-1][0]


def _load_local_dedup_sets(
    catalog_path: Path,
    manifest_path: Path | None,
) -> tuple[set[str], set[str], set[str], set[tuple[str, int]]]:
    known_sets: set[str] = set()
    known_bids: set[str] = set()
    known_hashes: set[str] = set()
    known_title_notes: set[tuple[str, int]] = set()

    if catalog_path.exists():
        cat = json.loads(catalog_path.read_text(encoding="utf-8"))
        for c in cat.get("charts", []):
            bs = str(c.get("beatmapset_id") or "").strip()
            bid = str(c.get("beatmap_id") or "").strip()
            oh = str(c.get("osu_hash") or "").strip()
            if bs and bs not in ("0", "-1"):
                known_sets.add(bs)
            if bid and bid not in ("0", "-1"):
                known_bids.add(bid)
            if oh:
                known_hashes.add(oh)

    if manifest_path is not None and manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        for c in man.get("charts", []):
            bs = str(c.get("beatmapset_id") or "").strip()
            bid = str(c.get("beatmap_id") or "").strip()
            oh = str(c.get("osu_hash") or "").strip()
            if bs and bs not in ("0", "-1"):
                known_sets.add(bs)
            if bid and bid not in ("0", "-1"):
                known_bids.add(bid)
            if oh:
                known_hashes.add(oh)
            tn = strip_rate_and_normalize(str(c.get("title", "")))
            nn = int(c.get("num_notes") or 0)
            if len(tn) >= 4 and nn >= 80:
                for dn in (-1, 0, 1):
                    known_title_notes.add((tn, nn + dn))

    return known_sets, known_bids, known_hashes, known_title_notes


def _load_target_quotas(
    audit_report_path: Path | None,
    buffer_ratio: float = 0.20,
    min_hb_core_floor: int = 0,
) -> dict[str, int]:
    """Compute exact per-bin HB/LN quotas from Gate 1 audit report (+ safety buffer for val split)."""
    quotas: dict[str, int] = {}
    if audit_report_path is not None and audit_report_path.exists():
        rep = json.loads(audit_report_path.read_text(encoding="utf-8"))
        deficits = rep.get("sampler_capped_3_5x", {}).get("bin_deficits_to_uncap_at_3_5x", {})
        for bname, d in deficits.items():
            if not (bname.startswith("HB_LN_") or bname.startswith("LN_")):
                continue
            d_int = int(d)
            if d_int > 0:
                quotas[bname] = int(round(d_int * (1.0 + buffer_ratio))) + 4
    else:
        # Sensible fallback if run standalone
        quotas = {
            "HB_LN_10_13": 120,
            "HB_LN_13_14.5": 90,
            "HB_LN_14.5_16.5": 30,
            "LN_14.5_16.5": 15,
        }
    if min_hb_core_floor > 0:
        for b in ("HB_LN_10_13", "HB_LN_13_14.5"):
            quotas[b] = max(quotas.get(b, 0), min_hb_core_floor)
    return {k: v for k, v in quotas.items() if v > 0}


def _discover_candidates(
    known_sets: set[str],
    known_bids: set[str],
    known_title_notes: set[tuple[str, int]],
    need_hb: bool,
    need_ln: bool,
    max_candidates: int = 1600,
) -> list[dict[str, Any]]:
    """Phase 0: Zero-download high-SNR candidate discovery via osu.direct metadata."""
    status_name_map = {1: "ranked", 2: "approved", 3: "qualified", 4: "loved", 0: "pending", -1: "wip", -2: "graveyard"}
    mapper_set = {m.lower() for m in HIGH_SNR_MAPPERS}

    # Build ordered polite search plan: Wave 1 (Ranked/Loved) -> Wave 2 (Top Mappers) -> Wave 3 (Keywords)
    search_plan: list[tuple[str, int | None, int]] = []
    # Wave 1: Ranked & Loved sweeps
    for kw in ("LN", "Hybrid", "Release", "Inverse", "4K LN", "Long Note", "MWC", "LN Cup"):
        search_plan.append((kw, 1, 0))
        search_plan.append((kw, 1, 50))
    for off in (0, 50, 100, 150, 200):
        search_plan.append(("", 4, off))
    search_plan.append(("LN", 4, 0))
    search_plan.append(("", 3, 0))

    # Wave 2: Renowned 4K LN/Hybrid mappers (all statuses, native 1.0x filtered strictly)
    for mapper in HIGH_SNR_MAPPERS:
        search_plan.append((mapper, None, 0))
        search_plan.append((mapper, None, 50))

    # Wave 3: Targeted HB/LN Dan & tournament keywords across all statuses
    for kw in SEARCH_KEYWORDS:
        for off in (0, 50, 100):
            search_plan.append((kw, None, off))

    seen_bids: set[str] = set(known_bids)
    per_set_count: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    pbar = tqdm(search_plan, desc="Phase 0: Discovering 4K HB/LN candidates")
    for q, st, off in pbar:
        if len(candidates) >= max_candidates:
            break
        sets = _search_osu_direct(query=q, status=st, amount=50, offset=off)
        time.sleep(0.12)  # polite rate limit
        if not sets:
            continue

        for s in sets:
            set_id = str(s.get("id") or "").strip()
            if not set_id or set_id in known_sets:
                stats["skip_local_set"] += 1
                continue
            creator = str(s.get("creator") or "").strip()
            if creator.lower() in EXCLUDED_CREATORS:
                stats["skip_excluded_creator"] += 1
                continue

            title = str(s.get("title") or "").strip()
            artist = str(s.get("artist") or "").strip()
            tags = str(s.get("tags") or "")
            raw_status = s.get("status")
            if isinstance(raw_status, int):
                status_str = status_name_map.get(raw_status, "graveyard")
            else:
                status_str = str(raw_status or "graveyard").lower()
            if status_str not in ("ranked", "approved", "qualified", "loved", "graveyard", "pending"):
                continue

            # Pre-check set-level Vibro / Dan / Rate tags
            if detect_vibro_metadata(title, "", creator):
                stats["skip_vibro_meta"] += 1
                continue

            bms = s.get("beatmaps") or []
            # Rank diffs inside a beatmapset so we keep top 3 diverse high-SR HB/LN diffs max per set
            valid_bms: list[tuple[float, dict[str, Any]]] = []
            for bm in bms:
                if bm.get("mode_int") != 3:
                    continue
                if abs(float(bm.get("cs") or 0.0) - 4.0) > 0.01:
                    continue
                bid = str(bm.get("id") or "").strip()
                if not bid or bid in seen_bids:
                    continue
                dur_sec = float(bm.get("total_length") or 0.0)
                if dur_sec < 45.0 or dur_sec > 360.0:
                    stats["skip_duration"] += 1
                    continue
                sr = float(bm.get("difficulty_rating") or 0.0)
                if sr < 5.1 or sr > 10.6:
                    stats["skip_sr"] += 1
                    continue

                n_cir = int(bm.get("count_circles") or 0)
                n_sli = int(bm.get("count_sliders") or 0)
                n_tot = n_cir + n_sli
                if n_tot < 200:
                    continue
                est_events = n_cir + 2 * n_sli
                if est_events > 7500:
                    stats["skip_too_many_events"] += 1
                    continue

                est_ln_ratio = n_sli / float(max(1, n_tot))
                if est_ln_ratio <= 0.16:
                    stats["skip_rc"] += 1
                    continue
                est_mode = "LN" if est_ln_ratio >= 0.90 else "HB"
                if est_mode == "HB" and not need_hb:
                    continue
                if est_mode == "LN" and not need_ln:
                    continue
                # Pure LN deficit is specifically LN 14.5-16.5 (empirically SR >= 6.8)
                if est_mode == "LN" and sr < 6.6:
                    stats["skip_ln_low_sr"] += 1
                    continue

                version = str(bm.get("version") or "").strip()
                if detect_vibro_metadata(title, version, creator):
                    stats["skip_vibro_meta"] += 1
                    continue
                if is_excluded_dan_or_practice(title, version, creator, duration_sec=dur_sec):
                    stats["skip_dan_marathon"] += 1
                    continue

                # Strict native 1.0x filter: skip explicit non-1.0x rate clones!
                rate_val, has_rate_tag = extract_rate_factor(title, version)
                if has_rate_tag and abs(rate_val - 1.0) > 0.02:
                    stats["skip_rate_mod"] += 1
                    continue

                # Check title+note_count collision against local curated charts
                tn = strip_rate_and_normalize(title)
                if len(tn) >= 4 and (tn, n_tot) in known_title_notes:
                    stats["skip_local_title_notes"] += 1
                    continue

                is_core_status = status_str in ("ranked", "approved", "qualified", "loved")
                is_tourn = detect_tournament_trait(title, version, creator) or any(
                    k in tags.lower() for k in ("mwc", "4kwc", "omln", "ln cup", "tournament")
                )
                is_known_mapper = creator.lower() in mapper_set

                # Priority score: high-quality native 1.0x HB/LN 10-16.5 sweet spot (biggest deficits are SR 6.2-9.2!)
                prio = 0.0
                if is_core_status:
                    prio += 40.0
                if is_tourn:
                    prio += 25.0
                if is_known_mapper:
                    prio += 20.0
                if 6.3 <= sr <= 9.2:
                    prio += 28.0  # direct hit on HB_LN_12.25_14.5, HB_LN_14.5_16.5, LN_14.5_16.5
                elif 5.4 <= sr < 6.3:
                    prio += 14.0  # direct hit on HB_LN_10_12.25
                if est_mode == "HB" and 0.25 <= est_ln_ratio <= 0.85:
                    prio += 10.0
                elif est_mode == "LN" and sr >= 7.0:
                    prio += 18.0

                valid_bms.append(
                    (
                        prio,
                        {
                            "beatmap_id": bid,
                            "beatmapset_id": set_id,
                            "artist": artist,
                            "title": title,
                            "version": version,
                            "creator": creator,
                            "status": status_str,
                            "star_rating": round(sr, 4),
                            "length_ms": int(round(dur_sec * 1000.0)),
                            "est_notes": n_tot,
                            "est_ln_ratio": round(est_ln_ratio, 4),
                            "est_mode": est_mode,
                            "is_tournament": bool(is_tourn),
                            "is_ln_pack": is_whitelisted_ln_pack(title, version, creator, duration_sec=dur_sec),
                            "priority": round(prio, 2),
                        },
                    )
                )

            valid_bms.sort(key=lambda x: (-x[0], -x[1]["star_rating"]))
            for _, cand in valid_bms[:3]:
                if per_set_count[set_id] >= 3:
                    break
                seen_bids.add(cand["beatmap_id"])
                per_set_count[set_id] += 1
                candidates.append(cand)

        pbar.set_postfix(cands=len(candidates), dup_set=stats["skip_local_set"], rc=stats["skip_rc"])

    candidates.sort(key=lambda c: (-c["priority"], -c["star_rating"], c["beatmap_id"]))
    print(f"[Phase 0] Discovered {len(candidates)} unique 4K HB/LN native-1.0x candidates | filter stats={dict(stats)}")
    return candidates


def _fetch_one_osu(cand: dict[str, Any], osu_cache_dir: Path) -> tuple[dict[str, Any], Path | None]:
    bid = cand["beatmap_id"]
    out_p = osu_cache_dir / f"{bid}.osu"
    if out_p.exists() and out_p.stat().st_size > 200:
        return cand, out_p

    for url in (
        f"https://osu.direct/api/osu/{bid}",
        f"https://catboy.best/osu/{bid}",
    ):
        raw = _http_get_bytes(url, timeout=20.0, retries=2)
        if raw and b"[HitObjects]" in raw and len(raw) > 200:
            tmp = out_p.with_suffix(".osu.tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, out_p)
            return cand, out_p
    return cand, None


def _run_mma_wave(
    items: list[tuple[dict[str, Any], Path, str]],
    mma_dir: Path,
    tmp_dir: Path,
    workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    if not items:
        return {}
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_jsonl = tmp_dir / "sup_mma_in.jsonl"
    out_jsonl = tmp_dir / "sup_mma_out.jsonl"
    with in_jsonl.open("w", encoding="utf-8") as f:
        for cand, osu_path, oh in items:
            f.write(
                json.dumps(
                    {
                        "beatmap_id": cand["beatmap_id"],
                        "osu_hash": oh,
                        "osu_path": str(osu_path),
                        "title": cand["title"],
                        "version": cand["version"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    cmd = [
        "node",
        str(DEFAULT_MMA_BRIDGE),
        "--mma-dir",
        str(mma_dir),
        "--input-jsonl",
        str(in_jsonl),
        "--output-jsonl",
        str(out_jsonl),
    ]
    if workers is not None and workers >= 1:
        cmd.extend(["--workers", str(workers)])
    subprocess.run(cmd, check=True)

    res: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                oh = str(rec.get("osu_hash", ""))
                if oh:
                    res[oh] = rec
    return res


def _parse_audio_filename_from_osu(osu_text: str) -> str:
    for line in osu_text.splitlines():
        s = line.strip()
        if s.lower().startswith("audiofilename:"):
            return s.split(":", 1)[1].strip()
    return ""


def _download_and_extract_set(
    set_id: str,
    accepted_charts: list[dict[str, Any]],
    osz_cache_dir: Path,
    extracted_dir: Path,
) -> list[dict[str, Any]]:
    """Phase B: Download .osz for one accepted beatmapset and extract matched .osu + audio."""
    osz_path = osz_cache_dir / f"{set_id}.osz"
    if not (osz_path.exists() and osz_path.stat().st_size > 10_000 and zipfile.is_zipfile(osz_path)):
        downloaded = False
        for url in (
            f"https://osu.direct/api/d/{set_id}",
            f"https://catboy.best/d/{set_id}",
        ):
            raw = _http_get_bytes(url, timeout=60.0, retries=3)
            if raw and len(raw) > 10_000 and raw[:2] == b"PK":
                tmp = osz_path.with_suffix(".osz.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, osz_path)
                if zipfile.is_zipfile(osz_path):
                    downloaded = True
                    break
        if not downloaded:
            return []

    out_set_dir = extracted_dir / set_id
    out_set_dir.mkdir(parents=True, exist_ok=True)
    ready: list[dict[str, Any]] = []

    try:
        with zipfile.ZipFile(osz_path, "r") as zf:
            names = zf.namelist()
            lower_map = {n.lower(): n for n in names}
            basename_map = {Path(n).name.lower(): n for n in names}

            # Index all .osu entries in this .osz by sha256 and by BeatmapID
            osu_by_hash: dict[str, tuple[str, bytes]] = {}
            osu_by_bid: dict[str, tuple[str, bytes]] = {}
            osu_by_ver: dict[str, tuple[str, bytes]] = {}
            for name in names:
                if not name.lower().endswith(".osu"):
                    continue
                data = zf.read(name)
                h = _sha256_bytes(data)
                osu_by_hash[h] = (name, data)
                txt = data.decode("utf-8", errors="ignore")
                m_bid = re.search(r"^BeatmapID\s*:\s*(\d+)", txt, re.MULTILINE)
                if m_bid:
                    osu_by_bid[m_bid.group(1)] = (name, data)
                m_ver = re.search(r"^Version\s*:\s*(.+)$", txt, re.MULTILINE)
                if m_ver:
                    osu_by_ver[m_ver.group(1).strip().lower()] = (name, data)

            extracted_audio_cache: dict[str, tuple[Path, str]] = {}
            for ch in accepted_charts:
                oh = ch["osu_hash"]
                bid = ch["beatmap_id"]
                ver_low = ch["version"].strip().lower()
                matched = osu_by_hash.get(oh) or osu_by_bid.get(bid) or osu_by_ver.get(ver_low)
                if matched is None:
                    continue
                _, osu_bytes = matched
                actual_oh = _sha256_bytes(osu_bytes)
                osu_text = osu_bytes.decode("utf-8", errors="ignore")
                aud_rel = _parse_audio_filename_from_osu(osu_text)
                if not aud_rel:
                    continue

                aud_zip_name = (
                    lower_map.get(aud_rel.replace("\\", "/").lower())
                    or basename_map.get(Path(aud_rel).name.lower())
                )
                if aud_zip_name is None:
                    # Fallback: if there is exactly 1 audio file in the .osz
                    audio_cands = [n for n in names if Path(n).suffix.lower() in AUDIO_EXTS]
                    if len(audio_cands) == 1:
                        aud_zip_name = audio_cands[0]
                    else:
                        continue

                ext = Path(aud_zip_name).suffix.lower()
                if ext not in AUDIO_EXTS:
                    continue

                if aud_zip_name not in extracted_audio_cache:
                    aud_bytes = zf.read(aud_zip_name)
                    if len(aud_bytes) < 50_000:
                        continue
                    ah = _sha256_bytes(aud_bytes)
                    aud_out = out_set_dir / f"{ah}{ext}"
                    if not aud_out.exists():
                        aud_out.write_bytes(aud_bytes)
                    extracted_audio_cache[aud_zip_name] = (aud_out, ah)

                aud_out, ah = extracted_audio_cache[aud_zip_name]
                osu_out = out_set_dir / f"{actual_oh}.osu"
                if not osu_out.exists():
                    osu_out.write_bytes(osu_bytes)

                rec = dict(ch)
                rec["osu_hash"] = actual_oh
                rec["audio_hash"] = ah
                rec["osu_abs_path"] = str(osu_out)
                rec["audio_abs_path"] = str(aud_out)
                rec["osu_rel_path"] = f"supplement/{set_id}/{actual_oh}.osu"
                rec["audio_rel_path"] = f"supplement/{set_id}/{ah}{ext}"
                ready.append(rec)
    except Exception:
        return []

    return ready


def crawl_hb_ln_supplement(
    *,
    catalog_path: Path,
    manifest_path: Path | None,
    audit_report_path: Path | None,
    out_dir: Path,
    mma_dir: Path,
    mma_cache_path: Path,
    buffer_ratio: float = 0.20,
    max_osu_fetch: int = 1200,
    wave_size: int = 140,
    ln_dan_max: float = 16.6,
    concurrency: int = 4,
    mma_workers: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    osu_cache_dir = out_dir / "osu_cache"
    osz_cache_dir = out_dir / "osz_cache"
    extracted_dir = out_dir / "extracted"
    tmp_dir = out_dir / "_tmp"
    for d in (osu_cache_dir, osz_cache_dir, extracted_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    known_sets, known_bids, known_hashes, known_title_notes = _load_local_dedup_sets(catalog_path, manifest_path)
    print(
        f"[Dedup Index] Loaded local guardrails: {len(known_sets)} beatmapsets, "
        f"{len(known_bids)} beatmaps, {len(known_hashes)} osu_hashes, {len(known_title_notes)} title+note keys."
    )

    quotas = _load_target_quotas(audit_report_path, buffer_ratio=buffer_ratio)
    if not quotas:
        print("[Crawl] All HB/LN bins have 0 deficit — nothing to crawl!")
        return {"quotas": {}, "accepted_count": 0, "ready_count": 0}

    print(f"[Target Quotas] Native 1.0x HB/LN bins to fill (with {int(buffer_ratio*100)}% val buffer): {quotas}")
    need_hb = any(k.startswith("HB_LN_") for k in quotas)
    need_ln = any(k.startswith("LN_") for k in quotas)

    candidates = _discover_candidates(
        known_sets=known_sets,
        known_bids=known_bids,
        known_title_notes=known_title_notes,
        need_hb=need_hb,
        need_ln=need_ln,
        max_candidates=max(max_osu_fetch + 250, 1400),
    )

    remaining = dict(quotas)
    accepted: list[dict[str, Any]] = []
    accepted_hashes: set[str] = set(known_hashes)
    accepted_title_notes: set[tuple[str, int]] = set(known_title_notes)
    accepted_per_set: Counter[str] = Counter()
    mma_records_to_append: list[dict[str, Any]] = []
    reject_stats: Counter[str] = Counter()

    # Phase A: Fetch .osu in polite waves, physics-filter, batch MMA + Etterna, fill quotas
    fetched_total = 0
    for start in range(0, min(len(candidates), max_osu_fetch), wave_size):
        if sum(remaining.values()) <= 0:
            print("[Phase A] All target HB/LN quotas completely filled! Stopping Phase A early.")
            break
        wave = candidates[start : start + wave_size]
        fetched_total += len(wave)

        osu_ready: list[tuple[dict[str, Any], Path, str]] = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_fetch_one_osu, c, osu_cache_dir) for c in wave]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Phase A Wave {start // wave_size + 1} (.osu)"):
                cand, osu_path = fut.result()
                if osu_path is None:
                    reject_stats["osu_download_failed"] += 1
                    continue
                oh = _sha256_file(osu_path)
                if oh in accepted_hashes:
                    reject_stats["dup_hash"] += 1
                    continue
                try:
                    bm = parse_osu_file(osu_path, require_mania=True)
                except Exception:
                    reject_stats["osu_parse_error"] += 1
                    continue
                if bm.keycount != 4 or len(bm.notes) < 200:
                    reject_stats["bad_keycount_or_notes"] += 1
                    continue
                ev_times: set[int] = set()
                for n in bm.notes:
                    ev_times.add(int(n.start_time_ms))
                    if n.is_ln and n.end_time_ms > n.start_time_ms:
                        ev_times.add(int(n.end_time_ms))
                if len(ev_times) > 7500:
                    reject_stats["too_many_events"] += 1
                    continue

                total_n = len(bm.notes)
                n_ln = sum(1 for n in bm.notes if n.is_ln)
                ln_ratio = n_ln / float(max(1, total_n))
                if ln_ratio <= 0.15:
                    reject_stats["parsed_rc"] += 1
                    continue

                # Physics quality gates: hand balance <= 4.5%, micro-LN <40ms <= 2.5%, Layer-4 Vibro wall
                l_hits = sum(1 for n in bm.notes if n.lane < 2)
                hand_imb = abs(l_hits - (total_n - l_hits)) / float(max(1, total_n))
                if hand_imb > 0.045:
                    reject_stats["hand_imbalance"] += 1
                    continue
                micro_ln = sum(1 for n in bm.notes if n.is_ln and n.duration_ms < 40) / float(max(1, n_ln))
                if micro_ln > 0.025:
                    reject_stats["micro_ln"] += 1
                    continue
                is_wall, _ = detect_vibro_physics_wall(bm.notes, keycount=4)
                if is_wall:
                    reject_stats["vibro_physics"] += 1
                    continue

                tn = strip_rate_and_normalize(cand["title"])
                if len(tn) >= 4 and (tn, total_n) in accepted_title_notes:
                    reject_stats["dup_title_notes"] += 1
                    continue

                cand["_bm_notes"] = total_n
                cand["_bm_ln_ratio"] = ln_ratio
                cand["_bm_hb_ratio"] = compute_hb_row_ratio(bm.notes)
                cand["_osu_path"] = osu_path
                cand["_osu_hash"] = oh
                osu_ready.append((cand, osu_path, oh))

        if not osu_ready:
            continue

        mma_wave = _run_mma_wave(osu_ready, mma_dir=mma_dir, tmp_dir=tmp_dir, workers=mma_workers)

        for cand, osu_path, oh in osu_ready:
            if sum(remaining.values()) <= 0:
                break
            mma = mma_wave.get(oh)
            if not mma or not mma.get("ok"):
                reject_stats["mma_failed"] += 1
                continue

            try:
                bm = parse_osu_file(osu_path, require_mania=True)
            except Exception:
                continue

            is_vibro, _ = detect_vibro_4layer(
                title=cand["title"],
                version=cand["version"],
                creator=cand["creator"],
                mma_metrics=mma,
                notes=bm.notes,
                keycount=4,
            )
            if is_vibro:
                reject_stats["vibro_4layer"] += 1
                continue

            ln_ratio = cand["_bm_ln_ratio"]
            mode_v3 = normalize_mode_v3(ln_ratio, mma.get("mode_tag_v3"))
            if mode_v3 not in ("HB", "LN"):
                reject_stats["mma_mode_rc"] += 1
                continue

            ln_dan = mma.get("ln_dan_numeric")
            rc_dan = mma.get("rc_dan_numeric")
            if ln_dan is None:
                rc_p, ln_p = parse_dual_dan_label(mma.get("dan_label"), mma.get("dan_numeric"), ln_ratio)
                rc_dan = rc_dan if rc_dan is not None else rc_p
                ln_dan = ln_p
            if ln_dan is None or not (1.0 <= float(ln_dan) <= ln_dan_max):
                reject_stats["ln_dan_out_of_range"] += 1
                continue

            bname = _bin_name_for_hb_ln(mode_v3, float(ln_dan))
            if remaining.get(bname, 0) <= 0:
                reject_stats[f"quota_full::{bname}"] += 1
                continue

            set_id = cand["beatmapset_id"]
            if accepted_per_set[set_id] >= 3:
                reject_stats["max_per_set"] += 1
                continue

            remaining[bname] -= 1
            accepted_per_set[set_id] += 1
            accepted_hashes.add(oh)
            tn = strip_rate_and_normalize(cand["title"])
            if len(tn) >= 4:
                for dn in (-1, 0, 1):
                    accepted_title_notes.add((tn, cand["_bm_notes"] + dn))

            rec = {
                "beatmap_id": cand["beatmap_id"],
                "beatmapset_id": set_id,
                "osu_hash": oh,
                "artist": cand["artist"],
                "title": cand["title"],
                "version": cand["version"],
                "creator": cand["creator"],
                "status": cand["status"],
                "star_rating": cand["star_rating"],
                "length_ms": cand["length_ms"],
                "is_tournament": cand["is_tournament"],
                "is_ln_pack": cand["is_ln_pack"],
                "mode_tag": mode_v3,
                "ln_dan": float(ln_dan),
                "rc_dan": float(rc_dan) if rc_dan is not None else None,
                "target_bin": bname,
            }
            accepted.append(rec)
            mma_records_to_append.append(mma)

        print(
            f"[Wave {start // wave_size + 1}] accepted={len(accepted)} | "
            f"remaining={ {k: v for k, v in remaining.items() if v > 0} }"
        )

    # Append MMA v3 results to shared upload cache so curate_v3_dataset.py skips recomputing them!
    if mma_records_to_append and mma_cache_path.parent.exists():
        with mma_cache_path.open("a", encoding="utf-8") as f:
            for m in mma_records_to_append:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    # Phase B: Download .osz ONLY for accepted beatmapsets and extract matched .osu + audio
    by_set: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in accepted:
        by_set[rec["beatmapset_id"]].append(rec)

    print(f"\n[Phase B] Downloading {len(by_set)} accepted .osz packages for {len(accepted)} charts...")
    ready_charts: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(3, concurrency)) as pool:
        futs = {
            pool.submit(_download_and_extract_set, sid, rows, osz_cache_dir, extracted_dir): sid
            for sid, rows in sorted(by_set.items())
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Phase B (.osz download & extract)"):
            res = fut.result()
            ready_charts.extend(res)

    ready_by_bin = Counter(r["target_bin"] for r in ready_charts)
    ready_by_status = Counter(r["status"] for r in ready_charts)
    summary = {
        "quotas_requested": quotas,
        "remaining_unfilled": {k: v for k, v in remaining.items() if v > 0},
        "candidates_discovered": len(candidates),
        "osu_fetched": fetched_total,
        "accepted_phase_a": len(accepted),
        "ready_phase_b": len(ready_charts),
        "unique_beatmapsets_downloaded": len({r["beatmapset_id"] for r in ready_charts}),
        "ready_by_bin": dict(ready_by_bin),
        "ready_by_status": dict(ready_by_status),
        "reject_stats": dict(reject_stats),
    }

    out_manifest = out_dir / "supplement_manifest.json"
    out_manifest.write_text(
        json.dumps({"summary": summary, "charts": ready_charts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[Supplement Crawler] Saved -> {out_manifest}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Crawl & filter missing native 1.0x 4K HB/LN (LN 10-16.5) maps.")
    ap.add_argument("--catalog", type=Path, default=Path(r"E:\liquid_mania_colab_upload\catalog_4k.json"))
    ap.add_argument("--manifest", type=Path, default=Path(r"E:\liquid_mania_colab_upload\v3_curation_manifest.json"))
    ap.add_argument("--audit-report", type=Path, default=Path(r"E:\liquid_mania_colab_upload\v3_gate1_audit_report.json"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"E:\liquid_mania_colab_upload\supplement_hb_ln"))
    ap.add_argument("--mma-dir", type=Path, default=Path(r"E:\liquid_mania_4k_shards\_deps\osumania_map_analyser"))
    ap.add_argument("--mma-cache", type=Path, default=Path(r"E:\liquid_mania_colab_upload\_tmp\mma_v3_output.jsonl"))
    ap.add_argument("--buffer-ratio", type=float, default=0.20)
    ap.add_argument("--max-osu-fetch", type=int, default=1400)
    ap.add_argument("--wave-size", type=int, default=140)
    ap.add_argument("--ln-dan-max", type=float, default=16.6)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--mma-workers", type=int, default=12)
    args = ap.parse_args()

    crawl_hb_ln_supplement(
        catalog_path=args.catalog,
        manifest_path=args.manifest,
        audit_report_path=args.audit_report,
        out_dir=args.out_dir,
        mma_dir=args.mma_dir,
        mma_cache_path=args.mma_cache,
        buffer_ratio=args.buffer_ratio,
        max_osu_fetch=args.max_osu_fetch,
        wave_size=args.wave_size,
        ln_dan_max=args.ln_dan_max,
        concurrency=args.concurrency,
        mma_workers=args.mma_workers,
    )


if __name__ == "__main__":
    main()
