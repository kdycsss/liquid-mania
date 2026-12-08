"""Interactive Section Segmentation, NPS, FFT & Per-Section MMA Pattern Inspector (v4.3).

Lightweight standalone FastAPI utility (default http://127.0.0.1:7861) for visually auditing
SongFormer 8-class macro-structure, barline/SSM snapping, EDM Breakdown+Drop sub-splitting,
explicit REST detection, per-section MMA pattern labels, human NPS curves, and multi-band
audio FFT curves with click-to-play / loop-section audio playback.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pyarrow.parquet as pq
import uvicorn

from liquid_mania.v4.audio_ssm import compute_audio_ssm, extract_shared_100hz_features
from liquid_mania.v4.dataset.audio_loader import decode_bytes_mono_48k
from liquid_mania.v4.dataset.build_sidecar import (
    _DEFAULT_MMA_BRIDGE,
    derive_v43_hierarchical_style_with_reason,
)
from liquid_mania.v4.dataset.section_labeling import label_refined_sections_with_mma
from liquid_mania.v4.structure import (
    STRUCTURE_LABELS,
    StructureFeatures,
    compute_nps_curve,
    refine_sections_edm_safe,
)
from liquid_mania.v4.timing.interface import BeatGrid, RedLine

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_EDM_RE = re.compile(
    r"camellia|kobaryo|t\+pazolite|frums|silentroom|grimoire|hardcore|dubstep|"
    r"hardstyle|frenchcore|speedcore|edm|drop|laur|xi\b|usao|sakuzyo|blacklolita|riran|lapix|aran|psyqui",
    re.IGNORECASE,
)


def _downsample_100hz_to_curve(arr: np.ndarray, times_ms: np.ndarray, step_sec: float = 0.1) -> tuple[list[float], list[float]]:
    """Downsample 100 Hz 1D array to ~10 Hz list rounded to 2 decimals for compact JSON."""
    if arr.size == 0 or times_ms.size == 0:
        return [], []
    dur_s = float(times_ms[-1]) / 1000.0
    n_out = max(1, int(math.floor(dur_s / step_sec)) + 1)
    t_out = np.arange(n_out, dtype=np.float64) * step_sec
    t_src = times_ms.astype(np.float64) / 1000.0
    vals = np.interp(t_out, t_src, arr.astype(np.float64))
    return [round(float(t), 2) for t in t_out], [round(float(v), 2) for v in vals]


def _compute_fft_bands_and_mel24(
    mel_64: np.ndarray,
    frame_rms_db: np.ndarray,
    times_ms: np.ndarray,
    *,
    curve_step_sec: float = 0.1,
    spec_step_sec: float = 0.25,
) -> dict[str, Any]:
    """Derive Low/Mid/High FFT energy curves (10 Hz) + compact 24-band spectrogram (4 Hz) from SharedSpectralFeatures."""
    if mel_64.shape[0] == 0 or times_ms.size == 0:
        return {
            "times_sec": [],
            "rms_db": [],
            "fft_low": [],
            "fft_mid": [],
            "fft_high": [],
            "spec_times_sec": [],
            "spec_mel24_u8": [],
        }

    # Slaney 64-mel spans 30 Hz..18 kHz:
    # bins 0..11 ≈ 30..250 Hz (Sub/Kick/Bass), bins 12..39 ≈ 250..2500 Hz (Vocals/Synth/Mid), bins 40..63 ≈ 2.5k..18k Hz (Hi-hat/Bright)
    low_100 = np.mean(mel_64[:, :12], axis=1)
    mid_100 = np.mean(mel_64[:, 12:40], axis=1)
    high_100 = np.mean(mel_64[:, 40:], axis=1)

    # Normalize each band smoothly to [0, 1] via robust P5..P98 percentiles for crisp visual comparison
    def _norm01(x: np.ndarray) -> np.ndarray:
        lo = float(np.percentile(x, 5))
        hi = float(np.percentile(x, 98))
        if hi <= lo + 1e-4:
            return np.zeros_like(x, dtype=np.float32)
        return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    t_c, rms_c = _downsample_100hz_to_curve(frame_rms_db, times_ms, step_sec=curve_step_sec)
    _, low_c = _downsample_100hz_to_curve(_norm01(low_100), times_ms, step_sec=curve_step_sec)
    _, mid_c = _downsample_100hz_to_curve(_norm01(mid_100), times_ms, step_sec=curve_step_sec)
    _, high_c = _downsample_100hz_to_curve(_norm01(high_100), times_ms, step_sec=curve_step_sec)

    # Compact 24-band Log-Mel spectrogram at ~4 Hz for optional canvas heatmap backdrop
    dur_s = float(times_ms[-1]) / 1000.0
    n_spec = max(1, min(1400, int(math.floor(dur_s / spec_step_sec)) + 1))
    spec_t = np.linspace(0.0, dur_s, n_spec, dtype=np.float64)
    src_idx = np.clip(np.searchsorted(times_ms / 1000.0, spec_t), 0, mel_64.shape[0] - 1)
    mel_sub = mel_64[src_idx]  # (n_spec, 64)
    # Pool 64 mel bands -> 24 bands (split into 24 nearly-equal bins)
    band_edges = np.linspace(0, 64, 25, dtype=np.int32)
    mel24 = np.empty((n_spec, 24), dtype=np.float32)
    for b in range(24):
        b0, b1 = int(band_edges[b]), max(int(band_edges[b]) + 1, int(band_edges[b + 1]))
        mel24[:, b] = np.mean(mel_sub[:, b0:b1], axis=1)
    s_lo = float(np.percentile(mel24, 5))
    s_hi = float(np.percentile(mel24, 99))
    mel24_u8 = np.clip((mel24 - s_lo) / max(s_hi - s_lo, 1e-4) * 255.0, 0, 255).astype(np.uint8)

    return {
        "times_sec": t_c,
        "rms_db": rms_c,
        "fft_low": low_c,
        "fft_mid": mid_c,
        "fft_high": high_c,
        "spec_times_sec": [round(float(t), 2) for t in spec_t],
        "spec_n_bins": 24,
        "spec_mel24_u8": mel24_u8.reshape(-1).tolist(),
    }


class SectionInspectorService:
    """Read-only inspector backend serving canonical charts, audio bytes, and real-time section analysis."""

    def __init__(
        self,
        *,
        canonical_dir: Path,
        webdataset_dir: Path,
        structure_dir: Path,
        mma_dir: Path = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"),
        mma_bridge: Path = _DEFAULT_MMA_BRIDGE,
        cache_size: int = 32,
    ) -> None:
        self.canonical_dir = Path(canonical_dir)
        self.webdataset_dir = Path(webdataset_dir)
        self.structure_dir = Path(structure_dir)
        self.mma_dir = Path(mma_dir)
        self.mma_bridge = Path(mma_bridge)
        self._cache_size = max(4, int(cache_size))
        self._analysis_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

        # Load audio_index.parquet
        idx_path = self.webdataset_dir / "audio_index.parquet"
        if idx_path.is_file():
            self._audio_index = {
                str(r["audio_sha256"]): r for r in pq.read_table(idx_path).to_pylist()
            }
        else:
            self._audio_index = {}

        # Scan available SongFormer .npz caches
        self._sf_shas: set[str] = set()
        if self.structure_dir.is_dir():
            for fp in self.structure_dir.glob("*.npz"):
                self._sf_shas.add(fp.stem)

        # Load chart/sidecar/mma metadata cleanly
        charts_tbl = pq.read_table(
            self.canonical_dir / "charts.parquet",
            columns=[
                "chart_id",
                "audio_sha256",
                "split",
                "source_tier",
                "duration_sec",
                "note_count",
                "ln_ratio",
                "overall_difficulty",
                "hp_drain_rate",
                "title",
                "artist",
                "creator",
                "version",
            ],
        )
        sidecar_by_id = {
            str(r["chart_id"]): r
            for r in pq.read_table(
                self.canonical_dir / "sidecar_v4.parquet",
                columns=["chart_id", "sunny_sr", "dan_tier", "is_vibro_spam", "chart_mode_v4", "tags"],
            ).to_pylist()
        }
        mma_raw_by_id = {
            str(r["chart_id"]): r
            for r in pq.read_table(
                self.canonical_dir / "mma_raw_v4.parquet",
                columns=["chart_id", "dominant_bpm", "subtype_20d_json", "etterna_8d_json"],
            ).to_pylist()
        }
        pat_path = self.canonical_dir / "mma_patterns_v4_3.parquet"
        pat_by_id = (
            {str(r["chart_id"]): r for r in pq.read_table(pat_path).to_pylist()}
            if pat_path.is_file()
            else {}
        )

        self._charts_by_id: dict[str, dict[str, Any]] = {}
        self._chart_list: list[dict[str, Any]] = []

        for ch in charts_tbl.to_pylist():
            cid = str(ch["chart_id"])
            sha = str(ch["audio_sha256"])
            sc = sidecar_by_id.get(cid)
            if sc is None:
                continue
            mode = str(sc["chart_mode_v4"])
            if mode not in ("PURE_RC", "DECO_LN") or bool(sc["is_vibro_spam"]):
                continue
            if sha not in self._audio_index:
                continue

            mr = mma_raw_by_id.get(cid) or {}
            pt = pat_by_id.get(cid) or {}
            ett_8d = None
            if isinstance(mr.get("etterna_8d_json"), str) and mr["etterna_8d_json"].strip():
                try:
                    ett_8d = json.loads(mr["etterna_8d_json"])
                except json.JSONDecodeError:
                    ett_8d = None

            sub_20d = None
            if isinstance(mr.get("subtype_20d_json"), str) and mr["subtype_20d_json"].strip():
                try:
                    sub_20d = json.loads(mr["subtype_20d_json"])
                except json.JSONDecodeError:
                    sub_20d = None

            if pt.get("ok"):
                cond, _ = derive_v43_hierarchical_style_with_reason(
                    rc_major=pt.get("rc_major"),
                    rc_subtype=pt.get("rc_subtype"),
                    rc_mixed=bool(pt.get("rc_mixed")),
                    rc_category=pt.get("rc_category"),
                    source_tier=str(ch["source_tier"]),
                    etterna_8d=ett_8d,
                    subtype_20d=sub_20d,
                    title=str(ch["title"]),
                    version=str(ch["version"]),
                )
            else:
                from liquid_mania.v4.dataset.schema import StyleCondition

                cond = StyleCondition()

            haystack = f"{ch['artist']} {ch['title']} {ch['version']}"
            entry = {
                "chart_id": cid,
                "audio_sha256": sha,
                "split": str(ch["split"]),
                "source_tier": str(ch["source_tier"]),
                "duration_sec": round(float(ch["duration_sec"]), 2),
                "note_count": int(ch["note_count"]),
                "ln_ratio": round(float(ch["ln_ratio"]), 4),
                "overall_difficulty": float(ch["overall_difficulty"]),
                "hp_drain_rate": float(ch["hp_drain_rate"]),
                "artist": str(ch["artist"]),
                "title": str(ch["title"]),
                "creator": str(ch["creator"]),
                "version": str(ch["version"]),
                "sunny_sr": round(float(sc["sunny_sr"]), 2),
                "dan_tier": sc["dan_tier"],
                "chart_mode_v4": mode,
                "dominant_bpm": round(float(mr.get("dominant_bpm") or 0.0), 1),
                "etterna_8d": ett_8d,
                "mma_rc_category": pt.get("rc_category") or "",
                "v43_major": cond.major,
                "v43_subtype": cond.subtype,
                "v43_tech": cond.tech,
                "v43_label": cond.to_label_str(),
                "has_structure": sha in self._sf_shas,
                "is_edm": bool(_EDM_RE.search(haystack)),
            }
            self._charts_by_id[cid] = entry
            self._chart_list.append(entry)

        # Sort so SongFormer-cached songs come first, then EDM / ranked / high-quality
        self._chart_list.sort(
            key=lambda r: (
                not r["has_structure"],
                not r["is_edm"],
                r["artist"].lower(),
                r["title"].lower(),
                r["chart_id"],
            )
        )

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "structure_cached_songs": len(self._sf_shas),
            "rc_charts_with_audio": len(self._chart_list),
            "rc_charts_with_structure": sum(1 for r in self._chart_list if r["has_structure"]),
        }

    def list_charts(
        self,
        *,
        q: str = "",
        has_sf_only: bool = True,
        major: str = "",
        tier: str = "",
        edm_only: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        ql = q.strip().lower()
        out: list[dict[str, Any]] = []
        for r in self._chart_list:
            if has_sf_only and not r["has_structure"]:
                continue
            if edm_only and not r["is_edm"]:
                continue
            if major and (r["v43_major"] or "auto") != major:
                continue
            if tier and r["source_tier"] != tier:
                continue
            if ql:
                hay = f"{r['artist']} {r['title']} {r['version']} {r['chart_id']} {r['v43_label']}".lower()
                if ql not in hay:
                    continue
            out.append({k: v for k, v in r.items() if k != "etterna_8d"})
            if len(out) >= limit:
                break
        return out

    def read_audio_bytes(self, audio_sha256: str) -> tuple[bytes, str]:
        row = self._audio_index.get(audio_sha256)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Audio not found: {audio_sha256}")
        shard_path = self.webdataset_dir / str(row["shard_name"])
        if not shard_path.is_file():
            raise HTTPException(status_code=404, detail=f"Audio shard missing: {row['shard_name']}")
        with open(shard_path, "rb") as fh:
            fh.seek(int(row["offset_bytes"]))
            data = fh.read(int(row["size_bytes"]))
        codec = str(row.get("codec") or "opus").lower()
        mime = "audio/ogg" if codec in ("opus", "ogg") else ("audio/mpeg" if codec == "mp3" else "application/octet-stream")
        return data, mime

    def analyze_chart(self, chart_id: str) -> dict[str, Any]:
        meta = self._charts_by_id.get(chart_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"Chart not found: {chart_id}")

        if chart_id in self._analysis_cache:
            self._analysis_cache.move_to_end(chart_id)
            return self._analysis_cache[chart_id]

        # 1. Load ground-truth notes & timing points via predicate pushdown
        ev_path = self.canonical_dir / f"events_{meta['split']}.parquet"
        ev_tbl = pq.read_table(
            ev_path,
            columns=["start_time_ms", "end_time_ms", "lane", "is_ln"],
            filters=[("chart_id", "=", chart_id)],
        )
        notes: list[tuple[float, float, int, bool]] = [
            (float(st), float(et), int(ln), bool(iln))
            for st, et, ln, iln in zip(
                ev_tbl["start_time_ms"].to_pylist(),
                ev_tbl["end_time_ms"].to_pylist(),
                ev_tbl["lane"].to_pylist(),
                ev_tbl["is_ln"].to_pylist(),
            )
        ]
        note_times_sec = np.asarray([n[0] / 1000.0 for n in notes], dtype=np.float64)

        tp_tbl = pq.read_table(
            self.canonical_dir / "timing_points.parquet",
            filters=[("chart_id", "=", chart_id)],
        )
        tp_rows = sorted(tp_tbl.to_pylist(), key=lambda r: int(r["tp_order"]))
        tp_tuples = [
            (
                float(r["time_ms"]),
                float(r["beat_length_ms"]),
                int(r["meter"]),
                int(r["sample_set"]),
                int(r["sample_index"]),
                int(r["volume"]),
                bool(r["uninherited"]),
                int(r["effects"]),
            )
            for r in tp_rows
        ]

        # Build BeatGrid from uninherited redlines
        redlines: list[RedLine] = []
        last_t = -1e18
        for r in tp_rows:
            if not bool(r["uninherited"]):
                continue
            bl = float(r["beat_length_ms"])
            t_ms = float(r["time_ms"])
            if not (math.isfinite(bl) and math.isfinite(t_ms) and bl >= 30.0):
                continue
            meter = max(1, int(r["meter"] or 4))
            if t_ms <= last_t:
                if redlines:
                    redlines[-1] = RedLine(time_ms=last_t, bpm=60000.0 / bl, meter=meter)
                continue
            redlines.append(RedLine(time_ms=t_ms, bpm=60000.0 / bl, meter=meter))
            last_t = t_ms
        if not redlines:
            redlines = [RedLine(time_ms=0.0, bpm=120.0, meter=4)]
        beat_grid = BeatGrid(redlines)

        # 2. Decode audio -> 100 Hz shared STFT (FFT curves + Mel24 spectrogram) + Audio-SSM bar novelty
        raw_audio, _ = self.read_audio_bytes(meta["audio_sha256"])
        wav_48k = decode_bytes_mono_48k(raw_audio)
        duration_sec = max(float(wav_48k.size) / 48000.0, float(meta["duration_sec"]))

        spec = extract_shared_100hz_features(wav_48k, sample_rate=48000)
        ssm = compute_audio_ssm(wav_48k, beat_grid, sample_rate=48000, spectral=spec)

        n_bars = beat_grid.num_bars(duration_sec * 1000.0)
        bar_times_sec = np.asarray(
            [beat_grid.bar_bounds_ms(b)[0] / 1000.0 for b in range(n_bars)],
            dtype=np.float64,
        )
        bar_novelty = ssm.novelty[:n_bars] if ssm.novelty.size >= n_bars else np.zeros(n_bars, dtype=np.float32)

        fft_payload = _compute_fft_bands_and_mel24(
            spec.mel_64,
            spec.frame_rms_db,
            spec.times_ms,
        )

        # 3. Compute human chart NPS curves (1.0s sharp curve + 2.0s EDM-split curve)
        nps_t, nps_1s, active_med_nps = compute_nps_curve(note_times_sec, duration_sec, step_sec=0.25, win_sec=1.0)
        _, nps_2s, _ = compute_nps_curve(note_times_sec, duration_sec, step_sec=0.25, win_sec=2.0)

        # 4. Load real SongFormer StructureFeatures (if cached) -> EDM-safe refinement -> Per-section MMA!
        npz_path = self.structure_dir / f"{meta['audio_sha256']}.npz"
        sf_payload: dict[str, Any] | None = None
        refined_dicts: list[dict[str, Any]] = []

        if npz_path.is_file():
            sf = StructureFeatures.load_npz(npz_path)
            refined = refine_sections_edm_safe(
                sf,
                note_times_sec=note_times_sec,
                bar_times_sec=bar_times_sec,
                bar_novelty=bar_novelty,
                frame_rms_db=spec.frame_rms_db,
                rms_step_sec=0.01,
                min_section_sec=4.0,
            )
            if self.mma_dir.is_dir() and self.mma_bridge.is_file():
                refined = label_refined_sections_with_mma(
                    refined,
                    meta=meta,
                    timing_points=tp_tuples,
                    notes=notes,
                    mma_dir=self.mma_dir,
                    mma_bridge=self.mma_bridge,
                    source_tier=meta["source_tier"],
                    etterna_8d=meta.get("etterna_8d"),
                )
            refined_dicts = [s.to_dict() for s in refined]

            # Compact SongFormer curves (~4 Hz for smooth rendering)
            sf_t = sf.frame_times_sec
            stride = max(1, int(round(sf.frame_rate_hz / 4.0)))
            sf_payload = {
                "labels": list(STRUCTURE_LABELS),
                "frame_times_sec": [round(float(t), 2) for t in sf_t[::stride]],
                "boundary_prob": [round(float(v), 3) for v in sf.boundary_prob[::stride]],
                "section_probs": [
                    [round(float(v), 3) for v in row] for row in sf.section_probs[::stride]
                ],
                "raw_segments": [
                    {
                        "index": i,
                        "start_sec": round(seg.start_sec, 3),
                        "end_sec": round(seg.end_sec, 3),
                        "duration_sec": round(seg.duration_sec, 3),
                        "label": seg.label,
                    }
                    for i, seg in enumerate(sf.segments)
                ],
            }

        payload: dict[str, Any] = {
            "meta": {k: v for k, v in meta.items() if k != "etterna_8d"},
            "duration_sec": round(duration_sec, 3),
            "audio_url": f"/api/audio/{meta['audio_sha256']}",
            "nps": {
                "times_sec": [round(float(t), 2) for t in nps_t],
                "nps_1s": [round(float(v), 2) for v in nps_1s],
                "nps_2s": [round(float(v), 2) for v in nps_2s],
                "active_median_nps": round(active_med_nps, 2),
                "rest_threshold_nps": round(0.25 * active_med_nps, 2),
                "max_nps": round(float(np.max(nps_1s)) if nps_1s.size > 0 else 0.0, 2),
            },
            "fft": fft_payload,
            "ssm": {
                "bar_times_sec": [round(float(t), 2) for t in bar_times_sec],
                "bar_novelty": [round(float(v), 2) for v in bar_novelty],
            },
            "songformer": sf_payload,
            "refined_sections": refined_dicts,
            "stats": {
                "raw_sf_count": len(sf_payload["raw_segments"]) if sf_payload else 0,
                "refined_count": len(refined_dicts),
                "rest_count": sum(1 for s in refined_dicts if s["is_rest"]),
                "edm_subsplit_count": sum(1 for s in refined_dicts if s["was_edm_subsplit"]),
                "mma_labeled_count": sum(1 for s in refined_dicts if s["sec_mode"] == "style"),
            },
        }

        self._analysis_cache[chart_id] = payload
        while len(self._analysis_cache) > self._cache_size:
            self._analysis_cache.popitem(last=False)
        return payload


def create_section_inspector_app(service: SectionInspectorService) -> FastAPI:
    app = FastAPI(title="Liquid-Mania v4.3 Section Inspector", version="4.3.0")

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        html_path = _STATIC_DIR / "section_inspector.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="section_inspector.html not found")
        return FileResponse(str(html_path), headers={"Cache-Control": "no-cache, no-store, must-revalidate"})

    @app.get("/api/health")
    def api_health() -> JSONResponse:
        return JSONResponse(service.health())

    @app.get("/api/charts")
    def api_charts(
        q: str = Query(default=""),
        has_sf_only: bool = Query(default=True),
        major: str = Query(default=""),
        tier: str = Query(default=""),
        edm_only: bool = Query(default=False),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> JSONResponse:
        rows = service.list_charts(
            q=q,
            has_sf_only=has_sf_only,
            major=major,
            tier=tier,
            edm_only=edm_only,
            limit=limit,
        )
        return JSONResponse({"count": len(rows), "charts": rows})

    @app.get("/api/chart/{chart_id}/analysis")
    def api_chart_analysis(chart_id: str) -> JSONResponse:
        return JSONResponse(service.analyze_chart(chart_id))

    @app.get("/api/audio/{audio_sha256}")
    def api_audio(audio_sha256: str, request: Request) -> Response:
        data, mime = service.read_audio_bytes(audio_sha256)
        total = len(data)
        range_hdr = request.headers.get("range")
        if not range_hdr or not range_hdr.startswith("bytes="):
            return Response(
                content=data,
                media_type=mime,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(total),
                    "Cache-Control": "public, max-age=3600",
                },
            )

        spec = range_hdr.replace("bytes=", "", 1).split(",")[0].strip()
        start_s, _, end_s = spec.partition("-")
        try:
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else total - 1
        except ValueError:
            raise HTTPException(status_code=416, detail="Invalid Range header")
        start = max(0, min(start, total - 1))
        end = max(start, min(end, total - 1))
        chunk = data[start : end + 1]
        return Response(
            content=chunk,
            status_code=206,
            media_type=mime,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{total}",
                "Content-Length": str(len(chunk)),
                "Cache-Control": "public, max-age=3600",
            },
        )

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Liquid-Mania v4.3 Interactive Section Inspector")
    parser.add_argument("--canonical-dir", type=Path, default=Path(r"E:\liquid_mania_v4\canonical"))
    parser.add_argument("--webdataset-dir", type=Path, default=Path(r"E:\liquid_mania_v4\webdataset"))
    parser.add_argument("--structure-dir", type=Path, default=Path(r"E:\liquid_mania_v4\canonical\structure_v4_3"))
    parser.add_argument("--mma-dir", type=Path, default=Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args(argv)

    svc = SectionInspectorService(
        canonical_dir=args.canonical_dir,
        webdataset_dir=args.webdataset_dir,
        structure_dir=args.structure_dir,
        mma_dir=args.mma_dir,
    )
    app = create_section_inspector_app(svc)
    print(f"[section_inspector] Serving {svc.health()} at http://{args.host}:{args.port}", file=sys.stderr, flush=True)
    uvicorn.run(app, host=args.host, port=int(args.port), log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
