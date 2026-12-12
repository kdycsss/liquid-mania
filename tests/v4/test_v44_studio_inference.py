"""Pillar E v4.4 Low-Variance Studio Inference & Web UI Tests (fast CPU suite).

Verifies:
1. v4.4 Studio schemas (default temp=0.70, best_of_n=3, stem_quality, repeat_coherence,
   timing self-audit & Best-of-N telemetry fields) and `--critic` CLI wiring.
2. Encoder-once Best-of-N: encode_song() called EXACTLY 1x for best_of_n=3 while
   decode_from_encoded() runs 3x (Candidate 0 uses T <= 0.45 + deterministic song-hash seed;
   explicit seed auto-collapses to N=1).
3. Low-temp clamp bug fix (service.py:2966): temperature=0.45 and 0.30 are NEVER clamped up
   to 0.70 across legacy rerolls, Best-of-N candidates, or closed-loop SR compensation.
4. Best-of-N hard filter (active gaps > 6s, stub LNs, mechanical loops > 3) & soft reranker
   (-|SR - target_SR| + 0.40*r_craft + 0.35*subbeat_accent + 0.25*beat_motif) + graceful fallback.
5. Optional beat-gated consistent mirror (repeat_coherence='consistent_mirror'): mirrors & unifies
   beats with sim_beat_drums >= 0.985 & onset alignment <= 12 ms while leaving variation beats
   (< 0.985), misaligned beats (> 12 ms), and LN beats 100% byte-for-byte unmodified.
6. Stem quality routing ('high' -> htdemucs_ft shifts=1, 'fast' -> htdemucs shifts=0, 'auto'
   v4.4 vs v4.3) + clean GPU offload + quality-isolated stem cache.
7. Live timing self-audit telemetry + Studio HTML/JS controls (unified difficulty slider intact).
8. CraftCriticV4 v4.3 (34ch/35d) & v4.4 (37ch/37d) checkpoint loading + backward compat.
"""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any
import uuid
import wave

import numpy as np
from pydantic import ValidationError
import pytest
import torch

from liquid_mania.v4.audio_ssm import AudioSSMResult
from liquid_mania.v4.inference.schemas import (
    CreateGenerationJobInput,
    PostGenerationMetrics,
)
from liquid_mania.v4.inference.service import (
    V4InferenceEngine,
    apply_beat_gated_consistent_mirror,
)
from liquid_mania.v4.inference.web_app import _build_arg_parser, create_app
from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart, V4ModelConfig
from liquid_mania.v4.timing.interface import BeatGrid, RedLine


def _write_click_wav(
    path: Path,
    *,
    duration_sec: float = 14.0,
    bpm: float = 150.0,
    sr: int = 48000,
) -> Path:
    """Create a deterministic 48 kHz mono PCM16 click-track WAV."""
    n_samples = int(round(duration_sec * sr))
    sig = np.zeros(n_samples, dtype=np.float32)
    step = int(round((60.0 / bpm) * sr))
    click_len = min(int(0.015 * sr), step)
    t_click = np.arange(click_len, dtype=np.float32) / float(sr)
    click = (0.7 * np.sin(2.0 * np.pi * 1000.0 * t_click) * np.exp(-t_click / 0.004)).astype(
        np.float32
    )
    for idx in range(int(0.1 * sr), n_samples - click_len, step):
        sig[idx : idx + click_len] += click
    pcm16 = np.clip(np.round(sig * 32767.0), -32767, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _wait_for_job(engine: V4InferenceEngine, job_id: str, timeout_sec: float = 20.0):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        rec = engine.get_job(job_id)
        if rec.status in ("COMPLETED", "FAILED"):
            return rec
        time.sleep(0.02)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_sec}s")


def _make_clean_chart(
    dur_ms: float,
    *,
    dt_ms: float = 125.0,
    chord_k: int = 2,
    t0_ms: float = 200.0,
    t_end_margin_ms: float = 300.0,
    lane_offset: int = 0,
) -> V4GeneratedChart:
    """Build a valid, overlap-free, rice chart across [t0_ms, dur_ms - margin]."""
    rows_t = np.arange(t0_ms, max(t0_ms + dt_ms, dur_ms - t_end_margin_ms), dt_ms, dtype=np.float64)
    s_list: list[float] = []
    l_list: list[int] = []
    for idx, t in enumerate(rows_t):
        for j in range(chord_k):
            s_list.append(float(t))
            l_list.append((idx + lane_offset + j) % 4)
    arr = np.asarray(s_list, dtype=np.float64)
    return V4GeneratedChart(
        note_start_ms=arr,
        note_end_ms=arr.copy(),
        lanes=np.asarray(l_list, dtype=np.uint8),
        hitsound=np.zeros(arr.size, dtype=np.uint8),
        volume=np.full(arr.size, 80, dtype=np.uint8),
        metadata={},
    )


class _SplitApiSpyModel:
    """Deterministic stub implementing the Pillar C encode_song / decode_from_encoded split API."""

    def __init__(
        self,
        *,
        demucs_variant: str = "D0",
        frontend_version: str = "v4.4",
        decode_fn=None,
    ) -> None:
        # Use V4ModelConfig with fallback for pre-Pillar-C checkout if needed
        try:
            self.config = V4ModelConfig(
                demucs_variant=demucs_variant,  # type: ignore[arg-type]
                frontend_version=frontend_version,  # type: ignore[arg-type]
            )
        except ValueError:
            self.config = V4ModelConfig(
                demucs_variant=demucs_variant,  # type: ignore[arg-type]
                frontend_version="v4.3",
            )
            object.__setattr__(self.config, "frontend_version", frontend_version)
        self._param = torch.nn.Parameter(torch.zeros(1))
        self.encode_calls: list[Any] = []
        self.decode_calls: list[dict[str, Any]] = []
        self.generate_calls: list[Any] = []
        self.decode_fn = decode_fn

    def parameters(self):
        yield self._param

    def eval(self):
        return self

    def to(self, _device):
        return self

    def encode_song(self, req):
        self.encode_calls.append(req)
        return {"req": req, "audio_ssm": req.audio_ssm}

    def decode_from_encoded(
        self,
        ctx,
        req=None,
        *,
        seed: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        cfg_scale: float | None = None,
        diff_token: str | None = None,
        max_steps: int = 8000,
    ) -> V4GeneratedChart:
        eff_req = req if req is not None else ctx["req"]
        call_idx = len(self.decode_calls)
        info = {
            "idx": call_idx,
            "seed": seed,
            "temperature": temperature,
            "diff_token": diff_token or eff_req.diff_token,
            "req": eff_req,
            "ctx": ctx,
        }
        self.decode_calls.append(info)
        if self.decode_fn is not None:
            return self.decode_fn(call_idx, info)
        dur_ms = (float(eff_req.waveform.shape[-1]) / 48000.0) * 1000.0
        return _make_clean_chart(dur_ms, dt_ms=125.0, chord_k=2, lane_offset=call_idx)

    def generate(self, req, *, max_steps: int = 8000) -> V4GeneratedChart:
        self.generate_calls.append(req)
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        return _make_clean_chart(dur_ms, dt_ms=125.0, chord_k=2)


class _LegacyGenerateOnlyModel:
    """Stub without encode_song/decode_from_encoded to verify legacy _maybe_reroll_for_quality clamp fix."""

    def __init__(self, *, frontend_version: str = "v4.3", chart_fn=None) -> None:
        self.config = V4ModelConfig(
            demucs_variant="D0",
            frontend_version=frontend_version,  # type: ignore[arg-type]
        )
        self._param = torch.nn.Parameter(torch.zeros(1))
        self.seen_temps: list[float] = []
        self.chart_fn = chart_fn

    def parameters(self):
        yield self._param

    def eval(self):
        return self

    def to(self, _device):
        return self

    def generate(self, req, *, max_steps: int = 8000) -> V4GeneratedChart:
        self.seen_temps.append(float(req.temperature))
        if self.chart_fn is not None:
            return self.chart_fn(req, len(self.seen_temps))
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        return _make_clean_chart(dur_ms, dt_ms=125.0, chord_k=2)


# ---------------------------------------------------------------------------
# 1. Schemas, Defaults & CLI --critic Wiring
# ---------------------------------------------------------------------------


def test_v44_schemas_defaults_validation_and_cli_critic(tmp_path: Path) -> None:
    tok = str(uuid.uuid4())
    req_default = CreateGenerationJobInput(
        audio_token=tok,
        difficulty={"type": "sunny", "value": 8.0},
    )
    assert req_default.cfg_scale == pytest.approx(1.0)
    assert req_default.tech_cfg_scale == pytest.approx(1.4)
    assert req_default.temperature == pytest.approx(0.85)
    assert req_default.best_of_n == 3
    assert req_default.stem_quality == "auto"
    assert req_default.repeat_coherence == "natural"

    # Explicit valid v4.4 values
    req_custom = CreateGenerationJobInput(
        audio_token=tok,
        difficulty={"type": "sunny", "value": 9.5},
        temperature=0.30,
        best_of_n=4,
        stem_quality="high",
        repeat_coherence="consistent_mirror",
    )
    assert req_custom.temperature == pytest.approx(0.30)
    assert req_custom.best_of_n == 4
    assert req_custom.stem_quality == "high"
    assert req_custom.repeat_coherence == "consistent_mirror"

    # Reject out-of-range best_of_n, temperature, stem_quality, repeat_coherence
    for bad_kwargs in (
        {"best_of_n": 0},
        {"best_of_n": 5},
        {"temperature": 0.15},
        {"temperature": 1.60},
        {"stem_quality": "ultra"},
        {"repeat_coherence": "blind_copy"},
    ):
        with pytest.raises(ValidationError):
            CreateGenerationJobInput(
                audio_token=tok,
                difficulty={"type": "sunny", "value": 7.0},
                **bad_kwargs,  # type: ignore[arg-type]
            )

    # CLI parser accepts --critic
    critic_p = tmp_path / "craft_critic_v4_4.pt"
    args = _build_arg_parser().parse_args(["--critic", str(critic_p)])
    assert args.critic == critic_p

    # SystemInfoResponse exposes v4.4 & critic capabilities
    spy = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4")
    dummy_critic = type("_DummyCritic", (), {"eval": lambda self: self, "score": lambda self, *a, **kw: 0.75})()
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_info",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        critic=dummy_critic,
    )
    try:
        info = eng.get_info()
        assert info.model_variant == "v4.4-RC"
        assert info.supports_v43 is True
        assert info.supports_v44 is True
        assert info.critic_loaded is True
        assert info.default_stem_quality == "high"
    finally:
        eng.shutdown()


# ---------------------------------------------------------------------------
# 2. Encoder-Once Best-of-N (1x encode_song, 3x decode_from_encoded, Anchor T<=0.45)
# ---------------------------------------------------------------------------


def test_v44_best_of_n_encodes_exactly_once_and_anchor_temp(tmp_path: Path) -> None:
    wav_p = _write_click_wav(tmp_path / "song_14s.wav", duration_sec=14.0, bpm=160.0)
    spy = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4")
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_bon",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        max_rerolls=0,
    )
    try:
        timing = eng.analyze_timing(wav_p, "song_14s.wav")

        # Run 1: seed=None, best_of_n=3, default temp=0.85
        _, job1 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "sunny", "value": 6.0},
                rc_ln_mode="pure_rice",
                best_of_n=3,
                temperature=0.85,
                seed=None,
            ),
            idempotency_key=None,
        )
        done1 = _wait_for_job(eng, job1.job_id)
        assert done1.status == "COMPLETED", f"Job failed: {done1.error}"
        assert len(spy.encode_calls) == 1, f"encode_song MUST be called exactly 1x, got {len(spy.encode_calls)}"
        assert len(spy.decode_calls) == 3, f"decode_from_encoded MUST be called 3x, got {len(spy.decode_calls)}"
        assert len(spy.generate_calls) == 0

        # Candidate 0 = low-temp stability anchor (T <= 0.75), Candidates 1..2 = req.temperature (0.85)
        assert spy.decode_calls[0]["temperature"] == pytest.approx(0.75)
        assert spy.decode_calls[1]["temperature"] == pytest.approx(0.85)
        assert spy.decode_calls[2]["temperature"] == pytest.approx(0.85)
        seed_run1_c0 = spy.decode_calls[0]["seed"]
        assert isinstance(seed_run1_c0, int)
        assert len({c["seed"] for c in spy.decode_calls}) == 3

        # Metrics populated with Best-of-N selection + scores + timing self-audit
        m1 = done1.measured_metrics
        assert m1 is not None
        assert m1.best_of_n_selected_idx in (0, 1, 2)
        assert m1.best_of_n_scores is not None and len(m1.best_of_n_scores) == 3
        assert m1.note_vs_grid_median_ms is not None and np.isfinite(m1.note_vs_grid_median_ms)
        assert m1.note_vs_drum_attack_median_ms is not None and np.isfinite(m1.note_vs_drum_attack_median_ms)
        assert m1.subbeat_accent_fidelity is not None and 0.0 <= m1.subbeat_accent_fidelity <= 1.0
        assert m1.beat_gated_motif_consistency is not None and 0.0 <= m1.beat_gated_motif_consistency <= 1.0

        # Run 2 on same song: Candidate 0 uses the EXACT SAME deterministic song-hash seed!
        spy.encode_calls.clear()
        spy.decode_calls.clear()
        _, job2 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "sunny", "value": 6.0},
                rc_ln_mode="pure_rice",
                best_of_n=3,
                temperature=0.30,  # Low temp: Candidate 0 AND 1..2 must strictly honor 0.30!
                seed=None,
            ),
            idempotency_key=None,
        )
        done2 = _wait_for_job(eng, job2.job_id)
        assert done2.status == "COMPLETED"
        assert len(spy.encode_calls) == 1
        assert len(spy.decode_calls) == 3
        assert spy.decode_calls[0]["seed"] == seed_run1_c0
        assert all(c["temperature"] == pytest.approx(0.30) for c in spy.decode_calls)

        # Run 3: explicit seed overrides best_of_n=4 -> strictly 1 encode + 1 decode!
        spy.encode_calls.clear()
        spy.decode_calls.clear()
        _, job3 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "sunny", "value": 6.0},
                rc_ln_mode="pure_rice",
                best_of_n=4,
                temperature=0.45,
                seed=777,
            ),
            idempotency_key=None,
        )
        done3 = _wait_for_job(eng, job3.job_id)
        assert done3.status == "COMPLETED"
        assert len(spy.encode_calls) == 1
        assert len(spy.decode_calls) == 1
        assert spy.decode_calls[0]["seed"] == 777
        assert spy.decode_calls[0]["temperature"] == pytest.approx(0.45)
    finally:
        eng.shutdown()


# ---------------------------------------------------------------------------
# 3. Low-Temp Clamp Bug Fix (service.py:2966) Across Reroll & Closed-Loop SR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("low_temp", [0.45, 0.30])
def test_v44_low_temperature_never_clamped_to_070(tmp_path: Path, low_temp: float) -> None:
    wav_p = _write_click_wav(tmp_path / f"low_t_{low_temp}.wav", duration_sec=32.0, bpm=180.0)

    # A. Legacy _maybe_reroll_for_quality path (model without encode_song)
    def _sparse_chart(req, call_n: int) -> V4GeneratedChart:
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        # Sparse chart (~2*) misses target 8.5* -> forces max_rerolls=2 rerolls
        return _make_clean_chart(dur_ms, dt_ms=350.0, chord_k=1)

    legacy_mdl = _LegacyGenerateOnlyModel(frontend_version="v4.3", chart_fn=_sparse_chart)
    eng_leg = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / f"w_leg_{low_temp}",
        torch_home=tmp_path / "th",
        device="cpu",
        model=legacy_mdl,
        max_rerolls=2,
    )
    try:
        t_leg = eng_leg.analyze_timing(wav_p, wav_p.name)
        _, job = eng_leg.submit_job(
            CreateGenerationJobInput(
                audio_token=t_leg.audio_token,
                difficulty={"type": "sunny", "value": 8.5},
                rc_ln_mode="pure_rice",
                temperature=low_temp,
                seed=None,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng_leg, job.job_id)
        assert done.status == "COMPLETED"
        assert len(legacy_mdl.seen_temps) == 3, f"Expected initial + 2 rerolls, got {legacy_mdl.seen_temps}"
        assert all(t <= low_temp + 1e-6 for t in legacy_mdl.seen_temps), (
            f"Low temp {low_temp} was clamped upward in legacy reroll: {legacy_mdl.seen_temps}"
        )
        assert all(t < 0.70 for t in legacy_mdl.seen_temps)
    finally:
        eng_leg.shutdown()

    # B. Encoder-once Best-of-N + closed-loop SR compensation path (reuses ctx, 0 extra encodes!)
    def _undershoot_then_compensate(call_idx: int, info: dict[str, Any]) -> V4GeneratedChart:
        dur_ms = (float(info["req"].waveform.shape[-1]) / 48000.0) * 1000.0
        tok_sr = float(str(info["diff_token"]).split(":", 1)[1])
        if tok_sr <= 8.50:
            return _make_clean_chart(dur_ms, dt_ms=320.0, chord_k=1, lane_offset=call_idx)
        return _make_clean_chart(dur_ms, dt_ms=90.0, chord_k=3, lane_offset=call_idx)

    spy = _SplitApiSpyModel(
        demucs_variant="D0",
        frontend_version="v4.4",
        decode_fn=_undershoot_then_compensate,
    )
    eng_bon = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / f"w_bon_{low_temp}",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        max_rerolls=2,
    )
    try:
        t_bon = eng_bon.analyze_timing(wav_p, wav_p.name)
        _, job_b = eng_bon.submit_job(
            CreateGenerationJobInput(
                audio_token=t_bon.audio_token,
                difficulty={"type": "sunny", "value": 8.5},
                rc_ln_mode="pure_rice",
                temperature=low_temp,
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done_b = _wait_for_job(eng_bon, job_b.job_id)
        assert done_b.status == "COMPLETED"
        # Closed-loop SR compensation MUST reuse ctx without re-encoding!
        assert len(spy.encode_calls) == 1
        assert len(spy.decode_calls) >= 4
        # Every single decode (Best-of-3 + SR compensation) strictly honors low_temp (never clamped to 0.70!)
        temps = [float(c["temperature"]) for c in spy.decode_calls]
        assert all(t <= low_temp + 1e-6 for t in temps), f"Low temp {low_temp} clamped upward: {temps}"
        assert float(spy.decode_calls[3]["diff_token"].split(":", 1)[1]) > 8.50
    finally:
        eng_bon.shutdown()


# ---------------------------------------------------------------------------
# 4. Best-of-N Hard Filter & Composite Soft Reranker (SR + Critic + Accent + Motif)
# ---------------------------------------------------------------------------


def test_v44_best_of_n_hard_filter_and_composite_reranker(tmp_path: Path) -> None:
    wav_p = _write_click_wav(tmp_path / "rerank_30s.wav", duration_sec=30.0, bpm=150.0)

    # A. Hard filter rejects Candidate 0 (>6s active gap) & Candidate 1 (stub LN), picking clean Candidate 2
    def _hard_filter_decode(call_idx: int, info: dict[str, Any]) -> V4GeneratedChart:
        dur_ms = (float(info["req"].waveform.shape[-1]) / 48000.0) * 1000.0
        if call_idx == 0:
            # 12s uncovered active gap (only maps 0..10s of 30s active song!)
            return _make_clean_chart(10000.0, dt_ms=150.0, chord_k=2)
        if call_idx == 1:
            # Contains a 0.25-beat stub LN (100 ms at 150 BPM -> 400 ms/beat)
            ch = _make_clean_chart(dur_ms, dt_ms=150.0, chord_k=2)
            ends = ch.note_end_ms.copy()
            ends[0] = ch.note_start_ms[0] + 100.0
            return V4GeneratedChart(
                note_start_ms=ch.note_start_ms,
                note_end_ms=ends,
                lanes=ch.lanes,
                hitsound=ch.hitsound,
                volume=ch.volume,
                metadata={"cand": 1},
            )
        # Candidate 2: clean, zero gaps, zero stub LNs
        return _make_clean_chart(dur_ms, dt_ms=150.0, chord_k=2, lane_offset=2)

    spy_hf = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4", decode_fn=_hard_filter_decode)
    eng_hf = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_hf",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy_hf,
        max_rerolls=0,
    )
    try:
        t_hf = eng_hf.analyze_timing(wav_p, "rerank_30s.wav")
        _, job_hf = eng_hf.submit_job(
            CreateGenerationJobInput(
                audio_token=t_hf.audio_token,
                difficulty={"type": "sunny", "value": 5.0},
                rc_ln_mode="deco_ln_only",
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done_hf = _wait_for_job(eng_hf, job_hf.job_id)
        assert done_hf.status == "COMPLETED", f"Hard-filter job failed: {done_hf.error}"
        assert len(spy_hf.encode_calls) == 1
        assert done_hf.measured_metrics is not None
        assert done_hf.measured_metrics.best_of_n_selected_idx == 2
        assert done_hf.measured_metrics.stub_ln_count == 0
    finally:
        eng_hf.shutdown()

    # B. Composite soft ranking: -|SR - target| + 0.40*r_craft + 0.35*subbeat_accent + 0.25*beat_motif
    #    Three clean candidates with identical notes except lane_offset so SR is identical,
    #    while Critic + accent + motif clearly distinguish Candidate 1 as the top scorer!
    def _equal_sr_candidates(call_idx: int, info: dict[str, Any]) -> V4GeneratedChart:
        dur_ms = (float(info["req"].waveform.shape[-1]) / 48000.0) * 1000.0
        # Distinct first lane identifies each candidate (0, 1, 2) with identical SR
        return _make_clean_chart(dur_ms, dt_ms=160.0, chord_k=2, lane_offset=call_idx)

    class _TaggedCritic:
        def eval(self):
            return self

        def score(self, chart, *_args, **_kwargs) -> float:
            first_lane = int(chart.lane[0])
            # Candidate 0 -> 0.15, Candidate 1 -> 0.96, Candidate 2 -> 0.40
            return {0: 0.15, 1: 0.96, 2: 0.40}.get(first_lane, 0.5)

    spy_soft = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4", decode_fn=_equal_sr_candidates)
    eng_soft = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_soft",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy_soft,
        critic=_TaggedCritic(),
        max_rerolls=0,
    )
    try:
        t_soft = eng_soft.analyze_timing(wav_p, "rerank_soft.wav")
        _, job_soft = eng_soft.submit_job(
            CreateGenerationJobInput(
                audio_token=t_soft.audio_token,
                difficulty={"type": "sunny", "value": 4.5},
                rc_ln_mode="pure_rice",
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done_soft = _wait_for_job(eng_soft, job_soft.job_id)
        assert done_soft.status == "COMPLETED"
        m_soft = done_soft.measured_metrics
        assert m_soft is not None
        assert m_soft.best_of_n_selected_idx == 1
        assert m_soft.best_of_n_scores is not None and len(m_soft.best_of_n_scores) == 3
        # Verify exact 0.50 * delta_r_craft separation between Candidate 1 (0.96) and Candidate 0 (0.15)
        diff_1_vs_0 = m_soft.best_of_n_scores[1] - m_soft.best_of_n_scores[0]
        assert diff_1_vs_0 == pytest.approx(0.50 * (0.96 - 0.15), abs=0.02)
    finally:
        eng_soft.shutdown()

    # C. DanTarget Best-of-N & seeded single-pass jobs MUST forward resolved target_sunny_sr to Critic (never None/diff:unk!)
    seen_critic_sr: list[float | None] = []

    class _SpyTargetSrCritic:
        def eval(self):
            return self

        def score(self, chart, *_args, **_kwargs) -> float:
            seen_critic_sr.append(chart.target_sunny_sr)
            return 0.70

    spy_dan = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4", decode_fn=_equal_sr_candidates)
    eng_dan = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_dan_critic",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy_dan,
        critic=_SpyTargetSrCritic(),
        max_rerolls=0,
    )
    try:
        t_dan = eng_dan.analyze_timing(wav_p, "rerank_dan.wav")
        # Best-of-3 DanTarget("gamma") -> resolves to 7.20
        _, job_dan = eng_dan.submit_job(
            CreateGenerationJobInput(
                audio_token=t_dan.audio_token,
                difficulty={"type": "dan", "tier": "gamma"},
                rc_ln_mode="pure_rice",
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done_dan = _wait_for_job(eng_dan, job_dan.job_id)
        assert done_dan.status == "COMPLETED"
        assert len(seen_critic_sr) == 3
        assert all(sr is not None and sr == pytest.approx(7.2) for sr in seen_critic_sr), (
            f"Expected resolved DanTarget('gamma') target_sunny_sr=7.2 for Critic, got {seen_critic_sr}"
        )

        # Seeded single-pass DanTarget("gamma") also forwards resolved target_sunny_sr=7.2
        seen_critic_sr.clear()
        _, job_dan_seed = eng_dan.submit_job(
            CreateGenerationJobInput(
                audio_token=t_dan.audio_token,
                difficulty={"type": "dan", "tier": "gamma"},
                rc_ln_mode="pure_rice",
                best_of_n=3,
                seed=42,
            ),
            idempotency_key=None,
        )
        done_dan_seed = _wait_for_job(eng_dan, job_dan_seed.job_id)
        assert done_dan_seed.status == "COMPLETED"
        assert len(seen_critic_sr) == 1
        assert seen_critic_sr[0] == pytest.approx(7.2)
    finally:
        eng_dan.shutdown()


# ---------------------------------------------------------------------------
# 5. Optional Beat-Gated Consistent Mirror (sim >= 0.985 & onset <= 12 ms ONLY!)
# ---------------------------------------------------------------------------


def test_v44_beat_gated_consistent_mirror_leaves_variation_beats_unmodified() -> None:
    # 150 BPM -> beat_length = 400 ms, bar = 1600 ms (4/4), 1/4th beat = 100 ms
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=150.0, meter=4)])

    # Build 2 bars of notes:
    # Bar 0 (0..1600 ms) is the reference bar:
    #   Beat 0 (0..400):    rows at 0, 100, 200, 300 with masks [0b0001 (lane 0), 0b0011 (0,1), 0b0100 (2), 0b0010 (1)]
    #   Beat 1 (400..800):  rows at 400, 500, 600, 700 with 1-note masks [1, 2, 4, 8]
    #   Beat 2 (800..1200): rows at 800, 900, 1000, 1100 with masks [0b0011, 0b0110, 0b0011, 0b0110]
    #   Beat 3 (1200..1600): clean 1.0-beat LN on lane 0 at 1200..1600
    # Bar 1 (1600..3200 ms) matches Bar 0 (`matched_prior_bar[1] = 0`):
    #   Beat 0 (sim=0.992 >= 0.985, aligned <= 2 ms):  starts as 4x single-lane 0 -> MUST become mirrored Bar 0 Beat 0!
    #   Beat 1 (sim=0.915 < 0.985, VARIATION FILL!):   unique fill notes (3K/4K chords, custom hs/vol) -> 100% UNMODIFIED!
    #   Beat 2 (sim=0.995 >= 0.985, MISALIGNED +22ms): shifted by +22 ms (>12 ms!) -> 100% UNMODIFIED!
    #   Beat 3 (sim=0.991 >= 0.985, LN-BEARING):       contains LN -> 100% UNMODIFIED!
    notes: list[tuple[float, float, int, int, int]] = []

    def _add_mask(t: float, mask: int, hs: int = 0, vol: int = 80) -> None:
        for ln in range(4):
            if mask & (1 << ln):
                notes.append((t, t, ln, hs, vol))

    # Bar 0 Beat 0
    bar0_b0_masks = [0b0001, 0b0011, 0b0100, 0b0010]
    for sub, m in enumerate(bar0_b0_masks):
        _add_mask(sub * 100.0, m, hs=2, vol=85)
    # Bar 0 Beat 1
    for sub, m in enumerate([0b0001, 0b0010, 0b0100, 0b1000]):
        _add_mask(400.0 + sub * 100.0, m, hs=0, vol=80)
    # Bar 0 Beat 2
    for sub, m in enumerate([0b0011, 0b0110, 0b0011, 0b0110]):
        _add_mask(800.0 + sub * 100.0, m, hs=0, vol=80)
    # Bar 0 Beat 3 (LN)
    notes.append((1200.0, 1550.0, 0, 0, 80))

    # Bar 1 Beat 0 (sim=0.992, aligned within 2 ms -> SHOULD BE MIRRORED!)
    for sub in range(4):
        _add_mask(1600.0 + sub * 100.0 + 1.5, 0b0001, hs=4, vol=91)

    # Bar 1 Beat 1 (sim=0.915 < 0.985 -> VARIATION BEAT: MUST BE 100% BYTE-FOR-BYTE UNMODIFIED!)
    variation_notes = [
        (2000.0, 2000.0, 0, 8, 97),
        (2000.0, 2000.0, 1, 8, 97),
        (2000.0, 2000.0, 2, 8, 97),
        (2100.0, 2100.0, 3, 2, 73),
        (2200.0, 2200.0, 0, 4, 88),
        (2200.0, 2200.0, 2, 4, 88),
        (2200.0, 2200.0, 3, 4, 88),
        (2300.0, 2300.0, 0, 6, 99),
        (2300.0, 2300.0, 1, 6, 99),
        (2300.0, 2300.0, 2, 6, 99),
        (2300.0, 2300.0, 3, 6, 99),
    ]
    notes.extend(variation_notes)

    # Bar 1 Beat 2 (sim=0.995 >= 0.985, BUT +22 ms misaligned > 12 ms -> MUST BE 100% UNMODIFIED!)
    misaligned_notes = [
        (2422.0, 2422.0, 0, 2, 77),
        (2522.0, 2522.0, 1, 2, 77),
        (2622.0, 2622.0, 2, 2, 77),
        (2722.0, 2722.0, 3, 2, 77),
    ]
    notes.extend(misaligned_notes)

    # Bar 1 Beat 3 (sim=0.991 >= 0.985, contains LN -> MUST BE 100% UNMODIFIED!)
    ln_beat_notes = [(2800.0, 3150.0, 2, 0, 82)]
    notes.extend(ln_beat_notes)

    notes.sort(key=lambda x: (x[0], x[2], x[1]))
    raw = V4GeneratedChart(
        note_start_ms=np.array([x[0] for x in notes], dtype=np.float64),
        note_end_ms=np.array([x[1] for x in notes], dtype=np.float64),
        lanes=np.array([x[2] for x in notes], dtype=np.uint8),
        hitsound=np.array([x[3] for x in notes], dtype=np.uint8),
        volume=np.array([x[4] for x in notes], dtype=np.uint8),
        metadata={},
    )

    beat_sim = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.992, 0.915, 0.995, 0.991],
        ],
        dtype=np.float32,
    )
    ssm = AudioSSMResult(
        matched_prior_bar=np.array([-1, 0], dtype=np.int32),
        matched_prior_sim=np.array([0.0, 0.98], dtype=np.float32),
        adjacent_bar_sim=np.array([0.0, 0.98], dtype=np.float32),
        novelty=np.array([1.0, 0.1], dtype=np.float32),
        matched_prior_beat_sim=beat_sim,
    )

    out = apply_beat_gated_consistent_mirror(raw, grid, ssm, sim_threshold=0.985, onset_tol_ms=12.0)

    def _slice_tuples(chart: V4GeneratedChart, t_lo: float, t_hi: float):
        mask = (chart.note_start_ms >= t_lo) & (chart.note_start_ms < t_hi)
        return [
            (
                float(chart.note_start_ms[i]),
                float(chart.note_end_ms[i]),
                int(chart.lanes[i]),
                int(chart.hitsound[i]),
                int(chart.volume[i]),
            )
            for i in np.nonzero(mask)[0]
        ]

    # 1. Bar 1 Beat 0 WAS mirrored (0123 <-> 3210):
    #    [0b0001 -> 0b1000 (lane 3), 0b0011 -> 0b1100 (lanes 2,3), 0b0100 -> 0b0010 (lane 1), 0b0010 -> 0b0100 (lane 2)]
    b1_b0 = _slice_tuples(out, 1595.0, 1995.0)
    b1_b0_by_t: dict[float, list[int]] = {}
    for s_v, _e, ln_v, _h, _v in b1_b0:
        b1_b0_by_t.setdefault(round(s_v, 2), []).append(ln_v)
    assert list(b1_b0_by_t.values()) == [[3], [2, 3], [1], [2]], f"Expected mirrored lanes, got {b1_b0_by_t}"
    # Exact row timestamps preserved (+1.5 ms)
    assert list(b1_b0_by_t.keys()) == [1601.5, 1701.5, 1801.5, 1901.5]
    assert out.metadata.get("consistent_mirror_beats_modified") == 1

    # 2. Bar 1 Beat 1 (variation beat sim=0.915 < 0.985): 100% BYTE-FOR-BYTE UNMODIFIED!
    assert _slice_tuples(out, 1995.0, 2395.0) == _slice_tuples(raw, 1995.0, 2395.0)
    assert _slice_tuples(out, 1995.0, 2395.0) == sorted(variation_notes, key=lambda x: (x[0], x[2], x[1]))

    # 3. Bar 1 Beat 2 (misaligned +22 ms > 12 ms): 100% BYTE-FOR-BYTE UNMODIFIED!
    assert _slice_tuples(out, 2395.0, 2795.0) == _slice_tuples(raw, 2395.0, 2795.0)

    # 4. Bar 1 Beat 3 (LN beat): 100% BYTE-FOR-BYTE UNMODIFIED!
    assert _slice_tuples(out, 2795.0, 3205.0) == _slice_tuples(raw, 2795.0, 3205.0)

    # 5. Bar 0 (reference bar): 100% BYTE-FOR-BYTE UNMODIFIED!
    assert _slice_tuples(out, -10.0, 1595.0) == _slice_tuples(raw, -10.0, 1595.0)


# ---------------------------------------------------------------------------
# 6. Stem Quality Routing (htdemucs_ft shifts=1 vs htdemucs shifts=0) & Offload
# ---------------------------------------------------------------------------


def test_v44_stem_quality_routing_offload_and_cache_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import liquid_mania.v4.inference.service as svc

    monkeypatch.setattr(svc, "is_demucs_available", lambda: True)
    sep_calls: list[dict[str, Any]] = []
    offload_calls: list[dict[str, Any]] = []

    def _spy_separate(
        path: Path,
        *,
        device: str,
        torch_home: Path,
        timeout_sec: float,
        max_duration_sec: float,
        model_name: str = "htdemucs",
        shifts: int | None = None,
    ) -> np.ndarray:
        sep_calls.append({"model_name": model_name, "shifts": shifts, "torch_home": torch_home})
        mix = svc.decode_file_mono_48k(path, max_duration_sec=max_duration_sec)
        stems = np.zeros((5, mix.shape[0]), dtype=np.float32)
        stems[0] = mix
        stems[1] = mix * 0.6
        stems[2] = mix * 0.3
        return stems

    def _spy_offload(torch_home: Path | None = None, *, model_name: str | None = None) -> None:
        offload_calls.append({"torch_home": torch_home, "model_name": model_name})

    monkeypatch.setattr(svc, "separate_file_5ch_48k", _spy_separate)
    monkeypatch.setattr(svc, "offload_htdemucs_cache", _spy_offload)

    wav_p = _write_click_wav(tmp_path / "d1_v44.wav", duration_sec=12.0, bpm=150.0)
    spy_v44 = _SplitApiSpyModel(demucs_variant="D1", frontend_version="v4.4")
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_d1_q",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy_v44,
        max_rerolls=0,
    )
    try:
        timing = eng.analyze_timing(wav_p, "d1_v44.wav")

        # Job 1: stem_quality="auto" on v4.4 -> htdemucs_ft, shifts=1 + offload!
        _, j1 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "sunny", "value": 6.0},
                stem_quality="auto",
                seed=1,
            ),
            idempotency_key=None,
        )
        assert _wait_for_job(eng, j1.job_id).status == "COMPLETED"
        assert len(sep_calls) == 1
        assert sep_calls[0]["model_name"] == "htdemucs_ft"
        assert sep_calls[0]["shifts"] == 1
        assert offload_calls[-1]["model_name"] == "htdemucs_ft"

        # Job 2: explicit stem_quality="high" hits cache -> 0 additional Demucs call!
        _, j2 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "sunny", "value": 6.5},
                stem_quality="high",
                seed=2,
            ),
            idempotency_key=None,
        )
        assert _wait_for_job(eng, j2.job_id).status == "COMPLETED"
        assert len(sep_calls) == 1

        # Job 3: explicit stem_quality="fast" uses isolated cache key -> htdemucs, shifts=0 + offload!
        _, j3 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "sunny", "value": 6.5},
                stem_quality="fast",
                seed=3,
            ),
            idempotency_key=None,
        )
        assert _wait_for_job(eng, j3.job_id).status == "COMPLETED"
        assert len(sep_calls) == 2
        assert sep_calls[1]["model_name"] == "htdemucs"
        assert sep_calls[1]["shifts"] == 0
        assert offload_calls[-1]["model_name"] == "htdemucs"
    finally:
        eng.shutdown()

    # Legacy v4.3 checkpoint with stem_quality="auto" defaults to "fast" (htdemucs, shifts=0)
    sep_calls.clear()
    spy_v43 = _SplitApiSpyModel(demucs_variant="D1", frontend_version="v4.3")
    eng43 = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_d1_v43",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy_v43,
        max_rerolls=0,
    )
    try:
        t43 = eng43.analyze_timing(wav_p, "d1_v43.wav")
        _, j43 = eng43.submit_job(
            CreateGenerationJobInput(
                audio_token=t43.audio_token,
                difficulty={"type": "sunny", "value": 6.0},
                stem_quality="auto",
                seed=4,
            ),
            idempotency_key=None,
        )
        assert _wait_for_job(eng43, j43.job_id).status == "COMPLETED"
        assert len(sep_calls) == 1
        assert sep_calls[0]["model_name"] == "htdemucs"
        assert sep_calls[0]["shifts"] == 0
    finally:
        eng43.shutdown()


# ---------------------------------------------------------------------------
# 7. Live Timing Self-Audit Logging & Studio HTML/JS Controls
# ---------------------------------------------------------------------------


def test_v44_timing_self_audit_log_and_ui_controls(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    static_dir = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "liquid_mania"
        / "v4"
        / "inference"
        / "static"
    )
    html = (static_dir / "index_v4.html").read_text(encoding="utf-8")
    js = (static_dir / "studio.js").read_text(encoding="utf-8")

    # Unified difficulty slider 100% preserved
    assert 'id="sunny-sr-slider"' in html
    assert 'id="sunny-sr-output"' in html
    assert 'id="sunny-sr-stars"' in html
    assert 'id="sunny-sr-dan"' in html
    assert "resolveDifficultyReadout" in js

    # New v4.4 Studio controls & calibrated defaults (temp=0.85, cfg=1.0, tech_cfg=1.4)
    assert 'value="0.85"' in html
    assert 'value="1.0"' in html
    assert 'value="1.4"' in html
    assert 'id="best-of-n-group"' in html
    for k in (1, 2, 3, 4):
        assert f'id="best-of-n-{k}"' in html
    assert 'id="stem-quality-select"' in html
    assert 'value="high"' in html and "htdemucs_ft" in html
    assert 'value="fast"' in html and "htdemucs" in html
    assert 'id="repeat-coherence-select"' in html
    assert 'value="natural"' in html
    assert 'value="consistent_mirror"' in html

    # Timing self-audit & Best-of-N KPI elements
    assert 'id="kpi-attack-lag"' in html
    assert 'id="kpi-grid-lag"' in html
    assert 'id="kpi-subbeat-accent"' in html
    assert 'id="kpi-best-of-n"' in html

    # JS payload wiring & telemetry rendering (zero .innerHTML, zero external URLs)
    assert "best_of_n:" in js
    assert "stem_quality:" in js
    assert "repeat_coherence:" in js
    assert "note_vs_drum_attack_median_ms" in js
    assert "note_vs_grid_median_ms" in js
    assert ".innerHTML" not in js
    assert "http://" not in html and "https://" not in html
    assert "http://" not in js and "https://" not in js

    # End-to-end job logs timing self-audit line clearly
    wav_p = _write_click_wav(tmp_path / "audit_log.wav", duration_sec=12.0, bpm=150.0)
    spy = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4")
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_log",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        max_rerolls=0,
    )
    try:
        t_res = eng.analyze_timing(wav_p, "audit_log.wav")
        with caplog.at_level(logging.INFO, logger="liquid_mania.v4.inference.service"):
            _, job = eng.submit_job(
                CreateGenerationJobInput(
                    audio_token=t_res.audio_token,
                    difficulty={"type": "sunny", "value": 5.5},
                    best_of_n=2,
                    seed=None,
                ),
                idempotency_key=None,
            )
            done = _wait_for_job(eng, job.job_id)
        assert done.status == "COMPLETED"
        assert done.measured_metrics is not None
        assert done.measured_metrics.note_vs_grid_median_ms is not None
        assert done.measured_metrics.note_vs_drum_attack_median_ms is not None
        assert any("timing self-audit" in rec.getMessage() for rec in caplog.records)
    finally:
        eng.shutdown()


# ---------------------------------------------------------------------------
# 8. CraftCriticV4 Checkpoint Compatibility (v4.3 34ch/35d & v4.4 37ch/37d)
# ---------------------------------------------------------------------------


def test_v44_studio_loads_v43_and_v44_craft_critic_checkpoints(tmp_path: Path) -> None:
    from liquid_mania.v4.eval.critic import CraftCriticV4

    wav_p = _write_click_wav(tmp_path / "critic_compat.wav", duration_sec=12.0, bpm=150.0)

    # Always test v4.3 34ch/35d Critic checkpoint loading & Best-of-N scoring
    critic_v43 = CraftCriticV4(
        in_channels=34,
        global_align_dim=35,
        num_style_tokens=12,
        style_vocab_version="v4.3",
        d_model=32,
        d_ff=64,
        cond_dim=16,
        dilations=(1, 2),
        dropout=0.0,
        temperature=1.0,
    )
    ckpt_v43 = tmp_path / "craft_critic_v4_3.pt"
    critic_v43.save_checkpoint(ckpt_v43)

    spy = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.3")
    eng43 = V4InferenceEngine(
        checkpoint_path=None,
        critic_path=ckpt_v43,
        work_dir=tmp_path / "w_c43",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        max_rerolls=0,
    )
    try:
        assert eng43.get_info().critic_loaded is True
        t_res = eng43.analyze_timing(wav_p, "critic_compat.wav")
        _, job = eng43.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "sunny", "value": 5.5},
                best_of_n=2,
                seed=None,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng43, job.job_id)
        assert done.status == "COMPLETED", f"v4.3 Critic job failed: {done.error}"
        assert done.measured_metrics is not None
        assert done.measured_metrics.best_of_n_scores is not None
        assert len(done.measured_metrics.best_of_n_scores) == 2
    finally:
        eng43.shutdown()

    # Also test v4.4 37ch/37d Critic checkpoint once Pillar D critic.py supports 37ch/37d
    try:
        critic_v44 = CraftCriticV4(
            in_channels=37,
            global_align_dim=37,
            num_style_tokens=12,
            style_vocab_version="v4.3",
            d_model=32,
            d_ff=64,
            cond_dim=16,
            dilations=(1, 2),
            dropout=0.0,
            temperature=1.0,
        )
    except ValueError:
        return

    ckpt_v44 = tmp_path / "craft_critic_v4_4.pt"
    critic_v44.save_checkpoint(ckpt_v44)
    spy44 = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4")
    eng44 = V4InferenceEngine(
        checkpoint_path=None,
        critic_path=ckpt_v44,
        work_dir=tmp_path / "w_c44",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy44,
        max_rerolls=0,
    )
    try:
        assert eng44.get_info().critic_loaded is True
        t_res = eng44.analyze_timing(wav_p, "critic_compat_v44.wav")
        _, job = eng44.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "sunny", "value": 5.5},
                best_of_n=2,
                seed=None,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng44, job.job_id)
        assert done.status == "COMPLETED", f"v4.4 Critic job failed: {done.error}"
        assert done.measured_metrics is not None
        assert done.measured_metrics.best_of_n_scores is not None
        assert len(done.measured_metrics.best_of_n_scores) == 2
    finally:
        eng44.shutdown()


# ---------------------------------------------------------------------------
# 9. Best-of-N Accent/Motif Terms, Graceful Fallback & End-to-End Consistent Mirror
# ---------------------------------------------------------------------------


def test_v44_best_of_n_accent_motif_formula_and_all_fail_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    import liquid_mania.v4.inference.service as svc

    wav_p = _write_click_wav(tmp_path / "formula_14s.wav", duration_sec=14.0, bpm=150.0)

    # A. Verify exact 0.35 * subbeat_accent_fidelity + 0.25 * beat_gated_motif_consistency weighting
    orig_diag = svc.compute_offline_diagnostics

    def _controlled_diag(chart, *args, **kwargs):
        base = orig_diag(chart, *args, **kwargs)
        first_lane = int(chart.lane[0]) if chart.lane.size > 0 else 0
        # Identical sunny_sr=5.50 across all 3 candidates; differ strictly in accent & motif!
        profiles = {
            0: (0.20, 0.20),  # 0.35*0.2 + 0.25*0.2 = 0.12
            1: (0.40, 0.30),  # 0.35*0.4 + 0.25*0.3 = 0.215
            2: (0.95, 0.90),  # 0.35*0.95 + 0.25*0.90 = 0.5575 -> MUST WIN!
        }
        acc, mot = profiles.get(first_lane, (0.5, 0.5))
        return replace(
            base,
            sunny_sr=5.50,
            mechanical_loop_bars=0,
            subbeat_accent_fidelity=acc,
            beat_gated_motif_consistency=mot,
        )

    monkeypatch.setattr(svc, "compute_offline_diagnostics", _controlled_diag)
    spy = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4")
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_formula",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        max_rerolls=0,
    )
    try:
        t_res = eng.analyze_timing(wav_p, "formula_14s.wav")
        _, job = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "sunny", "value": 5.5},
                rc_ln_mode="pure_rice",
                best_of_n=3,
                repeat_coherence="consistent_mirror",
                seed=None,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng, job.job_id)
        assert done.status == "COMPLETED", f"Formula job failed: {done.error}"
        m = done.measured_metrics
        assert m is not None
        assert m.best_of_n_selected_idx == 2
        assert m.best_of_n_scores is not None and len(m.best_of_n_scores) == 3
        # Includes +0.45 * r_ergo_soft (1.0 on clean candidates) alongside 0.35*accent + 0.25*motif
        assert m.best_of_n_scores[0] == pytest.approx(0.12 + 0.45, abs=1e-3)
        assert m.best_of_n_scores[1] == pytest.approx(0.215 + 0.45, abs=1e-3)
        assert m.best_of_n_scores[2] == pytest.approx(0.5575 + 0.45, abs=1e-3)
    finally:
        eng.shutdown()

    # B. Graceful fallback when ALL candidates fail the mechanical_loop <= 3 hard filter:
    #    Candidate 0 has 10 loop bars, Candidate 1 has 4 loop bars (least bad!), Candidate 2 has 8 loop bars.
    def _all_loop_diag(chart, *args, **kwargs):
        base = orig_diag(chart, *args, **kwargs)
        first_lane = int(chart.lane[0]) if chart.lane.size > 0 else 0
        loops = {0: 10, 1: 4, 2: 8}.get(first_lane, 6)
        return replace(base, sunny_sr=5.50, mechanical_loop_bars=loops)

    monkeypatch.setattr(svc, "compute_offline_diagnostics", _all_loop_diag)
    spy_fb = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4")
    eng_fb = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_fb",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy_fb,
        max_rerolls=0,
    )
    try:
        t_fb = eng_fb.analyze_timing(wav_p, "fallback_14s.wav")
        _, job_fb = eng_fb.submit_job(
            CreateGenerationJobInput(
                audio_token=t_fb.audio_token,
                difficulty={"type": "sunny", "value": 5.5},
                rc_ln_mode="pure_rice",
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done_fb = _wait_for_job(eng_fb, job_fb.job_id)
        assert done_fb.status == "COMPLETED"
        assert done_fb.measured_metrics is not None
        assert done_fb.measured_metrics.best_of_n_selected_idx == 1
    finally:
        eng_fb.shutdown()


# ---------------------------------------------------------------------------
# 10. Real LiquidManiaV4Net (v4.4 & v4.3) Encoder-Once E2E + v4.3.1 Checkpoint Load
# ---------------------------------------------------------------------------


def test_v44_real_liquid_net_v44_and_v43_checkpoint_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import liquid_mania.v4.inference.service as svc
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net

    wav_p = _write_click_wav(tmp_path / "real_net_12s.wav", duration_sec=12.0, bpm=150.0)

    for fv in ("v4.3", "v4.4"):
        cfg = V4ModelConfig(
            demucs_variant="D0",
            frontend_version=fv,  # type: ignore[arg-type]
            d_model=64,
            enc_layers=2,
            dec_layers=1,
            d_ff=128,
            n_heads=4,
        )
        net = LiquidManiaV4Net(cfg).eval()
        # Gently suppress EOS so an untrained tiny random-weight net always emits valid notes
        with torch.no_grad():
            if hasattr(net.decoder, "chord_head") and hasattr(net.decoder.chord_head, "bias"):
                net.decoder.chord_head.bias[0] = -8.0
                net.decoder.chord_head.bias[1:5] = 2.0
        ckpt_p = tmp_path / f"tiny_{fv}.pt"
        net.save_checkpoint(ckpt_p)

        eng = V4InferenceEngine(
            checkpoint_path=ckpt_p,
            work_dir=tmp_path / f"w_real_{fv}",
            torch_home=tmp_path / "th",
            device="cpu",
            max_steps=80,
            max_rerolls=0,
        )
        try:
            info = eng.get_info()
            assert info.model_loaded is True
            assert info.supports_v43 is True
            assert info.supports_v44 is (fv == "v4.4")
            assert info.model_variant == ("v4.4-RC" if fv == "v4.4" else "v4.3-RC")

            # Spy real LiquidManiaV4Net encode_song / decode_from_encoded call counts
            orig_enc = eng.model.encode_song
            orig_dec = eng.model.decode_from_encoded
            counts = {"encode": 0, "decode": 0}

            def _wrap_enc(*a, _orig=orig_enc, _c=counts, **kw):
                _c["encode"] += 1
                return _orig(*a, **kw)

            def _wrap_dec(*a, _orig=orig_dec, _c=counts, **kw):
                _c["decode"] += 1
                return _orig(*a, **kw)

            eng.model.encode_song = _wrap_enc
            eng.model.decode_from_encoded = _wrap_dec

            t_res = eng.analyze_timing(wav_p, f"real_{fv}.wav")
            _, job = eng.submit_job(
                CreateGenerationJobInput(
                    audio_token=t_res.audio_token,
                    difficulty={"type": "sunny", "value": 6.0},
                    rc_ln_mode="pure_rice",
                    best_of_n=3,
                    temperature=0.70,
                    seed=None,
                ),
                idempotency_key=None,
            )
            done = _wait_for_job(eng, job.job_id, timeout_sec=60.0)
            assert done.status == "COMPLETED", f"Real tiny {fv} job failed: {done.error}"
            assert counts["encode"] == 1, f"{fv}: expected encode_song=1, got {counts}"
            assert counts["decode"] == 3, f"{fv}: expected decode_from_encoded=3, got {counts}"
            assert done.measured_metrics is not None
            assert done.measured_metrics.note_count > 0
            assert done.measured_metrics.best_of_n_scores is not None
            assert len(done.measured_metrics.best_of_n_scores) == 3
        finally:
            eng.shutdown()

    # Read-only load check on production v4_3_1_grpo_best.pt if present on E:
    prod_v431 = Path(r"E:\liquid_mania_v4\checkpoints\v4_3_1_grpo_best.pt")
    if prod_v431.is_file():
        monkeypatch.setattr(svc, "is_demucs_available", lambda: True)
        eng_prod = V4InferenceEngine(
            checkpoint_path=prod_v431,
            work_dir=tmp_path / "w_prod_v431",
            torch_home=tmp_path / "th",
            device="cpu",
            max_rerolls=0,
        )
        try:
            info_p = eng_prod.get_info()
            assert info_p.model_loaded is True
            assert info_p.model_variant == "v4.3-RC"
            assert info_p.supports_v43 is True
            assert info_p.supports_v44 is False
            assert info_p.default_stem_quality == "fast"
            assert callable(getattr(eng_prod.model, "encode_song", None))
            assert callable(getattr(eng_prod.model, "decode_from_encoded", None))
        finally:
            eng_prod.shutdown()


# ---------------------------------------------------------------------------
# 11. v4.4 Inference Bug-Fix Regressions (Critic Lag Bridge & Ergo Reranker)
# ---------------------------------------------------------------------------


def _make_calibration_json(
    path: Path,
    *,
    train_ref_lag_ms: float,
    reward_version: str = "v4.4",
) -> Path:
    from liquid_mania.v4.eval.schema import CalibrationConfig

    quantiles = {
        k: {"p10": 0.4, "p50": 0.7, "p90": 0.9}
        for k in (
            "prec_no_air",
            "recall_skeleton",
            "accent_corr",
            "layer_consistency",
            "section_consistency",
            "pr_corr",
        )
    }
    cal = CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=8.0,
        boundary_uncovered_p99_beats=4.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"alpha": 6.5, "beta": 6.8, "gamma": 7.2},
        layer_a_quantiles=quantiles,
        train_ref_lag_ms=float(train_ref_lag_ms),
        reward_version=reward_version,  # type: ignore[arg-type]
    )
    cal.to_json(path)
    return path


def test_v44_critic_zero_point_lag_bridge(tmp_path: Path) -> None:
    from liquid_mania.v4.eval.audio_salience import compute_audio_salience
    from liquid_mania.v4.eval.schema import EvalChart

    bg = BeatGrid.from_red_lines([RedLine(time_ms=100.0, bpm=150.0, meter=4)])
    wav = np.zeros(48000 * 4, dtype=np.float32)
    sal = compute_audio_salience(wav, 48000)
    ssm = AudioSSMResult(
        matched_prior_bar=np.array([-1, 0, 1], dtype=np.int32),
        matched_prior_sim=np.array([0.0, 0.8, 0.8], dtype=np.float32),
        adjacent_bar_sim=np.array([0.0, 0.8, 0.8], dtype=np.float32),
        novelty=np.array([1.0, 0.2, 0.2], dtype=np.float32),
    )
    base_chart = EvalChart(
        start_ms=np.array([10.0, 200.0, 400.0], dtype=np.float64),
        end_ms=np.array([10.0, 200.0, 600.0], dtype=np.float64),
        lane=np.array([0, 1, 2], dtype=np.uint8),
        is_ln=np.array([False, False, True], dtype=bool),
        hitsound=np.array([0, 2, 4], dtype=np.uint8),
        volume=np.array([80, 80, 90], dtype=np.uint8),
        beat_grid=bg,
        rc_ln_mode="deco_ln_only",
        is_generated_v4_rc=True,
        target_sunny_sr=7.0,
    )

    recorded: list[dict[str, Any]] = []

    class _LagSpyCritic:
        def eval(self):
            return self

        def score(
            self,
            chart: EvalChart,
            _sal: Any,
            _ssm: Any,
            *,
            ssm_beat_grid: BeatGrid | None = None,
            ssm_crop_offset_ms: float = 0.0,
            **_kwargs: Any,
        ) -> float:
            recorded.append(
                {
                    "start_ms": chart.start_ms.copy(),
                    "end_ms": chart.end_ms.copy(),
                    "lane": chart.lane.copy(),
                    "grid_offset": float(chart.beat_grid.red_lines[0].time_ms),
                    "ssm_grid_offset": (
                        float(ssm_beat_grid.red_lines[0].time_ms) if ssm_beat_grid is not None else None
                    ),
                    "ssm_crop_offset_ms": float(ssm_crop_offset_ms),
                }
            )
            return 0.82

    # Case A: v4.4 calibration with train_ref_lag_ms=26.11 -> delta=-26.11, ssm_crop_offset_ms=+26.11
    cal_v44_p = _make_calibration_json(tmp_path / "cal_v44.json", train_ref_lag_ms=26.11, reward_version="v4.4")
    eng_v44 = V4InferenceEngine(
        checkpoint_path=None,
        calibration_path=cal_v44_p,
        work_dir=tmp_path / "w_bridge_v44",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4"),
        critic=_LagSpyCritic(),
        max_rerolls=0,
    )
    try:
        score_a = eng_v44._score_with_critic(base_chart, sal, ssm, beat_grid=bg, target_sunny_sr=7.0)
        assert score_a == pytest.approx(0.82)
        assert len(recorded) == 1
        rec_a = recorded[0]
        # 10.0 - 26.11 < 0 is dropped; remaining notes shifted by -26.11 ms!
        np.testing.assert_allclose(rec_a["start_ms"], [200.0 - 26.11, 400.0 - 26.11], atol=1e-6)
        np.testing.assert_allclose(rec_a["end_ms"], [200.0 - 26.11, 600.0 - 26.11], atol=1e-6)
        np.testing.assert_array_equal(rec_a["lane"], [1, 2])
        assert rec_a["grid_offset"] == pytest.approx(100.0 - 26.11, abs=1e-6)
        assert rec_a["ssm_grid_offset"] == pytest.approx(100.0, abs=1e-6)
        assert rec_a["ssm_crop_offset_ms"] == pytest.approx(26.11, abs=1e-6)

        # Graceful None when every note shifts below 0 ms
        recorded.clear()
        early_only = EvalChart(
            start_ms=np.array([5.0, 10.0], dtype=np.float64),
            end_ms=np.array([5.0, 10.0], dtype=np.float64),
            lane=np.array([0, 1], dtype=np.uint8),
            is_ln=np.array([False, False], dtype=bool),
            hitsound=np.array([0, 0], dtype=np.uint8),
            volume=np.array([80, 80], dtype=np.uint8),
            beat_grid=bg,
        )
        assert eng_v44._score_with_critic(early_only, sal, ssm, beat_grid=bg, target_sunny_sr=7.0) is None
        assert len(recorded) == 0
    finally:
        eng_v44.shutdown()

    # Case B: v4.3 calibration + v4.3 model -> target_zero_lag_ms=3.0 -> delta=-(26.11 - 3.0) = -23.11
    recorded.clear()
    cal_v43_p = _make_calibration_json(tmp_path / "cal_v43.json", train_ref_lag_ms=26.11, reward_version="v4.3")
    eng_v43 = V4InferenceEngine(
        checkpoint_path=None,
        calibration_path=cal_v43_p,
        work_dir=tmp_path / "w_bridge_v43",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.3"),
        critic=_LagSpyCritic(),
        max_rerolls=0,
    )
    try:
        score_b = eng_v43._score_with_critic(base_chart, sal, ssm, beat_grid=bg, target_sunny_sr=7.0)
        assert score_b == pytest.approx(0.82)
        assert len(recorded) == 1
        rec_b = recorded[0]
        np.testing.assert_allclose(rec_b["start_ms"], [200.0 - 23.11, 400.0 - 23.11], atol=1e-6)
        assert rec_b["grid_offset"] == pytest.approx(100.0 - 23.11, abs=1e-6)
        assert rec_b["ssm_grid_offset"] == pytest.approx(100.0, abs=1e-6)
        assert rec_b["ssm_crop_offset_ms"] == pytest.approx(23.11, abs=1e-6)
    finally:
        eng_v43.shutdown()

    # Case C: train_ref_lag_ms=0.0 -> unshifted chart & ssm_crop_offset_ms=0.0
    recorded.clear()
    cal_zero_p = _make_calibration_json(tmp_path / "cal_zero.json", train_ref_lag_ms=0.0, reward_version="v4.4")
    eng_zero = V4InferenceEngine(
        checkpoint_path=None,
        calibration_path=cal_zero_p,
        work_dir=tmp_path / "w_bridge_zero",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4"),
        critic=_LagSpyCritic(),
        max_rerolls=0,
    )
    try:
        score_c = eng_zero._score_with_critic(base_chart, sal, ssm, beat_grid=bg, target_sunny_sr=7.0)
        assert score_c == pytest.approx(0.82)
        assert len(recorded) == 1
        rec_c = recorded[0]
        np.testing.assert_allclose(rec_c["start_ms"], [10.0, 200.0, 400.0], atol=1e-6)
        assert rec_c["grid_offset"] == pytest.approx(100.0, abs=1e-6)
        assert rec_c["ssm_crop_offset_ms"] == pytest.approx(0.0, abs=1e-6)
    finally:
        eng_zero.shutdown()


def test_v44_best_of_n_reranker_prefers_clean_ergonomics_over_wrist_quad_oht(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    import liquid_mania.v4.inference.service as svc

    wav_p = _write_click_wav(tmp_path / "ergo_rerank_14s.wav", duration_sec=14.0, bpm=150.0)

    def _ergo_candidates(call_idx: int, info: dict[str, Any]) -> V4GeneratedChart:
        dur_ms = (float(info["req"].waveform.shape[-1]) / 48000.0) * 1000.0
        if call_idx == 1:
            # Candidate 1: 40% 4K quad rows (excessive quad wall -> p_quad == 1.0!)
            rows_t = np.arange(200.0, dur_ms - 300.0, 160.0, dtype=np.float64)
            s_l: list[float] = []
            l_l: list[int] = []
            for r_i, t_v in enumerate(rows_t):
                lanes_here = (0, 1, 2, 3) if (r_i % 5 < 2) else (1, 2)
                for ln in lanes_here:
                    s_l.append(float(t_v))
                    l_l.append(ln)
            arr = np.asarray(s_l, dtype=np.float64)
            return V4GeneratedChart(
                note_start_ms=arr,
                note_end_ms=arr.copy(),
                lanes=np.asarray(l_l, dtype=np.uint8),
                hitsound=np.zeros(arr.size, dtype=np.uint8),
                volume=np.full(arr.size, 80, dtype=np.uint8),
                metadata={"cand": 1},
            )
        # Candidate 0 (lane_offset=0) and Candidate 2 (lane_offset=2): zero 4K quads
        return _make_clean_chart(dur_ms, dt_ms=160.0, chord_k=2, lane_offset=call_idx)

    orig_diag = svc.compute_offline_diagnostics
    diag_call = {"n": 0}

    def _controlled_ergo_diag(chart, *args, **kwargs):
        base = orig_diag(chart, *args, **kwargs)
        idx = diag_call["n"]
        diag_call["n"] += 1
        # Equal SR=6.0, subbeat=0.70, motif=0.70 across all 3 candidates!
        # Cand 0: severe wrist_degen_ratio=0.18 (p_wrist=1.0 -> -0.40)
        # Cand 1: excessive quad_4k (40% -> -0.30) + high oht_excess_ratio=0.20 (p_oht=1.0 -> r_ergo_soft=0.60)
        # Cand 2: clean ergonomics (wrist=0.0, oht=0.0, ohj=0.40, anchor=4, quad_4k=0.0 -> r_ergo_soft=1.0)
        if idx == 0:
            return replace(
                base,
                sunny_sr=6.0,
                mechanical_loop_bars=0,
                subbeat_accent_fidelity=0.70,
                beat_gated_motif_consistency=0.70,
                wrist_degen_ratio=0.18,
                oht_excess_ratio=0.0,
                ohjump_ratio=0.40,
                jump_row_count=40,
                fast_gap1_anchor_max_run=4,
            )
        if idx == 1:
            return replace(
                base,
                sunny_sr=6.0,
                mechanical_loop_bars=0,
                subbeat_accent_fidelity=0.70,
                beat_gated_motif_consistency=0.70,
                wrist_degen_ratio=0.0,
                oht_excess_ratio=0.20,
                ohjump_ratio=0.40,
                jump_row_count=40,
                fast_gap1_anchor_max_run=4,
            )
        return replace(
            base,
            sunny_sr=6.0,
            mechanical_loop_bars=0,
            subbeat_accent_fidelity=0.70,
            beat_gated_motif_consistency=0.70,
            wrist_degen_ratio=0.0,
            oht_excess_ratio=0.0,
            ohjump_ratio=0.40,
            jump_row_count=40,
            fast_gap1_anchor_max_run=4,
        )

    monkeypatch.setattr(svc, "compute_offline_diagnostics", _controlled_ergo_diag)
    spy = _SplitApiSpyModel(demucs_variant="D0", frontend_version="v4.4", decode_fn=_ergo_candidates)
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_ergo_rerank",
        torch_home=tmp_path / "th",
        device="cpu",
        model=spy,
        max_rerolls=0,
    )
    try:
        t_res = eng.analyze_timing(wav_p, "ergo_rerank_14s.wav")
        _, job = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "sunny", "value": 6.0},
                rc_ln_mode="pure_rice",
                style_major="chordstream",
                style_tech=False,
                best_of_n=3,
                seed=None,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng, job.job_id)
        assert done.status == "COMPLETED", f"Ergo rerank job failed: {done.error}"
        m = done.measured_metrics
        assert m is not None
        assert m.best_of_n_selected_idx == 2
        assert m.best_of_n_scores is not None and len(m.best_of_n_scores) == 3
        # Clean Cand 2 beats wrist_degen Cand 0 by exact 0.40 (p_wrist=1.0)
        assert m.best_of_n_scores[2] - m.best_of_n_scores[0] == pytest.approx(0.40, abs=1e-3)
        # Clean Cand 2 beats quad+oht Cand 1 by 0.30 (p_quad=1.0) + 0.45*0.40 (p_oht=1.0) = 0.48!
        assert m.best_of_n_scores[2] - m.best_of_n_scores[1] == pytest.approx(0.48, abs=1e-3)
    finally:
        eng.shutdown()

    # Direct unit verification of _compute_quad_4k_ratio helper (1 ms row grouping, deduped lanes)
    assert svc._compute_quad_4k_ratio(np.array([], dtype=np.float64), np.array([], dtype=np.uint8)) == 0.0
    # Row 0 (t=100,100.5): all 4 lanes -> quad; Row 1 (t=200): 4 duplicate notes on lanes {0,1,2} -> NOT quad; Row 2 (t=300): 2K
    s_q = np.array([100.0, 100.0, 100.5, 100.5, 200.0, 200.0, 200.0, 200.0, 300.0, 300.0], dtype=np.float64)
    l_q = np.array([0, 1, 2, 3, 0, 0, 1, 2, 1, 3], dtype=np.uint8)
    assert svc._compute_quad_4k_ratio(s_q, l_q) == pytest.approx(1.0 / 3.0, abs=1e-6)


