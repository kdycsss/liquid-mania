"""Comprehensive unit, API, security, eviction, D1 offload, and CUDA SLA tests for Wave-4 Studio."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import uuid

from pydantic import ValidationError
import pytest

from liquid_mania.v4.dataset.schema import (
    DAN_TIERS,
    STYLE_MAJORS,
    STYLE_SUBTYPES_BY_MAJOR,
)


@pytest.fixture(autouse=True)
def _redirect_tempfile_to_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test temporary file strictly under tmp_path (on E: via --basetemp)."""
    tdir = tmp_path / "tmp"
    tdir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(tdir))


# ---------------------------------------------------------------------------
# Group 1: Pydantic v2 Schemas, extra="forbid", Dynamic Vocabularies & Validation
# ---------------------------------------------------------------------------


def test_group1_dynamic_vocab_parity_and_valid_requests() -> None:
    from liquid_mania.v4.inference.schemas import (
        CreateGenerationJobInput,
        DanTarget,
        EvalSummary,
        JobListResponse,
        JobRecord,
        ModelSwitchRequest,
        OsuTimingImportResponse,
        PaginationMeta,
        PostGenerationMetrics,
        PreviewDataResponse,
        PreviewRedLine,
        SectionPreviewItem,
        SectionStyleOverride,
        SunnySrTarget,
        SystemInfoResponse,
        validate_idempotency_key,
    )

    tok = str(uuid.uuid4())
    # Default cfg_scale=1.0, tech_cfg_scale=1.4, temperature=0.85 (v4.4 calibrated defaults), rc_ln_mode="deco_ln_only", Auto style
    req_dan = CreateGenerationJobInput(
        audio_token=tok,
        difficulty={"type": "dan", "tier": DAN_TIERS[-1]},
    )
    assert str(req_dan.audio_token) == tok
    assert isinstance(req_dan.difficulty, DanTarget)
    assert req_dan.difficulty.tier == DAN_TIERS[-1]
    assert req_dan.cfg_scale == pytest.approx(1.0)
    assert req_dan.tech_cfg_scale == pytest.approx(1.4)
    assert req_dan.temperature == pytest.approx(0.85)
    assert req_dan.rc_ln_mode == "deco_ln_only"
    assert req_dan.style_major is None
    assert req_dan.style_subtype is None
    assert req_dan.style_tech is False
    assert req_dan.section_overrides == []

    req_sunny = CreateGenerationJobInput(
        audio_token=tok,
        rc_ln_mode="pure_rice",
        difficulty={"type": "sunny", "value": 7.63},
        style_major="jacks",
        style_subtype="minijacks",
        style_tech=True,
        section_overrides=[
            SectionStyleOverride(section_index=0, start_sec=0.0, end_sec=12.0, mode="rest"),
            SectionStyleOverride(
                section_index=1,
                start_sec=12.0,
                end_sec=36.0,
                mode="style",
                major="stream",
                subtype="rolls",
                tech=False,
            ),
        ],
        cfg_scale=1.5,
        temperature=1.0,
        bpm_override=180.0,
        offset_ms_override=-50.5,
        title="My\r\nTitle\nLine",
        artist="  \r\n  ",
        seed=42,
    )
    assert isinstance(req_sunny.difficulty, SunnySrTarget)
    assert req_sunny.title == "My Title Line"
    assert req_sunny.artist is None
    assert len(req_sunny.section_overrides) == 2

    # Standalone Tech (no major) & every canonical DAN_TIER + Major/Subtype combination accepted
    req_tech_only = CreateGenerationJobInput(
        audio_token=tok,
        difficulty={"type": "dan", "tier": "gamma"},
        style_tech=True,
    )
    assert req_tech_only.style_major is None and req_tech_only.style_tech is True

    for tier in DAN_TIERS:
        m = CreateGenerationJobInput(audio_token=tok, difficulty={"type": "dan", "tier": tier})
        assert isinstance(m.difficulty, DanTarget) and m.difficulty.tier == tier
    for maj in STYLE_MAJORS:
        m_only = CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "sunny", "value": 5.0},
            style_major=maj,
        )
        assert m_only.style_major == maj and m_only.style_subtype is None
        for sub in STYLE_SUBTYPES_BY_MAJOR[maj]:
            m_sub = CreateGenerationJobInput(
                audio_token=tok,
                difficulty={"type": "sunny", "value": 5.0},
                style_major=maj,
                style_subtype=sub,
                style_tech=True,
            )
            assert m_sub.style_major == maj and m_sub.style_subtype == sub

    # Idempotency-Key validation helper
    assert validate_idempotency_key(None) is None
    assert validate_idempotency_key("key-abc_123.XYZ") == "key-abc_123.XYZ"
    for bad_key in ("", "has space", "bad\nline", "x" * 129, "non-ascii-\u2603"):
        with pytest.raises(ValueError):
            validate_idempotency_key(bad_key)

    # ModelSwitchRequest, OsuTimingImportResponse, PreviewDataResponse, JobRecord, JobListResponse
    sw = ModelSwitchRequest(checkpoint_name="v4_1_grpo_best.pt")
    assert sw.checkpoint_name == "v4_1_grpo_best.pt"
    with pytest.raises(ValidationError):
        ModelSwitchRequest(checkpoint_name="a.pt", extra_field=1)  # type: ignore[call-arg]

    osu_imp = OsuTimingImportResponse(
        filename="song.osu",
        primary_bpm=180.0,
        primary_offset_ms=126.122,
        red_line_count=1,
        title="Fastest Crash",
        artist="Camellia",
        mp3_delay_warning="drift detected",
        phase_delta_ms=-26.122,
        suggested_aligned_offset_ms=100.0,
    )
    assert osu_imp.red_line_count == 1

    prev = PreviewDataResponse(
        duration_sec=120.0,
        primary_bpm=180.0,
        primary_offset_ms=100.0,
        waveform_peaks=[0.0, 0.5, 1.0],
        density_heatmap=[0.0, 12.5],
        red_lines=[PreviewRedLine(time_ms=100.0, beat_length_ms=333.333, meter=4)],
        notes=[[100, 100, 0, 0], [433, 1100, 3, 2]],
    )
    assert len(prev.notes) == 2

    ev = EvalSummary(
        prec_no_air=0.85,
        recall_skeleton=0.75,
        max_active_gap_beats=4.0,
        accent_corr=0.45,
        layer_consistency=0.65,
        section_consistency=0.82,
        pr_corr=0.25,
        mechanical_loop_bars=1,
    )
    pm = PostGenerationMetrics(
        measured_sunny_sr=6.5,
        measured_osu_mania_sr=None,
        note_count=1200,
        ln_count=20,
        stub_ln_count=0,
        primary_bpm=180.0,
        primary_offset_ms=100.0,
        eval_summary=ev,
        eval_badges=None,
    )
    now = datetime.now(timezone.utc)
    jr = JobRecord(
        job_id=str(uuid.uuid4()),
        audio_token=tok,
        filename="song.mp3",
        difficulty=DanTarget(tier="alpha"),
        rc_ln_mode="deco_ln_only",
        status="COMPLETED",
        stage="done",
        created_at=now,
        completed_at=now,
        elapsed_sec=1.23,
        measured_metrics=pm,
        osz_url="/api/v4/jobs/x/osz",
        keysound_preview_url="/api/v4/jobs/x/keysound-preview?mix=keysound_only",
        preview_data_url="/api/v4/jobs/x/preview-data",
        error=None,
    )
    jl = JobListResponse(
        items=[jr],
        pagination=PaginationMeta(page=1, page_size=20, total_items=1, total_pages=1),
    )
    assert jl.pagination.total_pages == 1

    info = SystemInfoResponse(
        model_loaded=False,
        model_variant=None,
        demucs_variant=None,
        demucs_available=True,
        calibration_loaded=False,
        device="cpu",
        rosu_pp_available=False,
        max_upload_mb=50,
        max_duration_sec=360,
        dan_tiers=list(DAN_TIERS),
        style_majors=list(STYLE_MAJORS),
        style_subtypes_by_major={k: list(v) for k, v in STYLE_SUBTYPES_BY_MAJOR.items()},
        supports_v43=True,
        songformer_available=False,
        checkpoint_name=None,
        available_checkpoints=[],
        checkpoint_switching_enabled=False,
    )
    assert info.checkpoint_switching_enabled is False
    assert info.supports_v43 is True


def test_group1_schema_rejections() -> None:
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput, EvalSummary

    tok = str(uuid.uuid4())

    # Rejects "nps" via extra="forbid"
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            nps=12.0,  # type: ignore[call-arg]
        )

    # Rejects neither / invalid difficulty discriminator / mixed fields
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(audio_token=tok)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha", "value": 5.0},
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "nps", "value": 10.0},
        )

    # Rejects malformed UUID4 ("-" * 36 and UUIDv1)
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token="-" * 36,  # type: ignore[arg-type]
            difficulty={"type": "dan", "tier": "alpha"},
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=str(uuid.uuid1()),
            difficulty={"type": "dan", "tier": "alpha"},
        )

    # Clean-break v4.3: rejects legacy flat style_tags/negative_style_tags, orphan subtype, cross-major subtype, invalid overrides
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            style_tags=["tech"],  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            negative_style_tags=["stream"],  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            style_major=None,
            style_subtype="minijacks",
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            style_major="stream",
            style_subtype="chordjacks",
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            section_overrides=[
                {"section_index": 0, "start_sec": 0.0, "end_sec": 10.0, "mode": "rest", "major": "jacks"}
            ],
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            section_overrides=[
                {"section_index": 0, "start_sec": 0.0, "end_sec": 10.0, "mode": "style"}
            ],
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            section_overrides=[
                {"section_index": 1, "start_sec": 0.0, "end_sec": 8.0, "mode": "rest"},
                {"section_index": 1, "start_sec": 8.0, "end_sec": 16.0, "mode": "rest"},
            ],
        )

    # Rejects out-of-range seed, cfg_scale, temperature, sunny value
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            seed=-1,
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "dan", "tier": "alpha"},
            seed=2**32,
        )
    with pytest.raises(ValidationError):
        CreateGenerationJobInput(
            audio_token=tok,
            difficulty={"type": "sunny", "value": 12.5},
        )

    # EvalSummary forbids extra keys
    with pytest.raises(ValidationError):
        EvalSummary(
            prec_no_air=0.8,
            recall_skeleton=0.8,
            max_active_gap_beats=2.0,
            accent_corr=0.4,
            layer_consistency=0.6,
            section_consistency=0.8,
            pr_corr=0.1,
            mechanical_loop_bars=1,
            extra_metric=1.0,  # type: ignore[call-arg]
        )


# ---------------------------------------------------------------------------
# Shared Helpers for Phase 2-3 Engine & API Tests
# ---------------------------------------------------------------------------


def _write_click_wav(path: Path, *, duration_sec: float = 12.0, bpm: float = 150.0, sr: int = 48000) -> Path:
    """Create a deterministic 48 kHz mono PCM16 click-track WAV without external audio tools."""
    import wave
    import numpy as np

    n_samples = int(round(duration_sec * sr))
    sig = np.zeros(n_samples, dtype=np.float32)
    step = int(round((60.0 / bpm) * sr))
    click_len = min(int(0.015 * sr), step)
    t_click = np.arange(click_len, dtype=np.float32) / float(sr)
    click = (0.7 * np.sin(2.0 * np.pi * 1000.0 * t_click) * np.exp(-t_click / 0.004)).astype(np.float32)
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


def _transcode_audio_fixture(src_wav: Path, dst_path: Path, extra_args: list[str]) -> Path:
    import subprocess

    cmd = ["ffmpeg", "-nostdin", "-vn", "-v", "error", "-y", "-i", str(src_wav), *extra_args, str(dst_path)]
    proc = subprocess.run(cmd, capture_output=True, timeout=30.0, check=False)
    assert proc.returncode == 0, f"ffmpeg fixture encode failed: {proc.stderr.decode('utf-8', errors='replace')}"
    return dst_path


def _make_calibration_json(path: Path, *, drop_key: str | None = None) -> Path:
    from liquid_mania.v4.eval.schema import CalibrationConfig, LAYER_A_QUANTILE_KEYS

    quantiles = {
        k: {"p10": 0.1, "p50": 0.5, "p90": 0.8, "p99": 0.95}
        for k in LAYER_A_QUANTILE_KEYS
        if k != drop_key
    }
    cal = CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=16.0,
        boundary_uncovered_p99_beats=64.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"alpha": 6.5},
        layer_a_quantiles=quantiles,
        train_ref_lag_ms=0.0,
    )
    cal.to_json(path)
    return path


class _StubV4Model:
    """Lightweight deterministic DI model matching LiquidManiaV4Net's public inference interface."""

    def __init__(
        self,
        *,
        demucs_variant: str = "D0",
        frontend_version: str = "v4.0",
        chart_fn=None,
        device_str: str = "cpu",
    ) -> None:
        import torch
        from liquid_mania.v4.model.liquid_v4_net import V4ModelConfig

        self.config = V4ModelConfig(
            demucs_variant=demucs_variant,  # type: ignore[arg-type]
            frontend_version=frontend_version,  # type: ignore[arg-type]
        )
        self._param = torch.nn.Parameter(torch.zeros(1, device=device_str))
        self.to_calls: list[str] = []
        self.generate_calls: list = []
        self.chart_fn = chart_fn
        self.fail_to_device_once = False
        self.fail_to_device_error: Exception | None = None

    def parameters(self):
        yield self._param

    def eval(self):
        return self

    def to(self, device):
        dev_str = str(device)
        self.to_calls.append(dev_str)
        if self.fail_to_device_once and dev_str != "cpu":
            self.fail_to_device_once = False
            if self.fail_to_device_error is not None:
                raise self.fail_to_device_error
        return self

    def generate(self, req, *, max_steps: int = 8000):
        import numpy as np
        from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

        self.generate_calls.append((req, max_steps))
        if self.chart_fn is not None:
            return self.chart_fn(req, max_steps)

        # Default valid chart aligned on beats (with 1 clean >=1.0-beat LN in deco_ln_only)
        bl_ms = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        t0 = max(100.0, float(req.beat_grid.red_lines[0].time_ms))
        starts = [t0 + i * bl_ms for i in range(16)]
        ends = list(starts)
        lanes = [i % 4 for i in range(16)]
        if req.rc_ln_mode == "deco_ln_only":
            # Make note 0 a clean 1.5-beat LN on lane 0 (next lane-0 note is at i=4 -> 4 beats away)
            ends[0] = starts[0] + 1.5 * bl_ms
        hs = [2 if i % 4 == 0 else 0 for i in range(16)]
        vols = [80] * 16
        return V4GeneratedChart(
            note_start_ms=np.array(starts, dtype=np.float64),
            note_end_ms=np.array(ends, dtype=np.float64),
            lanes=np.array(lanes, dtype=np.uint8),
            hitsound=np.array(hs, dtype=np.uint8),
            volume=np.array(vols, dtype=np.uint8),
            metadata={"stub": True},
        )


def _wait_for_job(engine, job_id: str, timeout_sec: float = 15.0):
    import time

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        rec = engine.get_job(job_id)
        if rec.status in ("COMPLETED", "FAILED"):
            return rec
        time.sleep(0.02)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_sec}s")


# ---------------------------------------------------------------------------
# Phase 2 Engine Unit Tests (service.py)
# ---------------------------------------------------------------------------


def test_phase2_configure_runtime_dirs_and_zero_init_env_pollution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys
    import types
    import torch
    from liquid_mania.v4.inference import V4InferenceEngine, configure_runtime_dirs

    # Save & verify V4InferenceEngine.__init__ does NOT mutate os.environ
    monkeypatch.setenv("TORCH_HOME", "SENTINEL_TORCH_HOME")
    monkeypatch.setenv("HF_HOME", "SENTINEL_HF_HOME")
    engine = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "work_init",
        torch_home=tmp_path / "torch_init",
        device="cpu",
    )
    try:
        assert os.environ["TORCH_HOME"] == "SENTINEL_TORCH_HOME"
        assert os.environ["HF_HOME"] == "SENTINEL_HF_HOME"
    finally:
        engine.shutdown()

    # Fake huggingface_hub.constants in sys.modules to confirm live patching
    fake_hf_pkg = types.ModuleType("huggingface_hub")
    fake_hf_const = types.ModuleType("huggingface_hub.constants")
    fake_hf_const.HF_HOME = "C:/bad"  # type: ignore[attr-defined]
    fake_hf_const.HF_HUB_CACHE = "C:/bad/hub"  # type: ignore[attr-defined]
    fake_hf_const.HUGGINGFACE_HUB_CACHE = "C:/bad/hub"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_pkg)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hf_const)

    work_dir = tmp_path / "runtime_work"
    torch_home = tmp_path / "runtime_torch"
    monkeypatch.setenv("TMPDIR", "OLD")
    monkeypatch.setenv("TMP", "OLD")
    monkeypatch.setenv("TEMP", "OLD")
    monkeypatch.setenv("HF_HUB_CACHE", "OLD")
    orig_hub_dir = torch.hub.get_dir()
    try:
        configure_runtime_dirs(work_dir, torch_home)
        assert (work_dir / "tmp").is_dir()
        assert torch_home.is_dir()
        assert (torch_home / "huggingface" / "hub").is_dir()
        assert Path(tempfile.gettempdir()) == work_dir / "tmp"
        assert os.environ["TMP"] == str(work_dir / "tmp")
        assert os.environ["TEMP"] == str(work_dir / "tmp")
        assert os.environ["TORCH_HOME"] == str(torch_home)
        assert os.environ["HF_HOME"] == str(torch_home / "huggingface")
        assert os.environ["HF_HUB_CACHE"] == str(torch_home / "huggingface" / "hub")
        assert fake_hf_const.HF_HOME == str(torch_home / "huggingface")
        assert fake_hf_const.HF_HUB_CACHE == str(torch_home / "huggingface" / "hub")
        assert Path(torch.hub.get_dir()) == torch_home
    finally:
        torch.hub.set_dir(orig_hub_dir)


def test_phase2_build_generation_request_mapping() -> None:
    import numpy as np
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.inference.service import build_generation_request
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    grid = BeatGrid.from_red_lines([RedLine(time_ms=100.0, bpm=150.0, meter=4)])
    wav = np.zeros(48000, dtype=np.float32)

    req_sunny = CreateGenerationJobInput(
        audio_token=str(uuid.uuid4()),
        difficulty={"type": "sunny", "value": 7.63},
    )
    gen_req = build_generation_request(req_sunny, wav, grid, model_supports_v43=True)
    assert gen_req.diff_token == "sunny:7.75"
    assert gen_req.style_major is None
    assert gen_req.style_subtype is None
    assert gen_req.style_tech is False
    assert gen_req.top_p == pytest.approx(0.92)
    assert gen_req.cfg_scale == pytest.approx(1.0)
    assert gen_req.tech_cfg_scale == pytest.approx(1.4)
    assert gen_req.temperature == pytest.approx(0.85)

    req_dan = CreateGenerationJobInput(
        audio_token=str(uuid.uuid4()),
        difficulty={"type": "dan", "tier": "gamma"},
        style_major="jacks",
        style_subtype="minijacks",
        style_tech=True,
        section_overrides=[{"section_index": 0, "start_sec": 0.0, "end_sec": 10.0, "mode": "rest"}],
        rc_ln_mode="pure_rice",
        seed=7,
    )
    gen_dan = build_generation_request(req_dan, wav, grid, model_supports_v43=True)
    assert gen_dan.diff_token == "dan:gamma"
    assert gen_dan.style_major == "jacks"
    assert gen_dan.style_subtype == "minijacks"
    assert gen_dan.style_tech is True
    assert len(gen_dan.section_overrides) == 1 and gen_dan.section_overrides[0]["mode"] == "rest"
    assert gen_dan.rc_ln_mode == "pure_rice"
    assert gen_dan.seed == 7

    # Legacy v4.2 checkpoint fallback preserves best-effort tags cleanly
    gen_legacy = build_generation_request(req_dan, wav, grid, model_supports_v43=False)
    assert gen_legacy.style_tags == ("minijack", "tech")
    assert gen_legacy.style_major is None


def test_phase2_calibration_validation_and_badges(tmp_path: Path) -> None:
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput

    # Missing required quantile key raises ValueError at startup
    bad_cal = _make_calibration_json(tmp_path / "bad_cal.json", drop_key="accent_corr")
    with pytest.raises(ValueError, match="accent_corr"):
        V4InferenceEngine(
            checkpoint_path=None,
            work_dir=tmp_path / "w_bad",
            torch_home=tmp_path / "th",
            device="cpu",
            calibration_path=bad_cal,
        )

    good_cal = _make_calibration_json(tmp_path / "good_cal.json")
    wav_path = _write_click_wav(tmp_path / "track.wav", duration_sec=12.0, bpm=150.0)

    # With calibration -> eval_badges populated for all 8 EvalSummary keys
    eng_cal = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_cal",
        torch_home=tmp_path / "th",
        device="cpu",
        calibration_path=good_cal,
        model=_StubV4Model(demucs_variant="D0"),
    )
    try:
        assert eng_cal.get_info().calibration_loaded is True
        timing = eng_cal.analyze_timing(wav_path, "Artist - Song.WAV")
        status_code, job = eng_cal.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "alpha"},
            ),
            idempotency_key=None,
        )
        assert status_code == 202
        done = _wait_for_job(eng_cal, job.job_id)
        assert done.status == "COMPLETED"
        assert done.measured_metrics is not None
        assert done.measured_metrics.eval_badges is not None
        assert set(done.measured_metrics.eval_badges.keys()) == {
            "prec_no_air",
            "recall_skeleton",
            "max_active_gap_beats",
            "accent_corr",
            "layer_consistency",
            "section_consistency",
            "pr_corr",
            "mechanical_loop_bars",
        }
        assert done.preview_data_url == f"/api/v4/jobs/{job.job_id}/preview-data"
    finally:
        eng_cal.shutdown()

    # Without calibration -> eval_badges is None
    eng_no_cal = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_nocal",
        torch_home=tmp_path / "th",
        device="cpu",
        calibration_path=None,
        model=_StubV4Model(demucs_variant="D0"),
    )
    try:
        assert eng_no_cal.get_info().calibration_loaded is False
        timing = eng_no_cal.analyze_timing(wav_path, "song.wav")
        _, job = eng_no_cal.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "alpha"},
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng_no_cal, job.job_id)
        assert done.status == "COMPLETED"
        assert done.measured_metrics is not None
        assert done.measured_metrics.eval_badges is None
    finally:
        eng_no_cal.shutdown()


def test_phase2_d1_demucs_offload_cache_mono_slicing_and_restore_oom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import torch
    import liquid_mania.v4.inference.service as svc
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput

    # 1. Fail-fast RuntimeError when is_demucs_available() == False for D1 DI model
    monkeypatch.setattr(svc, "is_demucs_available", lambda: False)
    with pytest.raises(RuntimeError, match="demucs"):
        V4InferenceEngine(
            checkpoint_path=None,
            work_dir=tmp_path / "w_nodemucs",
            torch_home=tmp_path / "th",
            device="cpu",
            model=_StubV4Model(demucs_variant="D1"),
        )

    # 2. D1 cold -> offload/restore + fp16 cache + mono slicing; Job #2 -> cache hit + pre-allocated (5, S) float32
    monkeypatch.setattr(svc, "is_demucs_available", lambda: True)
    sep_calls: list[Path] = []
    mono_ndims: list[int] = []

    orig_extract = svc.extract_shared_100hz_features
    orig_ssm = svc.compute_audio_ssm
    orig_diag = svc.compute_offline_diagnostics
    orig_render = svc.render_keysound_wav

    def _spy_extract(wav, *args, **kwargs):
        mono_ndims.append(np.asarray(wav).ndim)
        return orig_extract(wav, *args, **kwargs)

    def _spy_ssm(wav, *args, **kwargs):
        if wav is not None:
            mono_ndims.append(np.asarray(wav).ndim)
        return orig_ssm(wav, *args, **kwargs)

    def _spy_diag(chart, wav=None, *args, **kwargs):
        if wav is not None:
            mono_ndims.append(np.asarray(wav).ndim)
        return orig_diag(chart, wav, *args, **kwargs)

    def _spy_render(chart, orig_wav=None, *args, **kwargs):
        if orig_wav is not None:
            mono_ndims.append(np.asarray(orig_wav).ndim)
        return orig_render(chart, orig_wav, *args, **kwargs)

    def _fake_separate(path: Path, *, device: str, torch_home: Path, timeout_sec: float, max_duration_sec: float):
        sep_calls.append(Path(path))
        mix = svc.decode_file_mono_48k(path, max_duration_sec=max_duration_sec)
        stems = np.zeros((5, mix.shape[0]), dtype=np.float32)
        stems[0] = mix
        stems[1] = mix * 0.5
        stems[2] = mix * 0.25
        return stems

    monkeypatch.setattr(svc, "extract_shared_100hz_features", _spy_extract)
    monkeypatch.setattr(svc, "compute_audio_ssm", _spy_ssm)
    monkeypatch.setattr(svc, "compute_offline_diagnostics", _spy_diag)
    monkeypatch.setattr(svc, "render_keysound_wav", _spy_render)
    monkeypatch.setattr(svc, "separate_file_5ch_48k", _fake_separate)

    wav_path = _write_click_wav(tmp_path / "d1_song.wav", duration_sec=12.0, bpm=150.0)
    stub = _StubV4Model(demucs_variant="D1")
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_d1",
        torch_home=tmp_path / "th",
        device="cpu",
        model=stub,
    )
    try:
        timing = eng.analyze_timing(wav_path, "d1_song.wav")

        # Job 1 (cold D1 miss)
        _, j1 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "alpha"},
            ),
            idempotency_key=None,
        )
        done1 = _wait_for_job(eng, j1.job_id)
        assert done1.status == "COMPLETED"
        assert len(sep_calls) == 1
        assert stub.generate_calls[0][0].waveform.shape[0] == 5
        assert stub.generate_calls[0][0].waveform.dtype == np.float32
        assert "cpu" in stub.to_calls
        assert all(nd == 1 for nd in mono_ndims)

        # Job 2 (cached D1 hit -> zero second Demucs call, pre-allocated (5, S) float32)
        _, j2 = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "beta"},
            ),
            idempotency_key=None,
        )
        done2 = _wait_for_job(eng, j2.job_id)
        assert done2.status == "COMPLETED"
        assert len(sep_calls) == 1
        assert stub.generate_calls[1][0].waveform.shape[0] == 5
        assert stub.generate_calls[1][0].waveform.dtype == np.float32
    finally:
        eng.shutdown()

    # 3. Fail-fast restore OOM recovery -> Job #1 fails cleanly with model on CPU, Job #2 reconciles post-separation
    stub_oom = _StubV4Model(demucs_variant="D1")
    eng_oom = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_d1_oom",
        torch_home=tmp_path / "th",
        device="cpu",
        model=stub_oom,
    )
    try:
        # Simulate non-CPU target device name on restore check via monkeypatched device object
        eng_oom.device = torch.device("meta")
        stub_oom.fail_to_device_once = True
        stub_oom.fail_to_device_error = torch.cuda.OutOfMemoryError("simulated restore OOM")

        timing = eng_oom.analyze_timing(wav_path, "d1_oom.wav")
        _, j1 = eng_oom.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "alpha"},
            ),
            idempotency_key=None,
        )
        done1 = _wait_for_job(eng_oom, j1.job_id)
        assert done1.status == "FAILED"
        assert done1.error is not None and done1.error.code == "INTERNAL_ERROR"
        # Restore OOM left model cleanly on CPU (no split state)
        assert stub_oom.to_calls[-1] == "cpu"

        # Job #2 succeeds: reconciles device strictly after D1 cache hit and before generate()
        stub_oom.to_calls.clear()
        _, j2 = eng_oom.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "alpha"},
            ),
            idempotency_key=None,
        )
        done2 = _wait_for_job(eng_oom, j2.job_id)
        assert done2.status == "COMPLETED"
        assert "meta" in stub_oom.to_calls
    finally:
        eng_oom.shutdown()


def test_phase2_osu_import_mp3_drift_and_zero_silent_mutation(tmp_path: Path) -> None:
    from liquid_mania.v4.inference import V4InferenceEngine

    wav_path = _write_click_wav(tmp_path / "fc.wav", duration_sec=12.0, bpm=150.0)
    mp3_path = _transcode_audio_fixture(wav_path, tmp_path / "fc.mp3", ["-c:a", "libmp3lame", "-b:a", "128k"])

    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_osu",
        torch_home=tmp_path / "th",
        device="cpu",
    )
    try:
        timing = eng.analyze_timing(mp3_path, "Camellia - Fastest Crash.MP3")
        assert timing.audio_format == "mp3"

        # Build a valid .osu shifted by +26.122 ms from ArrowVortex PCM offset
        shifted_offset = timing.primary_offset_ms + 26.122
        beat_len = 60000.0 / timing.primary_bpm
        osu_bytes = (
            "osu file format v14\n\n"
            "[General]\nAudioFilename: audio.mp3\nMode: 3\n\n"
            "[Metadata]\nTitle:Fastest Crash\nArtist:Camellia\n\n"
            "[Difficulty]\nCircleSize:4\nOverallDifficulty:8\n\n"
            f"[TimingPoints]\n{shifted_offset:.3f},{beat_len:.9f},4,1,0,100,1,0\n\n"
            "[HitObjects]\n64,192,1000,1,0,0:0:0:0:\n"
        ).encode("utf-8")

        imp = eng.import_osu_timing(osu_bytes, "fastest.osu", audio_token=timing.audio_token)
        # Zero silent mutation: imported primary_offset_ms matches .osu verbatim!
        assert imp.primary_offset_ms == pytest.approx(shifted_offset, abs=1e-3)
        assert imp.primary_bpm == pytest.approx(timing.primary_bpm, abs=1e-2)
        assert imp.red_line_count == 1
        assert imp.title == "Fastest Crash"
        assert imp.artist == "Camellia"
        assert imp.mp3_delay_warning is not None
        assert imp.phase_delta_ms == pytest.approx(-26.122, abs=0.5)
        assert imp.suggested_aligned_offset_ms == pytest.approx(timing.primary_offset_ms, abs=0.5)

        # Aligned .osu (within 8 ms) -> warning & suggestion are None
        aligned_osu = osu_bytes.replace(
            f"{shifted_offset:.3f}".encode("utf-8"),
            f"{timing.primary_offset_ms + 2.0:.3f}".encode("utf-8"),
        )
        imp_ok = eng.import_osu_timing(aligned_osu, "aligned.osu", audio_token=timing.audio_token)
        assert imp_ok.mp3_delay_warning is None
        assert imp_ok.suggested_aligned_offset_ms is None
    finally:
        eng.shutdown()


def test_phase2_checkpoint_hot_switch_whitelist_and_busy_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from liquid_mania.v4.inference import APIError, V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    tiny_cfg = V4ModelConfig(d_model=32, enc_layers=1, dec_layers=1, d_ff=64, n_heads=2, d_ptr=16, d_z=8)
    m1 = LiquidManiaV4Net(tiny_cfg)
    m2 = LiquidManiaV4Net(tiny_cfg)
    p1 = ckpt_dir / "model_a.pt"
    p2 = ckpt_dir / "model_b.pt"
    m1.save_checkpoint(p1)
    m2.save_checkpoint(p2)
    # Create decoy outside dir
    outside = tmp_path / "outside.pt"
    m1.save_checkpoint(outside)

    eng = V4InferenceEngine(
        checkpoint_path=p1,
        checkpoint_dir=ckpt_dir,
        work_dir=tmp_path / "w_sw",
        torch_home=tmp_path / "th",
        device="cpu",
    )
    try:
        info = eng.get_info()
        assert info.checkpoint_switching_enabled is True
        assert info.checkpoint_name == "model_a.pt"
        assert info.available_checkpoints == ["model_a.pt", "model_b.pt"]

        # Path traversal & unknown rejected with 404 NOT_FOUND
        for bad_name in ("../outside.pt", "sub/model_b.pt", "missing.pt", "..\\outside.pt"):
            with pytest.raises(APIError) as exc:
                eng.switch_checkpoint(bad_name)
            assert exc.value.status_code == 404
            assert exc.value.code == "NOT_FOUND"

        # Valid switch succeeds
        info2 = eng.switch_checkpoint("model_b.pt")
        assert info2.checkpoint_name == "model_b.pt"
        assert info2.model_loaded is True

        # Busy guard: 503 SERVICE_BUSY while job is RUNNING
        gate = threading.Event()
        started = threading.Event()

        def _slow_chart(req, max_steps):
            started.set()
            gate.wait(timeout=5.0)
            return _StubV4Model().generate(req, max_steps=max_steps)

        eng.model = _StubV4Model(chart_fn=_slow_chart)
        wav_path = _write_click_wav(tmp_path / "sw_song.wav", duration_sec=12.0, bpm=150.0)
        timing = eng.analyze_timing(wav_path, "sw_song.wav")
        _, job = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "alpha"},
            ),
            idempotency_key=None,
        )
        assert started.wait(timeout=5.0)
        with pytest.raises(APIError) as busy_exc:
            eng.switch_checkpoint("model_a.pt")
        assert busy_exc.value.status_code == 503
        assert busy_exc.value.code == "SERVICE_BUSY"
        gate.set()
        _wait_for_job(eng, job.job_id)
    finally:
        eng.shutdown()


def test_phase2_export_invariants_transcode_and_preview_data(tmp_path: Path) -> None:
    import json
    import zipfile
    import numpy as np
    from liquid_mania.v4.dataset.osu_lossless import parse_osu_lossless
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    wav_path = _write_click_wav(tmp_path / "src.wav", duration_sec=12.0, bpm=150.0)
    flac_path = _transcode_audio_fixture(wav_path, tmp_path / "src.flac", ["-c:a", "flac"])
    opus_ogg_path = _transcode_audio_fixture(wav_path, tmp_path / "opus.ogg", ["-c:a", "libopus", "-b:a", "96k"])

    # 1. Valid FLAC & Opus-in-OGG transcode to sibling audio_vorbis.ogg, integer-ms HitObjects, OD=8.0, preview_data.json
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_exp",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(),
    )
    try:
        for path, fname, custom_artist, custom_title in (
            (flac_path, "Art:ist - Ti?tle.FLAC", None, None),
            (opus_ogg_path, "日本語.OGG", "作曲家", "日本語"),
        ):
            timing = eng.analyze_timing(path, fname)
            _, job = eng.submit_job(
                CreateGenerationJobInput(
                    audio_token=timing.audio_token,
                    difficulty={"type": "dan", "tier": "alpha"},
                    rc_ln_mode="deco_ln_only",
                    artist=custom_artist,
                    title=custom_title,
                ),
                idempotency_key=None,
            )
            done = _wait_for_job(eng, job.job_id)
            assert done.status == "COMPLETED"

            # Transcoded sibling exists without overwriting original audio.<ext>
            upload_dir = tmp_path / "w_exp" / "uploads" / timing.audio_token
            assert (upload_dir / "audio_vorbis.ogg").is_file()
            assert (upload_dir / f"audio.{timing.audio_format}").is_file()

            osz_lease = eng.acquire_osz_lease(job.job_id)
            try:
                with zipfile.ZipFile(osz_lease.path, "r") as zf:
                    names = zf.namelist()
                    assert "audio.ogg" in names
                    osu_members = [n for n in names if n.endswith(".osu")]
                    assert len(osu_members) == 1
                    assert ":" not in osu_members[0] and "?" not in osu_members[0]
                    osu_bytes = zf.read(osu_members[0])
                parsed = parse_osu_lossless(osu_bytes)
                assert parsed.overall_difficulty == pytest.approx(8.0)
                assert all(tp.uninherited for tp in parsed.timing_points)
                assert parsed.audio_filename == "audio.ogg"
                # Verify pure integer-ms [HitObjects] strings in serialized .osu
                osu_text = osu_bytes.decode("utf-8")
                ho_section = osu_text.split("[HitObjects]\n", 1)[1].strip().splitlines()
                assert len(ho_section) == 16
                for line in ho_section:
                    cols = line.split(",")
                    assert "." not in cols[2]
                    if int(cols[3]) == 128:
                        end_part = cols[5].split(":", 1)[0]
                        assert "." not in end_part
                # Non-ASCII filename falls back to "chart.osz" in ASCII filename="..."
                if fname.startswith("日本語"):
                    assert 'filename="chart.osz"' in osz_lease.headers["Content-Disposition"]
            finally:
                osz_lease.release()

            # Preview data JSON contract
            prev_lease = eng.acquire_preview_data_lease(job.job_id)
            try:
                pdata = json.loads(prev_lease.path.read_text(encoding="utf-8"))
                assert len(pdata["waveform_peaks"]) == 640
                assert len(pdata["density_heatmap"]) == 160
                assert all(0.0 <= v <= 1.0 for v in pdata["waveform_peaks"])
                assert len(pdata["notes"]) == 16
                assert len(pdata["red_lines"]) >= 1
            finally:
                prev_lease.release()
    finally:
        eng.shutdown()

    # 2. Export invariant violations fail job cleanly & delete partial artifacts
    def _bad_stub_ln(req, _):
        bl = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        return V4GeneratedChart(
            note_start_ms=np.array([1000.0], dtype=np.float64),
            note_end_ms=np.array([1000.0 + 0.5 * bl], dtype=np.float64),  # < 1.0 beat stub!
            lanes=np.array([0], dtype=np.uint8),
            hitsound=np.array([0], dtype=np.uint8),
            volume=np.array([80], dtype=np.uint8),
            metadata={},
        )

    def _bad_overlap(req, _):
        bl = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        return V4GeneratedChart(
            note_start_ms=np.array([1000.0, 1000.0 + 0.5 * bl], dtype=np.float64),
            note_end_ms=np.array([1000.0 + 1.5 * bl, 1000.0 + 0.5 * bl], dtype=np.float64),
            lanes=np.array([1, 1], dtype=np.uint8),
            hitsound=np.array([0, 0], dtype=np.uint8),
            volume=np.array([80, 80], dtype=np.uint8),
            metadata={},
        )

    def _bad_empty(req, _):
        return V4GeneratedChart(
            note_start_ms=np.zeros(0, dtype=np.float64),
            note_end_ms=np.zeros(0, dtype=np.float64),
            lanes=np.zeros(0, dtype=np.uint8),
            hitsound=np.zeros(0, dtype=np.uint8),
            volume=np.zeros(0, dtype=np.uint8),
            metadata={},
        )

    def _bad_nan(req, _):
        return V4GeneratedChart(
            note_start_ms=np.array([float("nan")], dtype=np.float64),
            note_end_ms=np.array([float("nan")], dtype=np.float64),
            lanes=np.array([0], dtype=np.uint8),
            hitsound=np.array([0], dtype=np.uint8),
            volume=np.array([80], dtype=np.uint8),
            metadata={},
        )

    def _bad_pure_rice_ln(req, _):
        bl = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        return V4GeneratedChart(
            note_start_ms=np.array([1000.0], dtype=np.float64),
            note_end_ms=np.array([1000.0 + 2.0 * bl], dtype=np.float64),
            lanes=np.array([0], dtype=np.uint8),
            hitsound=np.array([0], dtype=np.uint8),
            volume=np.array([80], dtype=np.uint8),
            metadata={},
        )

    for idx, (fn, mode) in enumerate(
        [
            (_bad_stub_ln, "deco_ln_only"),
            (_bad_overlap, "deco_ln_only"),
            (_bad_empty, "deco_ln_only"),
            (_bad_nan, "deco_ln_only"),
            (_bad_pure_rice_ln, "pure_rice"),
        ]
    ):
        wdir = tmp_path / f"w_inv_{idx}"
        eng_bad = V4InferenceEngine(
            checkpoint_path=None,
            work_dir=wdir,
            torch_home=tmp_path / "th",
            device="cpu",
            model=_StubV4Model(chart_fn=fn),
        )
        try:
            t = eng_bad.analyze_timing(wav_path, "inv.wav")
            _, j = eng_bad.submit_job(
                CreateGenerationJobInput(
                    audio_token=t.audio_token,
                    difficulty={"type": "dan", "tier": "alpha"},
                    rc_ln_mode=mode,  # type: ignore[arg-type]
                ),
                idempotency_key=None,
            )
            done = _wait_for_job(eng_bad, j.job_id)
            assert done.status == "FAILED"
            assert done.error is not None and done.error.code == "INTERNAL_ERROR"
            assert not (wdir / "jobs" / j.job_id).exists()
        finally:
            eng_bad.shutdown()


# ---------------------------------------------------------------------------
# Phase 3 Tests: Pure-ASGI Middlewares, REST Contracts, Eviction, Range & AST Isolation
# ---------------------------------------------------------------------------


def _make_fast_timing_result(bpm: float = 150.0, offset_ms: float = 100.0):
    from liquid_mania.v4.timing.interface import RedLine, TimingCandidate, TimingResult

    return TimingResult(
        red_lines=(RedLine(time_ms=offset_ms, bpm=bpm, meter=4),),
        primary_bpm=bpm,
        primary_offset_ms=offset_ms,
        confidence=0.92,
        is_variable_bpm=False,
        backend="arrowvortex",
        candidates=(TimingCandidate(bpm=bpm, offset_ms=offset_ms, score=0.92),),
    )


def _upload_audio_via_api(client, wav_path: Path, filename: str = "Artist - Song.wav", **form_data):
    with open(wav_path, "rb") as fh:
        return client.post(
            "/api/v4/timing/analyze",
            files={"file": (filename, fh, "audio/wav")},
            data=form_data,
        )


def test_group1_api_422_model_validator_never_500(tmp_path: Path) -> None:
    from starlette.testclient import TestClient
    from liquid_mania.v4.inference import V4InferenceEngine, create_app

    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_422",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(),
    )
    app = create_app(eng)
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        # Cross-major subtype triggers @model_validator ValueError -> must return 422 JSON, NEVER 500!
        resp = client.post(
            "/api/v4/jobs",
            json={
                "audio_token": str(uuid.uuid4()),
                "difficulty": {"type": "dan", "tier": "alpha"},
                "style_major": "stream",
                "style_subtype": "chordjacks",
            },
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"]["code"] == "VALIDATION_ERROR"
        assert isinstance(body["error"]["details"]["errors"], list)
        assert len(body["error"]["details"]["errors"]) >= 1

        # Extra "nps" rejected with 422 VALIDATION_ERROR
        resp_nps = client.post(
            "/api/v4/jobs",
            json={
                "audio_token": str(uuid.uuid4()),
                "difficulty": {"type": "dan", "tier": "alpha"},
                "nps": 15.0,
            },
        )
        assert resp_nps.status_code == 422
        assert resp_nps.json()["error"]["code"] == "VALIDATION_ERROR"

        # Malformed Idempotency-Key rejected with 422 VALIDATION_ERROR
        resp_key = client.post(
            "/api/v4/jobs",
            headers={"Idempotency-Key": "invalid key with spaces"},
            json={
                "audio_token": str(uuid.uuid4()),
                "difficulty": {"type": "dan", "tier": "alpha"},
            },
        )
        assert resp_key.status_code == 422
        assert resp_key.json()["error"]["code"] == "VALIDATION_ERROR"


def test_group2_upload_limits_audio_validation_override_and_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import liquid_mania.v4.inference.service as svc
    import liquid_mania.v4.inference.web_app as web_mod
    from starlette.testclient import TestClient
    from liquid_mania.v4.inference import V4InferenceEngine, create_app

    wav_path = _write_click_wav(tmp_path / "g2.wav", duration_sec=12.0, bpm=150.0)
    short_wav = _write_click_wav(tmp_path / "short.wav", duration_sec=4.0, bpm=150.0)

    # Track ffprobe calls to verify .ogg-only strict probe (zero ffprobe on .wav/.flac)
    ffprobe_calls: list[list[str]] = []
    orig_subproc_run = svc.subprocess.run

    def _spy_run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]).lower().startswith("ffprobe"):
            ffprobe_calls.append(list(cmd))
        return orig_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(svc.subprocess, "run", _spy_run)

    # 1. Server without checkpoint -> GET /api/v4/info + 503 MODEL_NOT_LOADED
    eng_no_model = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_nomdl",
        torch_home=tmp_path / "th",
        device="cpu",
    )
    with TestClient(create_app(eng_no_model), base_url="http://127.0.0.1") as client:
        info = client.get("/api/v4/info")
        assert info.status_code == 200
        data = info.json()
        assert data["model_loaded"] is False
        assert data["model_variant"] is None
        assert data["demucs_variant"] is None
        assert data["calibration_loaded"] is False
        assert data["dan_tiers"] == list(DAN_TIERS)
        assert data["style_majors"] == list(STYLE_MAJORS)
        assert data["style_subtypes_by_major"] == {k: list(v) for k, v in STYLE_SUBTYPES_BY_MAJOR.items()}
        assert data["supports_v43"] is False
        assert data["checkpoint_switching_enabled"] is False

        # Switching when disabled -> 400 BAD_REQUEST
        sw = client.post("/api/v4/model/switch", json={"checkpoint_name": "a.pt"})
        assert sw.status_code == 400
        assert sw.json()["error"]["code"] == "BAD_REQUEST"

        # Submitting job when model_loaded == False -> 503 MODEL_NOT_LOADED
        r_job = client.post(
            "/api/v4/jobs",
            json={
                "audio_token": str(uuid.uuid4()),
                "difficulty": {"type": "dan", "tier": "alpha"},
            },
        )
        assert r_job.status_code == 503
        assert r_job.json()["error"]["code"] == "MODEL_NOT_LOADED"

    # 2. BodyLimitMiddleware & Upload Validation & Override + RAM-miss Read-Through
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_g2",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(),
    )
    # Use small body limit in a secondary app to test chunked stream _BodyTooLarge without allocating 52 MB RAM
    app_small = create_app(eng, max_body_bytes=64 * 1024)
    with TestClient(app_small, base_url="http://127.0.0.1", raise_server_exceptions=False) as client_sm:
        # Malformed Content-Length -> 400 BAD_REQUEST
        r_bad_cl = client_sm.post(
            "/api/v4/jobs",
            content=b"{}",
            headers={"Content-Length": "not-an-int", "Content-Type": "application/json"},
        )
        assert r_bad_cl.status_code == 400
        assert r_bad_cl.json()["error"]["code"] == "BAD_REQUEST"

        # Pre-spool Content-Length > limit -> 413 PAYLOAD_TOO_LARGE
        r_big_cl = client_sm.post(
            "/api/v4/timing/analyze",
            content=b"x" * (65 * 1024),
        )
        assert r_big_cl.status_code == 413
        assert r_big_cl.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

        # Chunked multipart & JSON transfers (no Content-Length) exceeding limit -> _BodyTooLarge -> 413 PAYLOAD_TOO_LARGE
        def _chunk_multipart():
            yield b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            for _ in range(10):
                yield b"a" * (8 * 1024)
            yield b"\r\n--BOUND--\r\n"

        r_chunked_mp = client_sm.post(
            "/api/v4/timing/analyze",
            headers={"Content-Type": "multipart/form-data; boundary=BOUND"},
            content=_chunk_multipart(),
        )
        assert r_chunked_mp.status_code == 413
        assert r_chunked_mp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

        def _chunk_json():
            yield b'{"pad":"'
            for _ in range(10):
                yield b"x" * (8 * 1024)
            yield b'"}'

        r_chunked_json = client_sm.post(
            "/api/v4/jobs",
            headers={"Content-Type": "application/json"},
            content=_chunk_json(),
        )
        assert r_chunked_json.status_code == 413
        assert r_chunked_json.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

    # Exact file cap > MAX_UPLOAD_BYTES (50 MB) & > MAX_OSU_IMPORT_BYTES (2 MB) via monkeypatched limit
    eng2 = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_g2_full",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(),
    )
    app = create_app(eng2)
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        # Oversized .osu > 2 MB -> 413 PAYLOAD_TOO_LARGE
        big_osu = b"osu file format v14\n" + (b"A" * (2 * 1024 * 1024 + 32))
        r_big_osu = client.post(
            "/api/v4/timing/import-osu",
            files={"file": ("huge.osu", big_osu, "text/plain")},
        )
        assert r_big_osu.status_code == 413
        assert r_big_osu.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

        # Exact audio file cap breach -> 413 & tmp dir cleaned
        monkeypatch.setattr(web_mod, "MAX_UPLOAD_BYTES", 1024)
        r_big_file = client.post(
            "/api/v4/timing/analyze",
            files={"file": ("big.wav", b"0" * 2048, "audio/wav")},
        )
        assert r_big_file.status_code == 413
        assert r_big_file.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
        assert list((tmp_path / "w_g2_full" / "tmp").iterdir()) == []
        monkeypatch.setattr(web_mod, "MAX_UPLOAD_BYTES", svc.MAX_UPLOAD_BYTES)

        # Bad extension -> 400 AUDIO_INVALID & tmp dir cleaned
        r_ext = client.post(
            "/api/v4/timing/analyze",
            files={"file": ("bad.exe", b"not-audio", "application/octet-stream")},
        )
        assert r_ext.status_code == 400
        assert r_ext.json()["error"]["code"] == "AUDIO_INVALID"
        assert list((tmp_path / "w_g2_full" / "tmp").iterdir()) == []

        # Out-of-duration (<10s) -> 400 AUDIO_INVALID & tmp dir cleaned
        r_short = _upload_audio_via_api(client, short_wav, filename="short.WAV")
        assert r_short.status_code == 400
        assert r_short.json()["error"]["code"] == "AUDIO_INVALID"
        assert list((tmp_path / "w_g2_full" / "tmp").iterdir()) == []

        # Invalid bpm_min / bpm_max -> 422 VALIDATION_ERROR
        r_bpm = _upload_audio_via_api(client, wav_path, bpm_min="200", bpm_max="100")
        assert r_bpm.status_code == 422
        assert r_bpm.json()["error"]["code"] == "VALIDATION_ERROR"

        # Valid .WAV upload -> zero ffprobe calls
        ffprobe_calls.clear()
        analyze_calls: list[dict] = []
        orig_analyze = eng2._timing_engine.analyze

        def _spy_analyze(wav, sr, **kwargs):
            analyze_calls.append(dict(kwargs))
            return _make_fast_timing_result(
                bpm=kwargs.get("user_bpm") or 150.0,
                offset_ms=kwargs.get("user_offset_ms") if kwargs.get("user_offset_ms") is not None else 100.0,
            )

        monkeypatch.setattr(eng2._timing_engine, "analyze", _spy_analyze)
        r_ok = _upload_audio_via_api(client, wav_path, filename="Track.WAV", bpm_min="90", bpm_max="210")
        assert r_ok.status_code == 200
        assert len(ffprobe_calls) == 0
        tok = r_ok.json()["audio_token"]
        assert len(analyze_calls) == 1
        assert analyze_calls[0]["bpm_range"] == (90.0, 210.0)

        # Cached timing reuse (no override -> analyze NOT called again)
        r_j1 = client.post(
            "/api/v4/jobs",
            json={"audio_token": tok, "difficulty": {"type": "dan", "tier": "alpha"}},
        )
        assert r_j1.status_code == 202
        done1 = _wait_for_job(eng2, r_j1.json()["job_id"])
        assert done1.status == "COMPLETED"
        assert len(analyze_calls) == 1

        # Clear RAM cache to force read-through decode + override re-run forwarding cached (90, 210)
        with eng2._lock:
            eng2._audio_cache.clear()
        r_j2 = client.post(
            "/api/v4/jobs",
            json={
                "audio_token": tok,
                "difficulty": {"type": "dan", "tier": "alpha"},
                "bpm_override": 175.0,
            },
        )
        assert r_j2.status_code == 202
        done2 = _wait_for_job(eng2, r_j2.json()["job_id"])
        assert done2.status == "COMPLETED"
        assert len(analyze_calls) == 2
        assert analyze_calls[1]["bpm_range"] == (90.0, 210.0)
        assert analyze_calls[1]["user_bpm"] == pytest.approx(175.0)
        assert done2.measured_metrics is not None
        assert done2.measured_metrics.primary_bpm == pytest.approx(175.0)


def test_group3_idempotency_queue_cap_eviction_deferred_deletes_and_pagination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import threading
    from starlette.testclient import TestClient
    from liquid_mania.v4.inference import V4InferenceEngine, create_app

    wav_path = _write_click_wav(tmp_path / "g3.wav", duration_sec=12.0, bpm=150.0)
    gate = threading.Event()
    started = threading.Event()
    block_enabled = {"on": True}

    def _controlled_chart(req, max_steps):
        if block_enabled["on"]:
            started.set()
            gate.wait(timeout=5.0)
        return _StubV4Model().generate(req, max_steps=max_steps)

    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_g3",
        torch_home=tmp_path / "th",
        device="cpu",
        max_queued=1,  # max_queued + 1 == 2 active jobs allowed (1 RUNNING + 1 QUEUED)
        model=_StubV4Model(chart_fn=_controlled_chart),
    )
    monkeypatch.setattr(eng._timing_engine, "analyze", lambda *a, **kw: _make_fast_timing_result())

    with TestClient(create_app(eng), base_url="http://127.0.0.1") as client:
        tok = _upload_audio_via_api(client, wav_path, filename="song1.wav").json()["audio_token"]

        # Rejected 404 MUST NOT persist Idempotency-Key!
        r_404 = client.post(
            "/api/v4/jobs",
            headers={"Idempotency-Key": "reusable-after-404"},
            json={"audio_token": str(uuid.uuid4()), "difficulty": {"type": "dan", "tier": "alpha"}},
        )
        assert r_404.status_code == 404

        payload_1 = {"audio_token": tok, "difficulty": {"type": "dan", "tier": "alpha"}}
        r1 = client.post("/api/v4/jobs", headers={"Idempotency-Key": "reusable-after-404"}, json=payload_1)
        assert r1.status_code == 202
        j1_id = r1.json()["job_id"]
        assert started.wait(timeout=5.0)

        # In-flight same key + same payload -> 409 IDEMPOTENCY_CONFLICT with details.job_id
        r_conflict = client.post("/api/v4/jobs", headers={"Idempotency-Key": "reusable-after-404"}, json=payload_1)
        assert r_conflict.status_code == 409
        assert r_conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
        assert r_conflict.json()["error"]["details"]["job_id"] == j1_id

        # Same key + different payload -> 422 IDEMPOTENCY_PAYLOAD_MISMATCH
        r_mismatch = client.post(
            "/api/v4/jobs",
            headers={"Idempotency-Key": "reusable-after-404"},
            json={"audio_token": tok, "difficulty": {"type": "dan", "tier": "beta"}},
        )
        assert r_mismatch.status_code == 422
        assert r_mismatch.json()["error"]["code"] == "IDEMPOTENCY_PAYLOAD_MISMATCH"

        # Before COMPLETED -> /osz, /keysound-preview, /preview-data return 409 JOB_NOT_READY
        for ep in (
            f"/api/v4/jobs/{j1_id}/osz",
            f"/api/v4/jobs/{j1_id}/keysound-preview",
            f"/api/v4/jobs/{j1_id}/preview-data",
        ):
            r_nr = client.get(ep)
            assert r_nr.status_code == 409
            assert r_nr.json()["error"]["code"] == "JOB_NOT_READY"

        # Queue 2nd job (active_count == 2 == max_queued + 1) -> accepted 202
        r2 = client.post(
            "/api/v4/jobs",
            json={"audio_token": tok, "difficulty": {"type": "dan", "tier": "beta"}},
        )
        assert r2.status_code == 202
        j2_id = r2.json()["job_id"]

        # 3rd concurrent job exceeds max_queued + 1 -> 503 SERVICE_BUSY (and key not stored!)
        r3_busy = client.post(
            "/api/v4/jobs",
            headers={"Idempotency-Key": "key-after-503"},
            json={"audio_token": tok, "difficulty": {"type": "dan", "tier": "gamma"}},
        )
        assert r3_busy.status_code == 503
        assert r3_busy.json()["error"]["code"] == "SERVICE_BUSY"

        # Release worker so j1 and j2 complete cleanly
        block_enabled["on"] = False
        gate.set()
        done1 = _wait_for_job(eng, j1_id)
        done2 = _wait_for_job(eng, j2_id)
        assert done1.status == "COMPLETED" and done2.status == "COMPLETED"

        # Completed replay -> 200 with identical job_id
        r_replay = client.post("/api/v4/jobs", headers={"Idempotency-Key": "reusable-after-404"}, json=payload_1)
        assert r_replay.status_code == 200
        assert r_replay.json()["job_id"] == j1_id

        # Key from rejected 503 was never persisted -> succeeds now
        r3_ok = client.post(
            "/api/v4/jobs",
            headers={"Idempotency-Key": "key-after-503"},
            json={"audio_token": tok, "difficulty": {"type": "dan", "tier": "gamma"}},
        )
        assert r3_ok.status_code == 202
        j3_id = r3_ok.json()["job_id"]
        _wait_for_job(eng, j3_id)

        # Pagination: created_at DESC, page_size=2 over 3 jobs -> 2 pages
        p1 = client.get("/api/v4/jobs?page=1&page_size=2").json()
        p2 = client.get("/api/v4/jobs?page=2&page_size=2").json()
        assert p1["pagination"] == {"page": 1, "page_size": 2, "total_items": 3, "total_pages": 2}
        assert [it["job_id"] for it in p1["items"]] == [j3_id, j2_id]
        assert [it["job_id"] for it in p2["items"]] == [j1_id]

        # Tier-1 Per-Job Eviction + Lease Pinning + _deferred_deletes WinError 32 immunity
        # Pin j1 via lease; trigger tight byte cap when j4 finishes -> j2 evicted (oldest unpinned), j1 & upload preserved!
        lease_j1 = eng.acquire_osz_lease(j1_id)
        try:
            orig_rmtree = shutil.rmtree
            winerr_locked = {"locked": True}

            def _flaky_rmtree(p, *args, **kwargs):
                if winerr_locked["locked"] and Path(p).name == j2_id:
                    raise PermissionError("Simulated WinError 32 file in use")
                return orig_rmtree(p, *args, **kwargs)

            monkeypatch.setattr(shutil, "rmtree", _flaky_rmtree)
            # Set tiny cap so Tier-1 must evict j2 & j3 while j1 (pinned) & j4 (triggering exempt) survive!
            eng.max_work_dir_bytes = 1
            r4 = client.post(
                "/api/v4/jobs",
                json={"audio_token": tok, "difficulty": {"type": "dan", "tier": "delta"}},
            )
            assert r4.status_code == 202
            j4_id = r4.json()["job_id"]
            done4 = _wait_for_job(eng, j4_id)
            assert done4.status == "COMPLETED"

            # Parent upload & j1 (pinned) & j4 (triggering exempt) MUST survive!
            assert (tmp_path / "w_g3" / "uploads" / tok).is_dir()
            assert client.get(f"/api/v4/jobs/{j1_id}").status_code == 200
            assert client.get(f"/api/v4/jobs/{j4_id}").status_code == 200
            # j2 and j3 were evicted -> 404, and j2 dir stays safely in _deferred_deletes while WinError 32 persists
            assert client.get(f"/api/v4/jobs/{j2_id}").status_code == 404
            assert (tmp_path / "w_g3" / "jobs" / j2_id) in eng._deferred_deletes

            # Once file lock clears, subsequent sweep retries _deferred_deletes and deletes it cleanly
            winerr_locked["locked"] = False
            monkeypatch.setattr(shutil, "rmtree", orig_rmtree)
            eng._sweep_ttl()
            assert (tmp_path / "w_g3" / "jobs" / j2_id) not in eng._deferred_deletes
            assert not (tmp_path / "w_g3" / "jobs" / j2_id).exists()
        finally:
            lease_j1.release()

        # Tier-2 Idle Session Eviction: upload a 2nd session under tiny byte cap -> evicts idle session 1 + children + cache!
        r_sess2 = _upload_audio_via_api(client, wav_path, filename="song2.wav")
        assert r_sess2.status_code == 200
        tok2 = r_sess2.json()["audio_token"]
        assert tok2 != tok
        assert not (tmp_path / "w_g3" / "uploads" / tok).exists()
        assert client.get(f"/api/v4/jobs/{j1_id}").status_code == 404
        assert client.get(f"/api/v4/jobs/{j4_id}").status_code == 404
        assert tok not in eng._audio_cache


def test_group4_range_streaming_preview_endpoint_static_allowlist_and_500_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from starlette.testclient import TestClient
    from liquid_mania.v4.inference import V4InferenceEngine, create_app

    wav_path = _write_click_wav(tmp_path / "g4.wav", duration_sec=12.0, bpm=150.0)
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_g4",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(),
    )
    monkeypatch.setattr(eng._timing_engine, "analyze", lambda *a, **kw: _make_fast_timing_result())
    app = create_app(eng)

    # Add a synthetic crashing route to verify global 500 handler redacts tracebacks
    @app.get("/api/v4/_test_boom")
    def _boom():
        raise RuntimeError("SECRET_STACK_DETAIL_DO_NOT_LEAK")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        # 500 redaction
        r_boom = client.get("/api/v4/_test_boom")
        assert r_boom.status_code == 500
        assert r_boom.json()["error"]["code"] == "INTERNAL_ERROR"
        assert "SECRET_STACK_DETAIL_DO_NOT_LEAK" not in r_boom.text
        assert "Traceback" not in r_boom.text

        # Static allowlist & traversal protection
        for bad_asset in ("../web_app.py", "service.py", "index_v4.html", "subdir/studio.js", "missing.js"):
            r_bad = client.get(f"/static/{bad_asset}")
            assert r_bad.status_code == 404
            assert r_bad.json()["error"]["code"] == "NOT_FOUND"

        for js_asset in ("shader.js", "playfield.js"):
            r_js = client.get(f"/static/{js_asset}")
            assert r_js.status_code == 200
            assert r_js.headers["x-content-type-options"] == "nosniff"
            assert "text/javascript" in r_js.headers["content-type"]

        # Full job -> Range 206 / 416 streaming + preview-data + osz + lease release verification
        tok = _upload_audio_via_api(client, wav_path, filename="Range - Test.wav").json()["audio_token"]
        r_job = client.post(
            "/api/v4/jobs",
            json={"audio_token": tok, "difficulty": {"type": "dan", "tier": "alpha"}},
        )
        assert r_job.status_code == 202
        jid = r_job.json()["job_id"]
        done = _wait_for_job(eng, jid)
        assert done.status == "COMPLETED"

        # Invalid mix -> 422 VALIDATION_ERROR
        r_bad_mix = client.get(f"/api/v4/jobs/{jid}/keysound-preview?mix=invalid")
        assert r_bad_mix.status_code == 422
        assert r_bad_mix.json()["error"]["code"] == "VALIDATION_ERROR"

        # Valid keysound_only & stereo_ab Range 206 Partial Content + 416 Range Not Satisfiable
        for mix in ("keysound_only", "stereo_ab"):
            r_206 = client.get(
                f"/api/v4/jobs/{jid}/keysound-preview?mix={mix}",
                headers={"Range": "bytes=0-1023"},
            )
            assert r_206.status_code == 206
            assert r_206.headers["content-type"].startswith("audio/wav")
            assert len(r_206.content) == 1024
            assert r_206.content[:4] == b"RIFF"

            r_416 = client.get(
                f"/api/v4/jobs/{jid}/keysound-preview?mix={mix}",
                headers={"Range": "bytes=999999999-"},
            )
            assert r_416.status_code == 416

        # /osz download + /preview-data JSON
        r_osz = client.get(f"/api/v4/jobs/{jid}/osz")
        assert r_osz.status_code == 200
        assert r_osz.headers["content-type"] == "application/octet-stream"
        assert "filename*=UTF-8''" in r_osz.headers["content-disposition"]

        r_prev = client.get(f"/api/v4/jobs/{jid}/preview-data")
        assert r_prev.status_code == 200
        assert r_prev.headers["content-type"].startswith("application/json")
        pdata = r_prev.json()
        assert len(pdata["waveform_peaks"]) == 640
        assert len(pdata["density_heatmap"]) == 160
        assert len(pdata["notes"]) == 16

        # All _PinnedFileResponse leases MUST be cleanly released (pin_count == 0)
        with eng._lock:
            assert eng._jobs[jid].pin_count == 0


def test_group5_localhost_security_asgi_guard_and_ast_isolation(tmp_path: Path) -> None:
    import ast
    from starlette.testclient import TestClient
    from liquid_mania.v4.inference import V4InferenceEngine, create_app

    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_g5",
        torch_home=tmp_path / "th",
        device="cpu",
    )
    app = create_app(eng)

    # Pure-ASGI verification: zero BaseHTTPMiddleware in middleware stack
    for mw in app.user_middleware:
        assert "BaseHTTPMiddleware" not in str(mw.cls)

    with TestClient(app, base_url="http://127.0.0.1:7860", raise_server_exceptions=False) as client:
        # Allowed localhost Hosts (IPv4, localhost, bracketed & unbracketed IPv6)
        for ok_host in ("127.0.0.1:7860", "localhost:7860", "[::1]:7860", "::1"):
            r = client.get("/api/v4/info", headers={"Host": ok_host})
            assert r.status_code == 200, f"Host {ok_host!r} should be allowed"

        # Non-localhost Host rejected on BOTH GET and POST with 403 FORBIDDEN
        for bad_host in ("evil.example.com", "192.168.1.5:7860", "127.0.0.1@evil.com", "localhost:999999"):
            rg = client.get("/api/v4/info", headers={"Host": bad_host})
            assert rg.status_code == 403 and rg.json()["error"]["code"] == "FORBIDDEN"
            rp = client.post("/api/v4/model/switch", headers={"Host": bad_host}, json={"checkpoint_name": "a.pt"})
            assert rp.status_code == 403 and rp.json()["error"]["code"] == "FORBIDDEN"

        # Matching Origin allowed on mutating POST (hits handler 400 switching disabled, NOT 403!)
        r_ok_orig = client.post(
            "/api/v4/model/switch",
            headers={"Host": "127.0.0.1:7860", "Origin": "http://127.0.0.1:7860"},
            json={"checkpoint_name": "a.pt"},
        )
        assert r_ok_orig.status_code == 400

        r_ok_ipv6 = client.post(
            "/api/v4/model/switch",
            headers={"Host": "[::1]:7860", "Origin": "http://[::1]:7860"},
            json={"checkpoint_name": "a.pt"},
        )
        assert r_ok_ipv6.status_code == 400

        # Bad Origins on mutating POST -> 403 FORBIDDEN (HostOriginMiddleware outside BodyLimitMiddleware)
        for bad_origin in (
            "null",
            "NULL",
            "http://evil.com",
            "http://localhost:3000",  # cross-port & cross-host
            "http://127.0.0.1:3000",  # cross-port
            "http://127.0.0.1:7860/path",
            "http://user@127.0.0.1:7860",
            "http://127.0.0.1:99999",
            "ftp://127.0.0.1:7860",
        ):
            r_bad = client.post(
                "/api/v4/model/switch",
                headers={"Host": "127.0.0.1:7860", "Origin": bad_origin},
                json={"checkpoint_name": "a.pt"},
            )
            assert r_bad.status_code == 403, f"Origin {bad_origin!r} must be 403"
            assert r_bad.json()["error"]["code"] == "FORBIDDEN"

        # Cross-origin oversized POST MUST fail with 403 BEFORE BodyLimitMiddleware (413)!
        r_order = client.post(
            "/api/v4/timing/analyze",
            headers={
                "Host": "127.0.0.1:7860",
                "Origin": "http://evil.com",
                "Content-Length": str(100 * 1024 * 1024),
            },
            content=b"tiny",
        )
        assert r_order.status_code == 403
        assert r_order.json()["error"]["code"] == "FORBIDDEN"

    # Raw ASGI check for missing & duplicate Host headers -> 403 FORBIDDEN
    import anyio

    async def _call_asgi(headers: list[tuple[bytes, bytes]]) -> int:
        status_holder: list[int] = []

        async def _recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status_holder.append(int(msg["status"]))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v4/info",
            "raw_path": b"/api/v4/info",
            "query_string": b"",
            "headers": headers,
        }
        await app(scope, _recv, _send)
        return status_holder[0]

    assert anyio.run(_call_asgi, []) == 403
    assert anyio.run(_call_asgi, [(b"host", b"127.0.0.1"), (b"host", b"localhost")]) == 403

    # Static AST check: ZERO legacy/SongFormer-ML imports in src/liquid_mania/v4/inference/,
    # and structure_songformer is strictly lazy inside service.py only!
    inf_dir = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4" / "inference"
    forbidden_prefixes = (
        "liquid_mania.inference",
        "ncps",
        "beat_this",
        "torchaudio",
        "transformers",
        "muq",
        "musicfm",
    )
    py_files = sorted(inf_dir.glob("*.py"))
    assert len(py_files) >= 4
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        top_level_nodes = set(tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_prefixes:
                        assert not (alias.name == bad or alias.name.startswith(f"{bad}.")), (
                            f"Forbidden import {alias.name!r} in {py_path.name}"
                        )
                    if "structure_songformer" in alias.name:
                        assert py_path.name == "service.py" and node not in top_level_nodes, (
                            f"structure_songformer must be lazy inside service.py only (found in {py_path.name})"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_prefixes:
                    assert not (mod == bad or mod.startswith(f"{bad}.")), (
                        f"Forbidden from-import {mod!r} in {py_path.name}"
                    )
                if "structure_songformer" in mod:
                    assert py_path.name == "service.py" and node not in top_level_nodes, (
                        f"structure_songformer must be lazy inside service.py only (found in {py_path.name})"
                    )


def test_group4_ui_static_hygiene_smoke(tmp_path: Path) -> None:
    import re
    from starlette.testclient import TestClient
    from liquid_mania.v4.inference import V4InferenceEngine, create_app

    static_dir = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4" / "inference" / "static"
    required_files = ("index_v4.html", "studio.css", "shader.js", "playfield.js", "studio.js")
    missing = [f for f in required_files if not (static_dir / f).is_file()]
    if missing:
        pytest.skip(f"Frontend static assets not yet landed: {missing}")

    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_ui",
        torch_home=tmp_path / "th",
        device="cpu",
    )
    with TestClient(create_app(eng), base_url="http://127.0.0.1") as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "text/html" in r_html.headers["content-type"]
        html_text = r_html.text

        # Zero external CDN links, zero NPS input fields
        assert "http://" not in html_text and "https://" not in html_text
        assert re.search(r'name\s*=\s*["\']nps["\']|id\s*=\s*["\']nps', html_text, re.IGNORECASE) is None

        for asset in ("studio.css", "shader.js", "playfield.js", "studio.js"):
            r_asset = client.get(f"/static/{asset}")
            assert r_asset.status_code == 200
            assert r_asset.headers["x-content-type-options"] == "nosniff"
            txt = r_asset.text
            assert "http://" not in txt and "https://" not in txt
            if asset.endswith(".js"):
                assert ".innerHTML" not in txt


def test_group6_cuda_sla_benchmark(tmp_path: Path) -> None:
    import os
    import time
    import torch
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Group 6 SLA benchmark")

    wav_path = _write_click_wav(tmp_path / "sla_180s.wav", duration_sec=180.0, bpm=160.0)
    ckpt_env = os.environ.get("LIQUID_MANIA_V4_CHECKPOINT", "").strip()
    ckpt_path = Path(ckpt_env) if ckpt_env else None
    in_mem_model = None if ckpt_path is not None else LiquidManiaV4Net(V4ModelConfig())

    torch.cuda.reset_peak_memory_stats()
    eng = V4InferenceEngine(
        checkpoint_path=ckpt_path,
        work_dir=tmp_path / "w_cuda_sla",
        torch_home=Path(os.environ.get("TORCH_HOME", str(tmp_path / "torch_home"))),
        device="cuda",
        max_steps=2500,
        model=in_mem_model,
    )
    try:
        t0 = time.perf_counter()
        timing = eng.analyze_timing(wav_path, "sla_180s.wav")
        _, job = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "alpha"},
                rc_ln_mode="deco_ln_only",
                seed=42,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng, job.job_id, timeout_sec=60.0)
        elapsed = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / float(1024**3)
        demucs_var = eng.get_info().demucs_variant or "D0"
        budget_sec = 20.0 if demucs_var == "D1" else 15.0

        assert done.status == "COMPLETED", f"CUDA SLA job failed: {done.error}"
        assert peak_gb < 4.0, f"Peak VRAM {peak_gb:.3f} GB exceeded 4.0 GB SLA"
        assert elapsed < budget_sec, f"Elapsed {elapsed:.2f}s exceeded {budget_sec:.1f}s ({demucs_var}) SLA"
    finally:
        eng.shutdown()


def test_phase3_http_model_switch_osu_import_shutdown_and_pinned_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from starlette.testclient import TestClient
    from liquid_mania.v4.inference import V4InferenceEngine, create_app
    from liquid_mania.v4.inference.service import _ArtifactLease
    from liquid_mania.v4.inference.web_app import _PinnedFileResponse, _build_arg_parser
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

    # 1. CLI arg parser defaults
    args = _build_arg_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 7860
    assert args.checkpoint is None
    assert args.checkpoint_dir is None
    assert str(args.work_dir) == r"E:\liquid_mania_v4\tmp\studio"
    assert str(args.torch_home) == r"E:\liquid_mania_v4\cache\torch"

    # 2. _PinnedFileResponse releases lease on __init__ failure (never double-releases)
    released_count = {"n": 0}
    bad_lease = _ArtifactLease(
        path=tmp_path / "does_not_exist.bin",
        media_type="application/octet-stream",
        headers={},
        on_release=lambda: released_count.__setitem__("n", released_count["n"] + 1),
    )
    with pytest.raises(RuntimeError):
        # Force super().__init__ failure via stat_result=invalid or monkeypatched FileResponse.__init__
        import liquid_mania.v4.inference.web_app as wm

        orig_init = wm.FileResponse.__init__

        def _boom_init(self, *a, **kw):
            raise RuntimeError("init boom")

        monkeypatch.setattr(wm.FileResponse, "__init__", _boom_init)
        try:
            _PinnedFileResponse(bad_lease)
        finally:
            monkeypatch.setattr(wm.FileResponse, "__init__", orig_init)
    assert released_count["n"] == 1
    bad_lease.release()  # idempotent
    assert released_count["n"] == 1

    # 3. HTTP POST /api/v4/model/switch & POST /api/v4/timing/import-osu
    ckpt_dir = tmp_path / "http_ckpts"
    ckpt_dir.mkdir()
    tiny_cfg = V4ModelConfig(d_model=32, enc_layers=1, dec_layers=1, d_ff=64, n_heads=2, d_ptr=16, d_z=8)
    LiquidManiaV4Net(tiny_cfg).save_checkpoint(ckpt_dir / "alpha.pt")
    LiquidManiaV4Net(tiny_cfg).save_checkpoint(ckpt_dir / "beta.pt")

    eng = V4InferenceEngine(
        checkpoint_path=ckpt_dir / "alpha.pt",
        work_dir=tmp_path / "w_http_ext",
        torch_home=tmp_path / "th",
        device="cpu",
    )
    monkeypatch.setattr(eng._timing_engine, "analyze", lambda *a, **kw: _make_fast_timing_result(180.0, 100.0))

    with TestClient(create_app(eng), base_url="http://127.0.0.1") as client:
        info = client.get("/api/v4/info").json()
        assert info["checkpoint_switching_enabled"] is True
        assert info["checkpoint_name"] == "alpha.pt"
        assert info["available_checkpoints"] == ["alpha.pt", "beta.pt"]

        # Switch HTTP 200
        r_sw = client.post("/api/v4/model/switch", json={"checkpoint_name": "beta.pt"})
        assert r_sw.status_code == 200
        assert r_sw.json()["checkpoint_name"] == "beta.pt"

        # Traversal HTTP 404
        r_trav = client.post("/api/v4/model/switch", json={"checkpoint_name": "../alpha.pt"})
        assert r_trav.status_code == 404
        assert r_trav.json()["error"]["code"] == "NOT_FOUND"

        # /timing/import-osu valid without audio_token (supports even osu!standard Mode: 0 redline fallback!)
        std_osu = (
            "osu file format v14\n\n[General]\nMode: 0\n\n"
            "[Metadata]\nTitle:Std Song\nArtist:Std Artist\n\n"
            "[TimingPoints]\n126.122,333.333333333,4,1,0,100,1,0\n"
            "2000,-50,4,1,0,100,0,0\n"
        ).encode("utf-8")
        r_imp = client.post(
            "/api/v4/timing/import-osu",
            files={"file": ("std.osu", std_osu, "text/plain")},
        )
        assert r_imp.status_code == 200
        idata = r_imp.json()
        assert idata["primary_bpm"] == pytest.approx(180.0, abs=1e-3)
        assert idata["primary_offset_ms"] == pytest.approx(126.122, abs=1e-3)
        assert idata["red_line_count"] == 1
        assert idata["mp3_delay_warning"] is None

        # /timing/import-osu bad extension -> 400, malformed audio_token -> 422, unknown token -> 404
        r_bad_ext = client.post(
            "/api/v4/timing/import-osu",
            files={"file": ("not_osu.txt", std_osu, "text/plain")},
        )
        assert r_bad_ext.status_code == 400
        r_bad_tok = client.post(
            "/api/v4/timing/import-osu",
            files={"file": ("std.osu", std_osu, "text/plain")},
            data={"audio_token": "not-a-uuid4"},
        )
        assert r_bad_tok.status_code == 422
        r_miss_tok = client.post(
            "/api/v4/timing/import-osu",
            files={"file": ("std.osu", std_osu, "text/plain")},
            data={"audio_token": str(uuid.uuid4())},
        )
        assert r_miss_tok.status_code == 404

    # 4. shutdown() releases lock before executor.shutdown (zero ABBA deadlock!) & rejects new jobs with 503
    started = threading.Event()
    gate = threading.Event()

    def _blocking_gen(req, max_steps):
        started.set()
        gate.wait(timeout=2.0)
        return _StubV4Model().generate(req, max_steps=max_steps)

    eng_sd = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_sd",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(chart_fn=_blocking_gen),
    )
    monkeypatch.setattr(eng_sd._timing_engine, "analyze", lambda *a, **kw: _make_fast_timing_result())
    wav_path = _write_click_wav(tmp_path / "sd.wav", duration_sec=12.0, bpm=150.0)
    t_res = eng_sd.analyze_timing(wav_path, "sd.wav")
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.inference.service import APIError

    _, job_sd = eng_sd.submit_job(
        CreateGenerationJobInput(audio_token=t_res.audio_token, difficulty={"type": "dan", "tier": "alpha"}),
        idempotency_key=None,
    )
    assert started.wait(timeout=5.0)
    # Release gate shortly after shutdown() starts waiting -> must complete without ABBA deadlock!
    threading.Timer(0.15, gate.set).start()
    eng_sd.shutdown()
    assert eng_sd.get_job(job_sd.job_id).status == "COMPLETED"

    with pytest.raises(APIError) as sd_exc:
        eng_sd.submit_job(
            CreateGenerationJobInput(audio_token=t_res.audio_token, difficulty={"type": "dan", "tier": "alpha"}),
            idempotency_key=None,
        )
    assert sd_exc.value.status_code == 503
    assert sd_exc.value.code == "SERVICE_BUSY"


# ---------------------------------------------------------------------------
# Phase 6 Production Hardening Tests: Critic Filter, Anti-EOS & Long-Mix Engine
# ---------------------------------------------------------------------------


def test_phase6_checkpoint_filter_excludes_critic_and_trainer_state(tmp_path: Path) -> None:
    from liquid_mania.v4.inference import APIError, V4InferenceEngine
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

    ckpt_dir = tmp_path / "ckpts_filter"
    ckpt_dir.mkdir()
    tiny_cfg = V4ModelConfig(d_model=32, enc_layers=1, dec_layers=1, d_ff=64, n_heads=2, d_ptr=16, d_z=8)
    m = LiquidManiaV4Net(tiny_cfg)
    p_gen = ckpt_dir / "v4_1_grpo_best.pt"
    m.save_checkpoint(p_gen)
    # Non-generator files that must NOT be exposed in model hot-switch dropdown
    for bad_name in ("craft_critic_v4.pt", "craft_critic_v4_1.pt", "critic_dev.pt", "trainer_state.pt"):
        (ckpt_dir / bad_name).write_bytes(b"non-generator")

    eng = V4InferenceEngine(
        checkpoint_path=p_gen,
        checkpoint_dir=ckpt_dir,
        work_dir=tmp_path / "w_filter",
        torch_home=tmp_path / "th",
        device="cpu",
    )
    try:
        info = eng.get_info()
        assert info.available_checkpoints == ["v4_1_grpo_best.pt"]
        for blocked in ("craft_critic_v4.pt", "craft_critic_v4_1.pt", "critic_dev.pt", "trainer_state.pt"):
            with pytest.raises(APIError) as exc:
                eng.switch_checkpoint(blocked)
            assert exc.value.status_code == 404
            assert exc.value.code == "NOT_FOUND"
    finally:
        eng.shutdown()


def test_phase6_single_song_anti_premature_eos_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    calls: list[float] = []

    def _early_eos_then_full(req, max_steps):
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        calls.append(dur_ms)
        bl_ms = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        if len(calls) == 1:
            # First call stops prematurely at 6.4s on a 30s active song!
            starts = [400.0 + i * bl_ms for i in range(16)]
        else:
            # Continuation fills remaining duration cleanly
            n_notes = max(4, int((dur_ms - 800.0) // bl_ms))
            starts = [400.0 + i * bl_ms for i in range(n_notes)]
        return V4GeneratedChart(
            note_start_ms=np.array(starts, dtype=np.float64),
            note_end_ms=np.array(starts, dtype=np.float64),
            lanes=np.array([i % 4 for i in range(len(starts))], dtype=np.uint8),
            hitsound=np.zeros(len(starts), dtype=np.uint8),
            volume=np.full(len(starts), 80, dtype=np.uint8),
            metadata={"call": len(calls)},
        )

    stub = _StubV4Model(chart_fn=_early_eos_then_full)
    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_eos",
        torch_home=tmp_path / "th",
        device="cpu",
        model=stub,
    )
    try:
        monkeypatch.setattr(eng._timing_engine, "analyze", lambda *a, **kw: _make_fast_timing_result(150.0, 0.0))
        wav_path = _write_click_wav(tmp_path / "active_30s.wav", duration_sec=30.0, bpm=150.0)
        t_res = eng.analyze_timing(wav_path, "active_30s.wav")
        _, job = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "dan", "tier": "gamma"},
                rc_ln_mode="pure_rice",
                seed=7,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng, job.job_id)
        assert done.status == "COMPLETED"
        assert len(calls) >= 2, "Expected automatic premature-<EOS> continuation on 30s active audio"
        assert done.measured_metrics is not None
        assert done.measured_metrics.note_count >= 50
        assert done.measured_metrics.stub_ln_count == 0
    finally:
        eng.shutdown()


def test_phase6_long_mix_trough_segmentation_eos_and_leading_skip_healing(
    tmp_path: Path,
) -> None:
    import json
    import zipfile
    import numpy as np
    from liquid_mania.v4.dataset.osu_lossless import parse_osu_lossless
    from liquid_mania.v4.inference.long_mix import (
        LongMixConfig,
        compute_10hz_rms_db,
        find_active_music_gaps,
        generate_long_mix,
        heal_active_gaps_in_osu,
        plan_trough_segments,
    )
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    # 1. Trough snapping accuracy on synthetic 200s signal with a deep trough at 96.0s
    sr = 48000
    t_arr = np.arange(sr * 200, dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_arr).astype(np.float32)
    sig[int(95.0 * sr) : int(97.0 * sr)] *= 0.01  # planted crossfade dip at 96.0s
    rms_db = compute_10hz_rms_db(sig, sample_rate=sr)
    segs = plan_trough_segments(rms_db, 200.0, target_seg_sec=90.0, search_half_sec=15.0)
    assert len(segs) == 2
    assert abs(segs[0][2] - 96.0) <= 1.2

    # 2. find_active_music_gaps catches BOTH leading <SKIP_BREAK> & tail premature <EOS>, ignores genuine silence
    from liquid_mania.v4.dataset.osu_lossless import LosslessNote

    rms_100s = np.full(1000, -14.0, dtype=np.float32)  # 100s active audio
    rms_100s[400:550] = -60.0  # genuine 15s silence between 40s and 55s
    notes_with_holes = [
        LosslessNote(25000.0 + i * 500.0, 25000.0 + i * 500.0, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(30)  # covers 25s..39.5s
    ] + [
        LosslessNote(55500.0 + i * 500.0, 55500.0 + i * 500.0, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(20)  # covers 55.5s..65s (tail 65s..100s uncharted!)
    ]
    gaps = find_active_music_gaps(
        notes_with_holes, rms_100s, core_start_ms=0.0, core_end_ms=100000.0, min_gap_ms=8000.0
    )
    assert len(gaps) == 2
    assert gaps[0][0] < 1000.0 and gaps[0][1] >= 24000.0  # leading skip caught
    assert gaps[1][0] >= 65000.0 and gaps[1][1] >= 98000.0  # tail premature EOS caught

    # 3. End-to-end generate_long_mix with DI stub simulating BOTH leading skip & early EOS
    wav_path = _write_click_wav(tmp_path / "mini_mix.wav", duration_sec=80.0, bpm=180.0)
    call_idx = {"n": 0}

    def _flaky_longmix_stub(req, max_steps):
        call_idx["n"] += 1
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        bl_ms = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        if call_idx["n"] == 1:
            # Segment 0 primary: plants a 20s LEADING <SKIP_BREAK> (notes start at 22s!)
            starts = [22000.0 + i * bl_ms for i in range(int((dur_ms - 23000.0) // bl_ms))]
        elif call_idx["n"] == 3:
            # Segment 1 primary: plants a premature <EOS> at 15s into a ~40s segment!
            starts = [400.0 + i * bl_ms for i in range(int(15000.0 // bl_ms))]
        else:
            # Healing / continuation calls fill the full sub-window cleanly
            starts = [300.0 + i * bl_ms for i in range(max(4, int((dur_ms - 500.0) // bl_ms)))]
        return V4GeneratedChart(
            note_start_ms=np.array(starts, dtype=np.float64),
            note_end_ms=np.array(starts, dtype=np.float64),
            lanes=np.array([i % 4 for i in range(len(starts))], dtype=np.uint8),
            hitsound=np.zeros(len(starts), dtype=np.uint8),
            volume=np.full(len(starts), 80, dtype=np.uint8),
            metadata={"stub_longmix": call_idx["n"]},
        )

    out_dir = tmp_path / "longmix_out"
    work_dir = tmp_path / "longmix_work"
    cfg = LongMixConfig(
        target_seg_sec=40.0,
        trough_search_half_sec=5.0,
        min_tail_sec=15.0,
        pad_sec=4.0,
        min_heal_gap_ms=8000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
        negative_style_tags=("stream",),
        cfg_scale=1.15,
        max_rerolls=0,
    )
    summary = generate_long_mix(
        audio_path=wav_path,
        out_dir=out_dir,
        work_dir=work_dir,
        torch_home=tmp_path / "th",
        config=cfg,
        model=_StubV4Model(demucs_variant="D0", chart_fn=_flaky_longmix_stub),
        device="cpu",
        title="Mini Mix",
        artist="Test DJ",
    )
    assert summary["global_chart_metrics"]["total_stub_lns"] == 0
    assert summary["global_chart_metrics"]["same_lane_overlaps"] == 0
    assert summary["global_chart_metrics"]["redline_count"] >= 2
    assert summary["global_chart_metrics"]["gaps_ge_8s_active_count"] == 0
    assert summary["conditioning"]["total_heal_passes"] >= 2
    osu_p = Path(summary["outputs"]["osu_path"])
    osz_p = Path(summary["outputs"]["osz_path"])
    assert osu_p.is_file() and osz_p.is_file()
    parsed = parse_osu_lossless(osu_p.read_bytes())
    assert len(parsed.notes) == summary["global_chart_metrics"]["total_notes"]
    with zipfile.ZipFile(osz_p, "r") as zf:
        assert any(n.endswith(".osu") for n in zf.namelist())
        assert wav_path.name in zf.namelist()
    assert json.loads((out_dir / "generation_report.json").read_text(encoding="utf-8"))["global_chart_metrics"]["total_notes"] > 0

    # 4. heal_active_gaps_in_osu patches a planted 22s gap in an existing .osu without disturbing outside notes
    kept_notes = [n for n in parsed.notes if n.start_time_ms < 10000.0 or n.start_time_ms >= 35000.0]
    from liquid_mania.v4.dataset.osu_lossless import LosslessOsuChart, serialize_osu_lossless

    holed_osu_path = tmp_path / "holed.osu"
    holed_chart = LosslessOsuChart(
        title=parsed.title,
        title_unicode=parsed.title_unicode,
        artist=parsed.artist,
        artist_unicode=parsed.artist_unicode,
        creator=parsed.creator,
        version="Holed",
        tags=parsed.tags,
        beatmap_id=None,
        beatmapset_id=None,
        audio_filename=wav_path.name,
        preview_time_ms=0,
        general_sample_set="Normal",
        overall_difficulty=8.0,
        hp_drain_rate=8.0,
        keycount=4,
        timing_points=parsed.timing_points,
        notes=tuple(kept_notes),
    )
    holed_osu_path.write_text(serialize_osu_lossless(holed_chart, include_green_sv=False), encoding="utf-8")

    healed_dir = tmp_path / "healed_out"
    heal_res = heal_active_gaps_in_osu(
        osu_path=holed_osu_path,
        audio_path=wav_path,
        out_dir=healed_dir,
        work_dir=tmp_path / "heal_work",
        torch_home=tmp_path / "th",
        config=cfg,
        model=_StubV4Model(demucs_variant="D0", chart_fn=_flaky_longmix_stub),
        device="cpu",
        min_gap_ms=10000.0,
    )
    assert heal_res["healed_gap_count"] == 1
    assert heal_res["remaining_active_gaps_count"] == 0
    assert heal_res["same_lane_overlaps"] == 0
    healed_parsed = parse_osu_lossless(Path(heal_res["osu_path"]).read_bytes())
    assert len(healed_parsed.notes) > len(kept_notes)


def test_phase6_long_mix_dynamic_seam_handoff_and_short_loud_gap_healing(
    tmp_path: Path,
) -> None:
    """Reproduces the 1:15.52->1:20.90 5.38s seam cutoff & 16:29 short-prepad healer skip bug."""
    import numpy as np
    from liquid_mania.v4.dataset.osu_lossless import (
        LosslessNote,
        LosslessOsuChart,
        LosslessTimingPoint,
        parse_osu_lossless,
        serialize_osu_lossless,
    )
    from liquid_mania.v4.inference.long_mix import (
        LongMixConfig,
        find_active_music_gaps,
        generate_long_mix,
        heal_active_gaps_in_osu,
    )
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    # 1. find_active_music_gaps catches a 5.38s loud (-7 dBFS) seam gap while ignoring a 6s quiet (-45 dBFS) break
    rms_60s = np.full(600, -7.0, dtype=np.float32)
    rms_60s[400:460] = -45.0  # genuine 6s quiet break at 40s..46s
    notes_seam = [
        LosslessNote(1000.0 + i * 250.0, 1000.0 + i * 250.0, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(56)  # 1.0s .. 14.75s
    ] + [
        # 5.38s loud gap: 14.75s -> 20.13s!
        LosslessNote(20130.0 + i * 250.0, 20130.0 + i * 250.0, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(79)  # 20.13s .. 39.63s
    ] + [
        # Quiet 6s break 40s..46s, then resumes 46.2s..59s
        LosslessNote(46200.0 + i * 250.0, 46200.0 + i * 250.0, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(50)
    ]
    loud_gaps = find_active_music_gaps(
        notes_seam, rms_60s, core_start_ms=0.0, core_end_ms=60000.0, min_gap_ms=2500.0, rms_db_floor=-30.0
    )
    assert len(loud_gaps) == 1
    assert 14500.0 <= loud_gaps[0][0] <= 15500.0
    assert 19800.0 <= loud_gaps[0][1] <= 20500.0

    # 1b. Mixed quiet-crossfade (3.3s at -45 dBFS) + loud-drop (5.0s at -15 dBFS) inside one 8.3s gap:
    #     must ignore the quiet fade and surgically isolate ONLY the 5.0s loud drop!
    rms_mixed = np.full(600, -7.0, dtype=np.float32)
    rms_mixed[200:233] = -45.0  # 20.0s..23.3s quiet fade
    rms_mixed[233:283] = -15.0  # 23.3s..28.3s loud drop
    notes_mixed = [
        LosslessNote(1000.0 + i * 250.0, 1000.0 + i * 250.0, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(76)  # 1.0s .. 19.75s
    ] + [
        LosslessNote(28500.0 + i * 250.0, 28500.0 + i * 250.0, i % 4, False, 0, 1, 1, 0, 80, None)
        for i in range(120)  # 28.5s .. 58.25s
    ]
    mixed_gaps = find_active_music_gaps(
        notes_mixed, rms_mixed, core_start_ms=0.0, core_end_ms=60000.0, min_gap_ms=2500.0, rms_db_floor=-30.0
    )
    assert len(mixed_gaps) == 1
    assert 23200.0 <= mixed_gaps[0][0] <= 23500.0
    assert 28200.0 <= mixed_gaps[0][1] <= 28600.0

    # 2. Dynamic Seam Handoff: Segment 0 generates cleanly across trailing pad, Segment 1 cold-starts
    #    with a 15s <SKIP_BREAK> (first note arrives 5s PAST core_start!). Dynamic seam handoff must
    #    bridge the seam using Segment 0's trailing overlap with ZERO >= 2.5s gap and ZERO heal passes!
    wav_path = _write_click_wav(tmp_path / "seam_mix.wav", duration_sec=80.0, bpm=180.0)
    seg_calls = {"n": 0}

    def _cold_skip_seg1_stub(req, max_steps):
        seg_calls["n"] += 1
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        bl_ms = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        if seg_calls["n"] == 1:
            # Segment 0: dense unbroken notes across ENTIRE padded window (including trailing pad!)
            starts = [300.0 + i * bl_ms for i in range(int((dur_ms - 400.0) // bl_ms))]
        else:
            # Segment 1+: cold-start <SKIP_BREAK> skips first 19s of padded window (past 14s pre-pad by 5s!)
            skip_ms = 19000.0
            starts = [skip_ms + i * bl_ms for i in range(max(1, int((dur_ms - skip_ms - 400.0) // bl_ms)))]
        return V4GeneratedChart(
            note_start_ms=np.array(starts, dtype=np.float64),
            note_end_ms=np.array(starts, dtype=np.float64),
            lanes=np.array([i % 4 for i in range(len(starts))], dtype=np.uint8),
            hitsound=np.zeros(len(starts), dtype=np.uint8),
            volume=np.full(len(starts), 80, dtype=np.uint8),
            metadata={"call": seg_calls["n"]},
        )

    cfg = LongMixConfig(
        target_seg_sec=40.0,
        trough_search_half_sec=4.0,
        min_tail_sec=15.0,
        pad_sec=14.0,
        min_heal_gap_ms=2500.0,
        max_heal_passes_per_seg=0,  # Disable post-hoc healing to prove Dynamic Seam Handoff alone bridges it!
        diff_token="dan:zeta",
        style_tags=("chordjack",),
        negative_style_tags=("stream",),
        cfg_scale=1.15,
        max_rerolls=0,
    )
    summary = generate_long_mix(
        audio_path=wav_path,
        out_dir=tmp_path / "seam_out",
        work_dir=tmp_path / "seam_work",
        torch_home=tmp_path / "th",
        config=cfg,
        model=_StubV4Model(demucs_variant="D0", chart_fn=_cold_skip_seg1_stub),
        device="cpu",
        verbose=False,
    )
    assert summary["global_chart_metrics"]["same_lane_overlaps"] == 0
    assert summary["global_chart_metrics"]["max_gap_ms"] < 2500.0

    # 3. Adaptive Pre-Pad Healing in heal_active_gaps_in_osu:
    #    Stub ALWAYS emits a 10s cold-start <SKIP_BREAK> from win_start=0 -> a 2s pre-pad fails with 0 notes,
    #    while adaptive >=14s pre-pad wakes up before g_start_ms and fills the entire 5.5s gap!
    def _always_10s_cold_skip_stub(req, max_steps):
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        bl_ms = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        skip_ms = 10000.0
        if dur_ms <= skip_ms + bl_ms:
            starts: list[float] = []
        else:
            starts = [skip_ms + i * bl_ms for i in range(int((dur_ms - skip_ms - 300.0) // bl_ms))]
        return V4GeneratedChart(
            note_start_ms=np.array(starts, dtype=np.float64),
            note_end_ms=np.array(starts, dtype=np.float64),
            lanes=np.array([i % 4 for i in range(len(starts))], dtype=np.uint8),
            hitsound=np.zeros(len(starts), dtype=np.uint8),
            volume=np.full(len(starts), 80, dtype=np.uint8),
            metadata={},
        )

    # Create continuous loud 60s WAV (sine wave so every 100ms frame is > -15 dBFS!)
    import wave

    loud_wav = tmp_path / "loud_60s.wav"
    sr = 48000
    t_s = np.arange(sr * 60, dtype=np.float32) / float(sr)
    pcm = np.clip(np.round(0.35 * np.sin(2.0 * np.pi * 220.0 * t_s) * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open(str(loud_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    # Plant a 5.5s hole at 30.0s .. 35.5s
    bl = 60000.0 / 180.0
    base_notes = [
        LosslessNote(round(t), round(t), idx % 4, False, 0, 1, 1, 0, 80, None)
        for idx, t in enumerate(np.arange(300.0, 59500.0, bl))
        if not (30000.0 <= t < 35500.0)
    ]
    holed_path = tmp_path / "seam_holed.osu"
    holed_path.write_text(
        serialize_osu_lossless(
            LosslessOsuChart(
                title="LoudMix", title_unicode="LoudMix", artist="DJ", artist_unicode="DJ",
                creator="v4.1", version="Holed5s", tags="", beatmap_id=None, beatmapset_id=None,
                audio_filename=loud_wav.name, preview_time_ms=0, general_sample_set="Normal",
                overall_difficulty=8.0, hp_drain_rate=8.0, keycount=4,
                timing_points=(LosslessTimingPoint(0, 0.0, bl, 4, 1, 0, 100, True, 0),),
                notes=tuple(base_notes),
            ),
            include_green_sv=False,
        ),
        encoding="utf-8",
    )
    heal_res = heal_active_gaps_in_osu(
        osu_path=holed_path,
        audio_path=loud_wav,
        out_dir=tmp_path / "seam_healed",
        work_dir=tmp_path / "seam_heal_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(min_heal_gap_ms=2500.0, active_rms_db_floor=-30.0),
        model=_StubV4Model(demucs_variant="D0", chart_fn=_always_10s_cold_skip_stub),
        device="cpu",
        min_gap_ms=2500.0,
    )
    assert heal_res["healed_gap_count"] == 1
    assert heal_res["added_notes_total"] >= 10
    assert heal_res["remaining_active_gaps_count"] == 0
    assert heal_res["same_lane_overlaps"] == 0

    # 4. Multi-scale pre-pad fallback: stub skips the gap when pre-pad >= 10s (long window starts in
    #    a preceding breakdown) and ONLY emits notes on short pre-pad (<= 6s). Multi-scale ladder must
    #    automatically fall back to 2s/6s pre-pad and heal cleanly!
    def _only_short_prepad_succeeds_stub(req, max_steps):
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        bl_ms = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        # Gap is 5.5s + 6s post-pad = 11.5s; 2s pre-pad -> ~13.5s, 14s pre-pad -> ~25.5s
        if dur_ms > 19000.0:
            starts: list[float] = []
        else:
            starts = [200.0 + i * bl_ms for i in range(int((dur_ms - 400.0) // bl_ms))]
        return V4GeneratedChart(
            note_start_ms=np.array(starts, dtype=np.float64),
            note_end_ms=np.array(starts, dtype=np.float64),
            lanes=np.array([i % 4 for i in range(len(starts))], dtype=np.uint8),
            hitsound=np.zeros(len(starts), dtype=np.uint8),
            volume=np.full(len(starts), 80, dtype=np.uint8),
            metadata={},
        )

    short_res = heal_active_gaps_in_osu(
        osu_path=holed_path,
        audio_path=loud_wav,
        out_dir=tmp_path / "seam_healed_short",
        work_dir=tmp_path / "seam_heal_short_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(min_heal_gap_ms=2500.0, active_rms_db_floor=-30.0),
        model=_StubV4Model(demucs_variant="D0", chart_fn=_only_short_prepad_succeeds_stub),
        device="cpu",
        min_gap_ms=2500.0,
    )
    assert short_res["healed_gap_count"] == 1
    assert short_res["added_notes_total"] >= 10
    assert short_res["remaining_active_gaps_count"] == 0
    assert short_res["same_lane_overlaps"] == 0


def test_phase7_anti_vibro_decode_guard_blocks_fast_single_lane_and_quad_spam() -> None:
    """TDD Slice 1: reproduces 07:52 210 BPM single-lane vibro & 22:05 240 BPM 4K quad-anchor spam."""
    import math
    import numpy as np
    import torch
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.inference.service import build_generation_request
    from liquid_mania.v4.model.liquid_v4_net import (
        LiquidManiaV4Net,
        V4GenerationRequest,
        V4ModelConfig,
        _CHORD_CLASS_TO_LANES_NP,
        _apply_anti_vibro_mask_np,
        _update_fast_jack_state_np,
    )
    from liquid_mania.v4.timing.interface import BeatGrid, RedLine

    # 1. Pure mask unit test: 210 BPM (71ms <= 75ms ultra-fast) caps at 2 consecutive hits on lane 2
    legal_all = np.ones(15, dtype=bool)
    last_ms = np.full(4, -1e9, dtype=np.float64)
    streak = np.zeros(4, dtype=np.int32)
    lane2_mask = _CHORD_CLASS_TO_LANES_NP[3]  # bitmask 4 -> lane 2 only
    assert bool(lane2_mask[2]) and int(np.sum(lane2_mask)) == 1
    _update_fast_jack_state_np(lane2_mask, 1000.0, last_ms, streak, 95.0)
    _update_fast_jack_state_np(lane2_mask, 1071.0, last_ms, streak, 95.0)
    assert streak[2] == 2
    refined = _apply_anti_vibro_mask_np(
        legal_all, 1142.0, last_ms, streak, max_fast_jack_streak=3, fast_jack_dt_ms=95.0
    )
    assert bool(np.any(refined))
    # Every chord touching lane 2 is blocked at 71ms after 2 consecutive hits
    assert not bool(np.any(refined & _CHORD_CLASS_TO_LANES_NP[:, 2]))

    # 2. 180 BPM (83ms in (75, 95]) allows 3 hits, blocks 4th hit
    last_ms.fill(-1e9)
    streak.fill(0)
    for k in range(3):
        _update_fast_jack_state_np(lane2_mask, 1000.0 + k * 83.0, last_ms, streak, 95.0)
    assert streak[2] == 3
    refined_180 = _apply_anti_vibro_mask_np(
        legal_all, 1249.0, last_ms, streak, max_fast_jack_streak=3, fast_jack_dt_ms=95.0
    )
    assert not bool(np.any(refined_180 & _CHORD_CLASS_TO_LANES_NP[:, 2]))
    # Slower 150 BPM (105ms > 95ms) NEVER blocks
    refined_150 = _apply_anti_vibro_mask_np(
        legal_all, 1271.0, last_ms, streak, max_fast_jack_streak=3, fast_jack_dt_ms=95.0
    )
    assert bool(np.all(refined_150))

    # 3. 240 BPM (62.5ms) 4K quad-anchor fallback: all 4 lanes capped -> never deadlocks, blocks 4K (class 14)!
    last_ms.fill(-1e9)
    streak.fill(0)
    quad_mask = _CHORD_CLASS_TO_LANES_NP[14]
    assert int(np.sum(quad_mask)) == 4
    _update_fast_jack_state_np(quad_mask, 2000.0, last_ms, streak, 95.0)
    _update_fast_jack_state_np(quad_mask, 2062.5, last_ms, streak, 95.0)
    refined_quad = _apply_anti_vibro_mask_np(
        legal_all, 2125.0, last_ms, streak, max_fast_jack_streak=3, fast_jack_dt_ms=95.0
    )
    assert bool(np.any(refined_quad))
    assert not bool(refined_quad[14])  # 4K quad blocked
    assert all(int(np.sum(_CHORD_CLASS_TO_LANES_NP[c])) == 1 for c in np.flatnonzero(refined_quad))

    # 4. End-to-end tiny LiquidManiaV4Net.generate(): bias chord_head heavily to lane 2 (class 3)
    torch.manual_seed(42)
    mcfg = V4ModelConfig(
        d_model=64,
        d_ff=128,
        d_z=16,
        enc_layers=1,
        dec_layers=1,
        n_heads=2,
        d_ptr=32,
        trigger_variant="A3",
        demucs_variant="D0",
    )
    net = LiquidManiaV4Net(mcfg).eval()
    with torch.no_grad():
        # Strongly bias chord class 3 (lane 2 only) and bias pointer against SKIP/EOS
        net.decoder.chord_head.bias.zero_()
        net.decoder.chord_head.bias[3] = 25.0
        net.decoder.ptr_k_skip.zero_()
        net.decoder.ptr_k_eos.zero_()
        # Make pointer strongly prefer ~55-75ms steps (210 BPM 1/4 = 71.4ms)
        n_bins = int(net.decoder.bias_t_table.shape[0])
        net.decoder.bias_t_table.fill_(-8.0)
        lo_b = max(0, int(round((math.log1p(45.0) / math.log1p(2500.0)) * (n_bins - 1))))
        hi_b = min(n_bins, int(round((math.log1p(85.0) / math.log1p(2500.0)) * (n_bins - 1))) + 1)
        net.decoder.bias_t_table[lo_b:hi_b] = 12.0

    sr = 48000
    t_arr = np.arange(sr * 3, dtype=np.float32) / float(sr)
    # 210 BPM 1/4 click train (71.43ms spacing) so A3 triggers crisp dense acoustic events
    wav = np.zeros_like(t_arr)
    for k in range(42):
        i0 = int(round((k * 0.0714286) * sr))
        i1 = min(wav.size, i0 + int(0.015 * sr))
        if i1 > i0:
            env = np.exp(-np.arange(i1 - i0, dtype=np.float32) / (0.004 * sr))
            wav[i0:i1] += 0.6 * env * np.sin(2.0 * np.pi * (440.0 + 30.0 * (k % 4)) * np.arange(i1 - i0) / sr)
    grid = BeatGrid.from_red_lines([RedLine(time_ms=0.0, bpm=210.0, meter=4)])

    def _max_fast_lane_streak(chart, dt_lim_ms: float) -> int:
        by_lane: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
        for t_v, l_v in zip(chart.note_start_ms.tolist(), chart.lanes.tolist()):
            by_lane[int(l_v)].append(float(t_v))
        worst = 0
        for times in by_lane.values():
            cur = 0
            prev = -1e9
            for t_v in times:
                cur = cur + 1 if (0.0 < t_v - prev <= dt_lim_ms) else 1
                worst = max(worst, cur)
                prev = t_v
        return worst

    raw_chart = net.generate(
        V4GenerationRequest(
            waveform=wav, beat_grid=grid, diff_token="dan:zeta", rc_ln_mode="pure_rice",
            temperature=0.0, seed=1, max_fast_jack_streak=None,
        ),
        max_steps=40,
    )
    guarded_chart = net.generate(
        V4GenerationRequest(
            waveform=wav, beat_grid=grid, diff_token="dan:zeta", rc_ln_mode="pure_rice",
            temperature=0.0, seed=1, max_fast_jack_streak=3, fast_jack_dt_ms=95.0,
        ),
        max_steps=40,
    )
    assert raw_chart.note_start_ms.size >= 10
    assert guarded_chart.note_start_ms.size >= 10
    assert _max_fast_lane_streak(raw_chart, 95.0) >= 6  # unguarded collapses to single-lane vibro
    assert _max_fast_lane_streak(guarded_chart, 75.0) <= 2
    assert _max_fast_lane_streak(guarded_chart, 95.0) <= 3
    assert guarded_chart.metadata["max_fast_jack_streak"] == 3

    # 5. Studio build_generation_request disables legacy jack-streak cap on v4.3+ (25 ms refractory + GRPO ergonomics)
    #    while preserving max_fast_jack_streak=3 on legacy v4.0/v4.2 checkpoints.
    studio_req_v43 = build_generation_request(
        CreateGenerationJobInput(audio_token=str(uuid.uuid4()), difficulty={"type": "dan", "tier": "zeta"}),
        wav,
        grid,
        model_supports_v43=True,
    )
    assert studio_req_v43.max_fast_jack_streak is None

    studio_req_legacy = build_generation_request(
        CreateGenerationJobInput(audio_token=str(uuid.uuid4()), difficulty={"type": "dan", "tier": "zeta"}),
        wav,
        grid,
        model_supports_v43=False,
    )
    assert studio_req_legacy.max_fast_jack_streak == 3


def test_phase7_segment_quality_gate_and_adaptive_reroll(tmp_path: Path) -> None:
    """TDD Slice 2: quality gate detects light-stream/low-NPS/half-drift/drumless-4K & triggers adaptive reroll."""
    import wave
    import numpy as np
    from liquid_mania.v4.dataset.osu_lossless import LosslessNote
    from liquid_mania.v4.inference.long_mix import (
        LongMixConfig,
        SegmentQualityResult,
        evaluate_segment_quality,
        generate_long_mix,
    )
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    assert LongMixConfig().max_rerolls == 2

    def _make_notes(
        start_ms: float,
        end_ms: float,
        dt_ms: float,
        masks: list[int],
    ) -> list[LosslessNote]:
        out: list[LosslessNote] = []
        t = start_ms
        idx = 0
        while t < end_ms:
            m = masks[idx % len(masks)]
            for ln in range(4):
                if m & (1 << ln):
                    out.append(LosslessNote(round(t), round(t), ln, False, 0, 1, 1, 0, 80, None))
            t += dt_ms
            idx += 1
        return out

    # Dense Zeta chordjack (200 BPM 1/4 = 75ms, 2K/3K/4K with ~65% jacks, ~12.5% 4K -> Sunny ~9.5-10*)
    cj_masks = [0b1101, 0b1011, 0b0111, 0b1100, 0b1111, 0b0011, 0b1010, 0b1110]
    # Light stream collapse (100ms 1K alternating, 0% jacks -> Sunny ~4-5*)
    ls_masks = [0b0001, 0b0010, 0b0100, 0b1000]
    # Jumpstream (no jacks: 0b0011 <-> 0b1100 alternating at 75ms -> 0% jacks!)
    js_masks = [0b0011, 0b1100]
    # Drumless 4K quad spam (50%+ 4K)
    quad_spam_masks = [0b1111, 0b1110, 0b1111, 0b0111]

    rms_loud = np.full(400, -6.0, dtype=np.float32)  # 40s loud audio

    # 1a. Healthy Zeta chordjack passes with penalty == 0 and direction == "ok"
    healthy_notes = _make_notes(0.0, 40000.0, 75.0, cj_masks)
    q_ok = evaluate_segment_quality(
        healthy_notes,
        rms_db_10hz=rms_loud,
        core_start_ms=0.0,
        core_end_ms=40000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
    )
    assert isinstance(q_ok, SegmentQualityResult)
    assert q_ok.passed is True
    assert q_ok.penalty == 0.0
    assert q_ok.direction == "ok"
    assert q_ok.sunny_sr >= 7.5

    # 1b. Light-stream collapse (#3 14:31, #5 19:05, #8 23:34) -> push_harder
    ls_notes = _make_notes(0.0, 40000.0, 100.0, ls_masks)
    q_ls = evaluate_segment_quality(
        ls_notes,
        rms_db_10hz=rms_loud,
        core_start_ms=0.0,
        core_end_ms=40000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
    )
    assert q_ls.passed is False
    assert q_ls.penalty > 0.0
    assert q_ls.direction == "push_harder"
    assert "low_sunny_sr" in q_ls.reasons
    assert "style_drift_low_jack" in q_ls.reasons

    # 1c. Loud-window 1/1-beat collapse (#6 21:08: 8 NPS inside loud -2 dBFS drop) -> push_harder
    collapse_notes = (
        _make_notes(0.0, 14000.0, 75.0, cj_masks)
        + _make_notes(14000.0, 26000.0, 250.0, [0b0011, 0b1100])  # 8 NPS tutorial jumps!
        + _make_notes(26000.0, 40000.0, 75.0, cj_masks)
    )
    q_col = evaluate_segment_quality(
        collapse_notes,
        rms_db_10hz=np.full(400, -2.0, dtype=np.float32),
        core_start_ms=0.0,
        core_end_ms=40000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
    )
    assert q_col.passed is False
    assert q_col.direction == "push_harder"
    assert "loud_window_nps_collapse" in q_col.reasons
    assert q_col.min_loud_window_nps is not None and q_col.min_loud_window_nps < 10.0

    # 1d. Half-chunk style drift (#2 10:47->10:56: 0% jack first 20s, chordjack second 20s) -> push_harder
    drift_notes = (
        _make_notes(0.0, 20000.0, 75.0, js_masks)
        + _make_notes(20000.0, 40000.0, 75.0, cj_masks)
    )
    q_drift = evaluate_segment_quality(
        drift_notes,
        rms_db_10hz=rms_loud,
        core_start_ms=0.0,
        core_end_ms=40000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
    )
    assert q_drift.passed is False
    assert q_drift.direction == "push_harder"
    assert "window_style_drift_low_jack" in q_drift.reasons

    # 1e. Drumless/bassless interlude 4K spam (#7 22:05) -> soften_4k
    interlude_notes = (
        _make_notes(0.0, 15000.0, 75.0, cj_masks)
        + _make_notes(15000.0, 28000.0, 75.0, quad_spam_masks)
        + _make_notes(28000.0, 40000.0, 75.0, cj_masks)
    )
    drums_db = np.full(400, -9.0, dtype=np.float32)
    bass_db = np.full(400, -10.0, dtype=np.float32)
    drums_db[150:280] = -25.0
    bass_db[150:280] = -42.0
    q_4k = evaluate_segment_quality(
        interlude_notes,
        rms_db_10hz=rms_loud,
        core_start_ms=0.0,
        core_end_ms=40000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
        drums_db_10hz=drums_db,
        bass_db_10hz=bass_db,
        stem_start_ms=0.0,
    )
    assert q_4k.passed is False
    assert q_4k.direction == "soften_4k"
    assert "drumless_interlude_4k_spam" in q_4k.reasons
    assert q_4k.max_drumless_4k_pct is not None and q_4k.max_drumless_4k_pct >= 45.0

    # 1f. Quiet ambient segment does NOT falsely fail SR or style drift
    q_quiet = evaluate_segment_quality(
        ls_notes,
        rms_db_10hz=np.full(400, -32.0, dtype=np.float32),
        core_start_ms=0.0,
        core_end_ms=40000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
    )
    assert q_quiet.passed is True

    # 1g. Light drumless vocal interlude (mix=-6dB, drums=-25dB, 10 NPS 1K) inside a chordjack chunk
    #     must NOT falsely trigger loud_window_nps_collapse or window_style_drift_low_jack!
    light_interlude_notes = (
        _make_notes(0.0, 15000.0, 75.0, cj_masks)
        + _make_notes(15000.0, 28000.0, 100.0, ls_masks)
        + _make_notes(28000.0, 40000.0, 75.0, cj_masks)
    )
    q_light_int = evaluate_segment_quality(
        light_interlude_notes,
        rms_db_10hz=rms_loud,
        core_start_ms=0.0,
        core_end_ms=40000.0,
        diff_token="dan:zeta",
        style_tags=("chordjack",),
        drums_db_10hz=drums_db,
        bass_db_10hz=bass_db,
        stem_start_ms=0.0,
    )
    assert "loud_window_nps_collapse" not in q_light_int.reasons
    assert "window_style_drift_low_jack" not in q_light_int.reasons
    assert q_light_int.passed is True

    # 2. End-to-end generate_long_mix reroll tests on a continuous loud 35s WAV (1 segment)
    loud_wav = tmp_path / "loud_35s.wav"
    sr = 48000
    t_s = np.arange(sr * 35, dtype=np.float32) / float(sr)
    pcm = np.clip(np.round(0.45 * np.sin(2.0 * np.pi * 220.0 * t_s) * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open(str(loud_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    def _chart_from_masks(dur_ms: float, dt_ms: float, masks: list[int]) -> V4GeneratedChart:
        starts: list[float] = []
        lanes: list[int] = []
        t = 150.0
        idx = 0
        while t < dur_ms - 150.0:
            m = masks[idx % len(masks)]
            for ln in range(4):
                if m & (1 << ln):
                    starts.append(t)
                    lanes.append(ln)
            t += dt_ms
            idx += 1
        arr_s = np.array(starts, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr_s,
            note_end_ms=arr_s.copy(),
            lanes=np.array(lanes, dtype=np.uint8),
            hitsound=np.zeros(arr_s.size, dtype=np.uint8),
            volume=np.full(arr_s.size, 80, dtype=np.uint8),
            metadata={},
        )

    # 2a. Healthy Candidate 0 -> 0 rerolls (zero extra GPU cost)
    calls_ok: list[float] = []

    def _ok_stub(req, max_steps):
        calls_ok.append(float(req.cfg_scale))
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        return _chart_from_masks(dur_ms, 75.0, cj_masks)

    res_ok = generate_long_mix(
        audio_path=loud_wav,
        out_dir=tmp_path / "rr_ok",
        work_dir=tmp_path / "rr_ok_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(target_seg_sec=60.0, pad_sec=2.0, diff_token="dan:zeta", style_tags=("chordjack",)),
        model=_StubV4Model(demucs_variant="D0", chart_fn=_ok_stub),
        device="cpu",
        verbose=False,
    )
    assert len(calls_ok) == 1
    assert res_ok["conditioning"]["total_rerolls"] == 0

    # 2b. Collapsed Candidate 0 (light stream) -> push_harder bumps cfg_scale -> Candidate 1 passes & stops early
    calls_push: list[tuple[float, tuple[str, ...]]] = []

    def _push_stub(req, max_steps):
        calls_push.append((float(req.cfg_scale), tuple(req.negative_style_tags)))
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        if len(calls_push) == 1:
            return _chart_from_masks(dur_ms, 100.0, ls_masks)
        return _chart_from_masks(dur_ms, 75.0, cj_masks)

    res_push = generate_long_mix(
        audio_path=loud_wav,
        out_dir=tmp_path / "rr_push",
        work_dir=tmp_path / "rr_push_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(target_seg_sec=60.0, pad_sec=2.0, cfg_scale=1.15, max_rerolls=2),
        model=_StubV4Model(demucs_variant="D0", chart_fn=_push_stub),
        device="cpu",
        verbose=False,
    )
    assert len(calls_push) == 2
    assert calls_push[1][0] > calls_push[0][0]  # bumped cfg_scale on push_harder reroll
    assert res_push["conditioning"]["total_rerolls"] == 1
    assert res_push["global_chart_metrics"]["consec_jack_pct"] >= 40.0

    # 2c. Drumless-interlude 4K spam (D1) -> soften_4k lowers cfg_scale & drops interlude 4K spam (1x Demucs!)
    calls_soft: list[float] = []
    demucs_calls = {"n": 0}

    def _drumless_sep(stereo_win, *, target_len_48k, device, torch_home, offload_to_cpu=True):
        demucs_calls["n"] += 1
        stems = np.zeros((4, target_len_48k), dtype=np.float32)
        # drums(0) and bass(1) silent (-45 dB); vocals(2)/other(3) carry the loud interlude
        stems[0, :] = 0.005
        stems[1, :] = 0.002
        stems[2, :] = 0.40
        stems[3, :] = 0.40
        return stems

    def _soft_stub(req, max_steps):
        calls_soft.append(float(req.cfg_scale))
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        if len(calls_soft) == 1:
            return _chart_from_masks(dur_ms, 75.0, quad_spam_masks)
        return _chart_from_masks(dur_ms, 75.0, cj_masks)

    res_soft = generate_long_mix(
        audio_path=loud_wav,
        out_dir=tmp_path / "rr_soft",
        work_dir=tmp_path / "rr_soft_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(target_seg_sec=60.0, pad_sec=2.0, cfg_scale=1.35, max_rerolls=2),
        model=_StubV4Model(demucs_variant="D1", chart_fn=_soft_stub),
        separate_fn=_drumless_sep,
        device="cpu",
        verbose=False,
    )
    assert demucs_calls["n"] == 1  # ZERO extra Demucs passes during rerolls!
    assert len(calls_soft) == 2
    assert calls_soft[1] < calls_soft[0]  # lowered cfg_scale on soften_4k reroll
    assert res_soft["conditioning"]["total_rerolls"] == 1
    assert res_soft["global_chart_metrics"]["chord_4k_pct"] <= 20.0


def test_phase7_tempo_and_phase_drift_segment_splitting(tmp_path: Path) -> None:
    """TDD Slice 3: detects internal BPM jumps (14:31) & same-BPM phase jumps (10:47) without false splits."""
    import wave
    import numpy as np
    from liquid_mania.v4.inference.long_mix import (
        LongMixConfig,
        compute_10hz_rms_db,
        generate_long_mix,
        refine_segments_by_tempo_and_phase,
    )
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart
    from liquid_mania.v4.timing.arrowvortex import ArrowVortexTimingEngine

    sr = 48000

    def _click_sig(dur_s: float, bpm: float, offset_ms: float = 0.0) -> np.ndarray:
        n = int(round(dur_s * sr))
        sig = np.zeros(n, dtype=np.float32)
        bl_s = 60.0 / float(bpm)
        pulse_len = int(0.020 * sr)
        t_p = np.arange(pulse_len, dtype=np.float32) / float(sr)
        pulse = (0.75 * np.exp(-t_p / 0.005) * np.sin(2.0 * np.pi * 660.0 * t_p)).astype(np.float32)
        t_cur = offset_ms / 1000.0
        while t_cur < dur_s:
            i0 = int(round(t_cur * sr))
            if 0 <= i0 < n:
                i1 = min(n, i0 + pulse_len)
                sig[i0:i1] += pulse[: i1 - i0]
            t_cur += bl_s
        return np.clip(sig, -0.98, 0.98)

    engine = ArrowVortexTimingEngine()

    # 1. Clean single-BPM 70s click track -> MUST NOT false-split
    sig_clean = _click_sig(70.0, 180.0, offset_ms=50.0)
    rms_clean = compute_10hz_rms_db(sig_clean, sample_rate=sr)
    ref_clean = refine_segments_by_tempo_and_phase(
        [(0, 0.0, 70.0)],
        sig_clean,
        rms_clean,
        timing_engine=engine,
        bpm_range=(120.0, 280.0),
    )
    assert len(ref_clean) == 1

    # 2. Internal BPM jump (35s @ 170 BPM + 35s @ 220 BPM with crossfade trough at 35s) -> MUST split
    s_left = _click_sig(35.0, 170.0, offset_ms=40.0)
    s_right = _click_sig(35.0, 220.0, offset_ms=40.0)
    sig_bpm_jump = np.concatenate([s_left, s_right])
    sig_bpm_jump[int(34.5 * sr) : int(35.5 * sr)] *= 0.05  # crossfade dip at 35s
    rms_bpm_jump = compute_10hz_rms_db(sig_bpm_jump, sample_rate=sr)
    ref_bpm = refine_segments_by_tempo_and_phase(
        [(0, 0.0, 70.0)],
        sig_bpm_jump,
        rms_bpm_jump,
        timing_engine=engine,
        bpm_range=(120.0, 280.0),
    )
    assert len(ref_bpm) == 2
    split_t = ref_bpm[0][2]
    assert 30.0 <= split_t <= 40.0
    t_l = engine.analyze(sig_bpm_jump[: int(split_t * sr)], sample_rate=sr, bpm_range=(120.0, 280.0))
    t_r = engine.analyze(sig_bpm_jump[int(split_t * sr) :], sample_rate=sr, bpm_range=(120.0, 280.0))
    assert abs(t_l.primary_bpm - 170.0) <= 2.5
    assert abs(t_r.primary_bpm - 220.0) <= 2.5

    # 3. Same-BPM phase jump (35s @ 196 BPM + 35s @ 196 BPM shifted +32ms -> reproduces #2 10:47 drift!)
    p_left = _click_sig(35.0, 196.0, offset_ms=20.0)
    # Exact continuous phase at 35.0s would be (35000 - 20) % bl; shift it by +32ms (half of 1/4 beat = 38ms)!
    bl_196 = 60000.0 / 196.0
    rem_ms = (35000.0 - 20.0) % bl_196
    cont_off_ms = (bl_196 - rem_ms) % bl_196
    shifted_off_ms = (cont_off_ms + 32.0) % bl_196
    p_right = _click_sig(35.0, 196.0, offset_ms=shifted_off_ms)
    sig_phase = np.concatenate([p_left, p_right])
    sig_phase[int(34.6 * sr) : int(35.4 * sr)] *= 0.05
    rms_phase = compute_10hz_rms_db(sig_phase, sample_rate=sr)
    ref_phase = refine_segments_by_tempo_and_phase(
        [(0, 0.0, 70.0)],
        sig_phase,
        rms_phase,
        timing_engine=engine,
        bpm_range=(120.0, 280.0),
    )
    assert len(ref_phase) == 2
    assert 30.0 <= ref_phase[0][2] <= 40.0

    # 4. End-to-end generate_long_mix on the 2-BPM 70s WAV with target_seg_sec=90s auto-splits into 2 redlines
    bpm_wav = tmp_path / "two_bpm_70s.wav"
    pcm = np.clip(np.round(sig_bpm_jump * 32767.0), -32767, 32767).astype(np.int16)
    with wave.open(str(bpm_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    def _simple_stub(req, max_steps):
        dur_ms = (req.waveform.shape[-1] / 48000.0) * 1000.0
        bl = 60000.0 / float(req.beat_grid.red_lines[0].bpm)
        starts = [200.0 + i * bl for i in range(max(4, int((dur_ms - 400.0) // bl)))]
        arr = np.array(starts, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=np.array([i % 4 for i in range(arr.size)], dtype=np.uint8),
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    summary = generate_long_mix(
        audio_path=bpm_wav,
        out_dir=tmp_path / "split_out",
        work_dir=tmp_path / "split_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(target_seg_sec=90.0, pad_sec=2.0, max_rerolls=0),
        model=_StubV4Model(demucs_variant="D0", chart_fn=_simple_stub),
        device="cpu",
        verbose=False,
    )
    assert summary["conditioning"]["tempo_phase_splits"] == 1
    assert summary["global_chart_metrics"]["redline_count"] == 2


def test_phase8_v42_studio_hot_switch_and_yaml_configs(tmp_path: Path) -> None:
    """TDD Task 6 (SPEC-v4_2 §4 & §6): v4.2 YAML configs parse cleanly and Studio hot-switches v4.0 <-> v4.2."""
    import torch
    import yaml

    from liquid_mania.v4.eval.schema import LAYER_A_QUANTILE_KEYS_V42, CalibrationConfig
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4ModelConfig

    repo_root = Path(__file__).resolve().parents[2]
    c_cfg = yaml.safe_load((repo_root / "configs" / "v4" / "critic_v4_2.yaml").read_text(encoding="utf-8"))
    s_cfg = yaml.safe_load((repo_root / "configs" / "v4" / "train_v4_2_sft.yaml").read_text(encoding="utf-8"))
    g_cfg = yaml.safe_load((repo_root / "configs" / "v4" / "train_v4_2_grpo.yaml").read_text(encoding="utf-8"))

    assert c_cfg["critic_version"] == "v4.2" and c_cfg["in_channels"] == 25 and c_cfg["global_align_dim"] == 32
    assert s_cfg["model"]["frontend_version"] == "v4.2"
    assert s_cfg["training"]["freeze_encoder"] is False and s_cfg["training"]["encoder_lr"] == pytest.approx(3.0e-5)
    assert s_cfg["data"]["max_sunny_sr"] == pytest.approx(10.5)
    assert s_cfg["data"]["high_bpm_chordjack_mult"] == pytest.approx(1.5)
    assert g_cfg["grpo"]["total_steps"] == 60
    assert g_cfg["data"]["max_sunny_sr"] == pytest.approx(10.5)
    assert g_cfg["data"]["high_bpm_chordjack_mult"] == pytest.approx(1.5)
    assert V4ModelConfig(**s_cfg["model"]).acoustic_dim == 354

    # Save tiny real v4.0 (216-dim D0) and v4.2 (220-dim D0) checkpoints + calibration_v4_2.json
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True)
    torch.manual_seed(42)
    m40 = LiquidManiaV4Net(
        V4ModelConfig(
            d_model=32, enc_layers=1, dec_layers=1, d_ff=64, n_heads=2, d_ptr=16, d_z=8,
            trigger_variant="A2", demucs_variant="D0", frontend_version="v4.0",
        )
    )
    m42 = LiquidManiaV4Net(
        V4ModelConfig(
            d_model=32, enc_layers=1, dec_layers=1, d_ff=64, n_heads=2, d_ptr=16, d_z=8,
            trigger_variant="A2", demucs_variant="D0", frontend_version="v4.2",
        )
    )
    p40 = ckpt_dir / "v4_1_grpo_best.pt"
    p42 = ckpt_dir / "v4_2_grpo_best.pt"
    m40.save_checkpoint(p40)
    m42.save_checkpoint(p42)

    cal_p = tmp_path / "calibration_v4_2.json"
    CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=12.0,
        boundary_uncovered_p99_beats=24.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"zeta": 9.0},
        layer_a_quantiles={k: {"p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99} for k in LAYER_A_QUANTILE_KEYS_V42},
        reward_version="v4.2",
        fast_vibro_p99_streak_75=3,
        fast_vibro_p99_streak_95=5,
        drumless_4k_p99=0.22,
    ).to_json(cal_p)

    engine = V4InferenceEngine(
        checkpoint_path=p40,
        checkpoint_dir=ckpt_dir,
        calibration_path=cal_p,
        work_dir=tmp_path / "work",
        torch_home=tmp_path / "torch_home",
        device="cpu",
    )
    try:
        assert engine.model.config.frontend_version == "v4.0"
        assert engine.calibration is not None and engine.calibration.reward_version == "v4.2"
        info_42 = engine.switch_checkpoint("v4_2_grpo_best.pt")
        assert info_42.checkpoint_name == "v4_2_grpo_best.pt"
        assert engine.model.config.frontend_version == "v4.2"
        assert engine.model.config.acoustic_dim == 220
        info_40 = engine.switch_checkpoint("v4_1_grpo_best.pt")
        assert info_40.checkpoint_name == "v4_1_grpo_best.pt"
        assert engine.model.config.frontend_version == "v4.0"
        assert engine.model.config.acoustic_dim == 216
    finally:
        engine.shutdown()


def test_phase8_structure_aware_chunking_and_json_loader(tmp_path: Path) -> None:
    """TDD: Optional SongFormer/external structure boundaries snap long-mix cuts & tempo splits without altering defaults."""
    import json
    import numpy as np

    from liquid_mania.v4.inference.long_mix import (
        LongMixConfig,
        generate_long_mix,
        load_structure_boundaries_from_json,
        plan_structure_segments,
        plan_trough_segments,
        refine_segments_by_tempo_and_phase,
    )
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart
    from liquid_mania.v4.timing.arrowvortex import ArrowVortexTimingEngine

    # 1. JSON loader handles both SongFormer {"segments": [...]} and raw [...] formats
    sf_dict = tmp_path / "sf_dict.json"
    sf_dict.write_text(
        json.dumps(
            {
                "duration_sec": 300.0,
                "segments": [
                    {"start": 0.0, "end": 40.0, "label": "intro"},
                    {"start": 40.0, "end": 86.5, "label": "verse"},
                    {"start": 86.5, "end": 178.2, "label": "chorus"},
                    {"start": 178.2, "end": 265.0, "label": "inst"},
                    {"start": 265.0, "end": 300.0, "label": "outro"},
                ],
            }
        ),
        encoding="utf-8",
    )
    sf_list = tmp_path / "sf_list.json"
    sf_list.write_text(
        json.dumps([{"start": 0.0, "end": 86.5, "label": "verse"}, {"start": 86.5, "end": 180.0, "label": "chorus"}]),
        encoding="utf-8",
    )
    b_dict = load_structure_boundaries_from_json(sf_dict)
    assert b_dict == [40.0, 86.5, 178.2, 265.0]
    assert load_structure_boundaries_from_json(sf_list) == [86.5]

    # 2. plan_structure_segments snaps to exact structure boundaries inside search window, ignoring fake RMS dips
    rms_db = np.full(3000, -10.0, dtype=np.float32)
    rms_db[940:960] = -40.0  # artificial RMS trough at 95.0s inside a phrase
    segs_sf = plan_structure_segments(
        b_dict,
        rms_db,
        300.0,
        target_seg_sec=90.0,
        search_half_sec=20.0,
        min_tail_sec=30.0,
    )
    assert segs_sf == [(0, 0.0, 86.5), (1, 86.5, 178.2), (2, 178.2, 265.0), (3, 265.0, 300.0)]

    # Empty boundaries fall back bit-identically to plan_trough_segments
    assert plan_structure_segments([], rms_db, 300.0, target_seg_sec=90.0, search_half_sec=15.0, min_tail_sec=30.0) == (
        plan_trough_segments(rms_db, 300.0, target_seg_sec=90.0, search_half_sec=15.0, min_tail_sec=30.0)
    )

    # 3. refine_segments_by_tempo_and_phase snaps split cut onto an in-window structure boundary
    sr = 48000
    n_tot = int(90.0 * sr)
    wav = np.zeros(n_tot, dtype=np.float32)
    # First 46.2s at 180 BPM, remaining 43.8s at 218 BPM
    split_true = 46.2
    for t_s in np.arange(0.0, split_true, 60.0 / 180.0):
        idx = int(round(t_s * sr))
        if idx + 120 < n_tot:
            wav[idx : idx + 120] += 0.8 * np.sin(2.0 * np.pi * 110.0 * np.arange(120) / sr)
    for t_s in np.arange(split_true, 90.0, 60.0 / 218.0):
        idx = int(round(t_s * sr))
        if idx + 120 < n_tot:
            wav[idx : idx + 120] += 0.8 * np.sin(2.0 * np.pi * 110.0 * np.arange(120) / sr)
    rms_90 = np.full(900, -10.0, dtype=np.float32)
    rms_90[370:390] = -40.0  # misleading RMS trough at 38s
    ref = refine_segments_by_tempo_and_phase(
        [(0, 0.0, 90.0)],
        wav,
        rms_90,
        timing_engine=ArrowVortexTimingEngine(),
        sample_rate=sr,
        structure_boundaries_sec=[20.0, split_true, 75.0],
    )
    assert len(ref) == 2
    assert ref[0][2] == pytest.approx(split_true, abs=1e-6)
    assert ref[1][1] == pytest.approx(split_true, abs=1e-6)

    # 4. generate_long_mix accepts structure_boundaries_sec and records metadata cleanly
    wav_p = _write_click_wav(tmp_path / "sf_100s.wav", duration_sec=100.0, bpm=180.0)

    def _stub_chart(req, _):
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        arr = np.arange(1000.0, max(1500.0, dur_ms - 500.0), 250.0, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=np.array([i % 4 for i in range(arr.size)], dtype=np.uint8),
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    summary = generate_long_mix(
        audio_path=wav_p,
        out_dir=tmp_path / "sf_out",
        work_dir=tmp_path / "sf_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(target_seg_sec=50.0, trough_search_half_sec=15.0, min_tail_sec=20.0, pad_sec=2.0, max_rerolls=0),
        model=_StubV4Model(demucs_variant="D0", chart_fn=_stub_chart),
        structure_boundaries_sec=[47.5],
        device="cpu",
        verbose=False,
    )
    assert summary["conditioning"]["structure_boundaries_used"] == 1
    assert len(summary["chunks"]) == 2
    assert summary["chunks"][0]["end_s"] == pytest.approx(47.5, abs=0.1)


def test_phase8_studio_heals_leading_gaps_rerolls_weak_chart_and_warns_boundary_hole(tmp_path: Path) -> None:
    """TDD regression for Fastest Crash: Studio heals leading/interior gaps, rerolls weak SR, and warns on boundary holes."""
    import zipfile
    import numpy as np

    from liquid_mania.v4.dataset.osu_lossless import parse_osu_lossless
    from liquid_mania.v4.eval.schema import LAYER_A_QUANTILE_KEYS, CalibrationConfig
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput, EvalSummary
    from liquid_mania.v4.inference.service import _compute_eval_badges
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    # 1. _compute_eval_badges MUST warn on huge boundary_uncovered_beats even if interior gap is tiny (1.49 beats)
    cal = CalibrationConfig(
        calibration_split="train",
        active_hole_p99_beats=12.0,
        boundary_uncovered_p99_beats=24.0,
        mechanical_loop_p99_bars=4,
        dan_median_sunny_sr={"gamma": 7.0},
        layer_a_quantiles={k: {"p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99} for k in LAYER_A_QUANTILE_KEYS},
    )
    es = EvalSummary(
        prec_no_air=0.5,
        recall_skeleton=0.15,
        max_active_gap_beats=1.49,
        accent_corr=0.55,
        layer_consistency=0.14,
        section_consistency=0.72,
        pr_corr=0.0,
        mechanical_loop_bars=1,
    )
    badges = _compute_eval_badges(es, cal, boundary_uncovered_beats=250.0)
    assert badges is not None
    assert badges["max_active_gap_beats"] == "warn"

    # 2. Studio single-song engine heals a 35s leading <SKIP_BREAK> hole (0s..35s empty, 35s..48s mapped)
    wav_p = _write_click_wav(tmp_path / "fastest_50s.wav", duration_sec=50.0, bpm=210.0)
    call_counter = {"n": 0}

    def _leading_hole_then_heal(req, _):
        call_counter["n"] += 1
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        if call_counter["n"] == 1:
            # First pass skips 0..35s completely (exact Fastest Crash bug!)
            arr = np.arange(35000.0, dur_ms - 1000.0, 140.0, dtype=np.float64)
        else:
            # Sub-window healing pass fills the uncovered region cleanly
            arr = np.arange(500.0, max(1000.0, dur_ms - 500.0), 140.0, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=np.array([i % 4 for i in range(arr.size)], dtype=np.uint8),
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_heal",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", chart_fn=_leading_hole_then_heal),
        max_rerolls=0,
    )
    try:
        timing = eng.analyze_timing(wav_p, "fastest_50s.wav")
        _, job = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "gamma"},
                rc_ln_mode="pure_rice",
                seed=2026,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng, job.job_id)
        assert done.status == "COMPLETED"
        assert call_counter["n"] >= 2, "Studio must invoke leading-gap healing pass!"
        osz_lease = eng.acquire_osz_lease(job.job_id)
        try:
            with zipfile.ZipFile(osz_lease.path, "r") as zf:
                osu_name = [n for n in zf.namelist() if n.endswith(".osu")][0]
                parsed = parse_osu_lossless(zf.read(osu_name))
            ts = np.array([n.start_time_ms for n in parsed.notes])
            assert float(ts.min()) < 4000.0, f"Leading 35s hole was not healed! first_ms={ts.min()}"
            assert float(ts.max()) > 45000.0
        finally:
            osz_lease.release()
    finally:
        eng.shutdown()

    # 3. Studio single-song quality-gate reroll upgrades a severely under-target chart (e.g. 2.5* vs dan:gamma)
    reroll_calls = {"n": 0}

    def _weak_then_strong(req, _):
        reroll_calls["n"] += 1
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        if reroll_calls["n"] == 1:
            # Very sparse ~2* chart
            arr = np.arange(1000.0, dur_ms - 1000.0, 500.0, dtype=np.float64)
            lanes = np.array([i % 4 for i in range(arr.size)], dtype=np.uint8)
        else:
            # Dense ~6-7* 2K chord stream matching dan:gamma much better
            base = np.arange(1000.0, dur_ms - 1000.0, 95.0, dtype=np.float64)
            arr = np.repeat(base, 2)
            lanes = np.tile(np.array([0, 2, 1, 3], dtype=np.uint8), (base.size + 1) // 2)[: arr.size]
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=lanes,
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    eng_rr = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_rr",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", chart_fn=_weak_then_strong),
        max_rerolls=2,
    )
    try:
        timing = eng_rr.analyze_timing(wav_p, "fastest_50s_rr.wav")
        _, job = eng_rr.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "gamma"},
                rc_ln_mode="pure_rice",
                seed=None,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng_rr, job.job_id)
        assert done.status == "COMPLETED"
        assert reroll_calls["n"] >= 2
        assert done.measured_metrics is not None
        assert done.measured_metrics.measured_sunny_sr >= 5.0
    finally:
        eng_rr.shutdown()


def test_phase9_v43_hierarchical_ui_and_minijack_reroll(tmp_path: Path) -> None:
    """v4.3 Studio UI has clean hierarchical Major->Subtype+Tech + Section Director (zero neg-tag clutter) and quality-gate reroll."""
    import numpy as np
    from fastapi.testclient import TestClient

    from liquid_mania.v4.inference import V4InferenceEngine, create_app
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    static_dir = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "liquid_mania"
        / "v4"
        / "inference"
        / "static"
    )
    index_html = (static_dir / "index_v4.html").read_text(encoding="utf-8")
    studio_js = (static_dir / "studio.js").read_text(encoding="utf-8")

    # 1. Clean v4.3 hierarchical UI + Section Director + single unified difficulty slider (zero dual-mode / neg-tag clutter!)
    assert 'id="sunny-sr-slider"' in index_html
    assert 'id="sunny-sr-output"' in index_html
    assert 'id="sunny-sr-stars"' in index_html
    assert 'id="sunny-sr-dan"' in index_html
    assert 'id="diff-mode-dan"' not in index_html
    assert 'id="diff-mode-sunny"' not in index_html
    assert 'id="dan-tier-select"' not in index_html
    assert "resolveDifficultyReadout" in studio_js
    assert "syncDifficultyMode" not in studio_js
    assert "populateDanTiers" not in studio_js
    assert 'id="style-major-group"' in index_html
    assert 'id="style-subtype-chips"' in index_html
    assert 'id="style-tech-toggle"' in index_html
    assert 'id="director-section-ribbon"' in index_html
    assert 'id="stage-section-ribbon"' in index_html
    assert 'id="section-director-popover"' in index_html
    assert 'id="negative-style-chips"' not in index_html
    assert "STYLE_PRESETS" not in studio_js
    assert "section_overrides:" in studio_js or "section_overrides," in studio_js

    # 2. Verify /static/studio.js sends Cache-Control: no-cache
    eng_web = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_web",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3"),
    )
    try:
        client = TestClient(create_app(eng_web))
        resp = client.get("/static/studio.js", headers={"Host": "127.0.0.1:7860"})
        assert resp.status_code == 200
        assert "no-cache" in resp.headers.get("cache-control", "").lower()
        info = client.get("/api/v4/info", headers={"Host": "127.0.0.1:7860"}).json()
        assert info["supports_v43"] is True
        assert info["model_variant"] == "v4.3-RC"
    finally:
        eng_web.shutdown()

    # 3. Quality-gate reroll rejects pure-stream collapse on v4.3 jacks+minijacks+tech with ZERO negative tags!
    wav_p = _write_click_wav(tmp_path / "fastest_mj_40s.wav", duration_sec=40.0, bpm=210.0)
    seen_reqs: list[tuple[tuple[str, ...], float, str | None, str | None, bool]] = []

    def _stream_collapse_then_minijack_tech(req, _):
        seen_reqs.append(
            (
                tuple(req.negative_style_tags),
                float(req.cfg_scale),
                req.style_major,
                req.style_subtype,
                bool(req.style_tech),
            )
        )
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        if len(seen_reqs) == 1:
            arr = np.arange(500.0, dur_ms - 500.0, 71.4, dtype=np.float64)
            lanes = np.array([i % 4 for i in range(arr.size)], dtype=np.uint8)
        elif len(seen_reqs) == 2:
            rows_t = np.arange(500.0, dur_ms - 500.0, 142.8, dtype=np.float64)
            masks_8th = [0b0111, 0b1101, 0b1011, 0b1110]
            s_list, l_list = [], []
            for idx, t in enumerate(rows_t):
                m = masks_8th[idx % len(masks_8th)]
                for ln in range(4):
                    if m & (1 << ln):
                        s_list.append(float(t))
                        l_list.append(ln)
            arr = np.asarray(s_list, dtype=np.float64)
            lanes = np.asarray(l_list, dtype=np.uint8)
        else:
            rows_t = np.arange(500.0, dur_ms - 500.0, 71.4, dtype=np.float64)
            masks = [0b0111, 0b0011, 0b1110, 0b1100, 0b1011, 0b0010, 0b1101, 0b0100]
            s_list, l_list = [], []
            for idx, t in enumerate(rows_t):
                m = masks[idx % len(masks)]
                for ln in range(4):
                    if m & (1 << ln):
                        s_list.append(float(t))
                        l_list.append(ln)
            arr = np.asarray(s_list, dtype=np.float64)
            lanes = np.asarray(l_list, dtype=np.uint8)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=lanes,
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    eng_mj = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_mj",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(
            demucs_variant="D0",
            frontend_version="v4.3",
            chart_fn=_stream_collapse_then_minijack_tech,
        ),
        max_rerolls=2,
    )
    try:
        timing = eng_mj.analyze_timing(wav_p, "fastest_mj_40s.wav")
        _, job = eng_mj.submit_job(
            CreateGenerationJobInput(
                audio_token=timing.audio_token,
                difficulty={"type": "dan", "tier": "gamma"},
                rc_ln_mode="pure_rice",
                style_major="jacks",
                style_subtype="minijacks",
                style_tech=True,
                cfg_scale=1.2,
                seed=None,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng_mj, job.job_id)
        assert done.status == "COMPLETED"
        assert len(seen_reqs) == 3
        # v4.3 reroll keeps zero negative tags while escalating native CFG cleanly
        assert all(r[0] == () for r in seen_reqs)
        assert seen_reqs[2][1] > seen_reqs[1][1] >= 1.35
        assert seen_reqs[0][2:] == ("jacks", "minijacks", True)
        assert done.measured_metrics is not None
        assert done.measured_metrics.measured_sunny_sr >= 6.8
    finally:
        eng_mj.shutdown()


def test_pillar_e_songformer_offload_fallback_rest_protection_and_label_aware_long_mix(tmp_path: Path) -> None:
    """Pillar E (SPEC-v4_3 §2.5): SongFormer 1x offload, graceful fallback, REST gap protection & label-aware Long-Mix."""
    import json
    import numpy as np

    from liquid_mania.v4.dataset.osu_lossless import LosslessNote
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.long_mix import (
        LongMixConfig,
        evaluate_segment_quality,
        generate_long_mix,
        plan_label_aware_segments,
    )
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart
    from liquid_mania.v4.structure import StructureFeatures, StructureSegment

    wav_30s = _write_click_wav(tmp_path / "song_30s.wav", duration_sec=30.0, bpm=150.0)

    def _make_sf(dur_s: float) -> StructureFeatures:
        n_f = max(4, int(round(dur_s * 8.333)))
        probs = np.zeros((n_f, 8), dtype=np.float32)
        probs[: n_f // 3, 0] = 1.0
        probs[n_f // 3 : (2 * n_f) // 3, 3] = 1.0
        probs[(2 * n_f) // 3 :, 6] = 1.0
        bprob = np.zeros((n_f,), dtype=np.float32)
        bprob[n_f // 3] = 0.9
        bprob[(2 * n_f) // 3] = 0.9
        return StructureFeatures(
            duration_sec=dur_s,
            frame_rate_hz=8.333,
            section_probs=probs,
            boundary_prob=bprob,
            segments=(
                StructureSegment(0.0, 10.0, "intro"),
                StructureSegment(10.0, 20.0, "chorus"),
                StructureSegment(20.0, dur_s, "outro"),
            ),
        )

    class _SpySongFormer:
        def __init__(self) -> None:
            self.extract_calls = 0
            self.offload_calls = 0

        def extract_from_waveform_48k(self, wav_48k: np.ndarray) -> StructureFeatures:
            self.extract_calls += 1
            return _make_sf(float(wav_48k.shape[0]) / 48000.0)

        def offload_to_cpu(self) -> None:
            self.offload_calls += 1

    # 1) SongFormer runs 1x per upload, offloads to CPU, exposes sections on TimingResponse & PreviewDataResponse,
    #    AND explicit <SEC_REST> on [10..20s] prevents gap-healer from filling that rest span!
    spy_sf = _SpySongFormer()
    gen_calls: list[dict] = []

    def _chart_with_rest_gap(req, _):
        gen_calls.append({"dur_s": float(req.waveform.shape[-1]) / 48000.0, "has_sf": req.structure is not None})
        # Map 0..10s and 20..29.5s, intentionally leaving 10..20s empty (obeying REST!)
        s1 = np.arange(400.0, 9600.0, 200.0, dtype=np.float64)
        s2 = np.arange(20400.0, 29400.0, 200.0, dtype=np.float64)
        arr = np.concatenate([s1, s2])
        lanes = np.array([i % 4 for i in range(arr.size)], dtype=np.uint8)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=lanes,
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    eng = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_sf",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3", chart_fn=_chart_with_rest_gap),
        structure_extractor=spy_sf,
        max_rerolls=0,
    )
    try:
        t_res = eng.analyze_timing(wav_30s, "song_30s.wav")
        assert spy_sf.extract_calls == 1 and spy_sf.offload_calls == 1
        assert len(t_res.sections) == 3 and [s.label for s in t_res.sections] == ["intro", "chorus", "outro"]
        assert len(t_res.waveform_peaks) == 320

        _, job = eng.submit_job(
            CreateGenerationJobInput(
                audio_token=t_res.audio_token,
                difficulty={"type": "dan", "tier": "8th"},
                rc_ln_mode="pure_rice",
                style_major="stream",
                section_overrides=[
                    {"section_index": 1, "start_sec": 10.0, "end_sec": 20.0, "mode": "rest"}
                ],
                seed=7,
            ),
            idempotency_key=None,
        )
        done = _wait_for_job(eng, job.job_id)
        assert done.status == "COMPLETED"
        # SongFormer NOT re-run during generation; gap healer did NOT run continuation hop over protected REST!
        assert spy_sf.extract_calls == 1
        assert len(gen_calls) == 1 and gen_calls[0]["has_sf"] is True

        lease = eng.acquire_preview_data_lease(job.job_id)
        try:
            prev = json.loads(lease.path.read_text(encoding="utf-8"))
        finally:
            lease.release()
        assert len(prev["sections"]) == 3
        assert prev["sections"][1]["override_mode"] == "rest"
        # Verify zero notes were force-healed inside the protected 10..20s REST span
        notes_in_rest = [n for n in prev["notes"] if 10200 <= n[0] <= 19800]
        assert len(notes_in_rest) == 0
    finally:
        eng.shutdown()

    # 2) Graceful fallback to structure=None when SongFormer weights dir is absent
    eng_fb = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_fb",
        torch_home=tmp_path / "th",
        songformer_dir=tmp_path / "missing_songformer_dir",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3"),
    )
    try:
        assert eng_fb.get_info().songformer_available is False
        t_fb = eng_fb.analyze_timing(wav_30s, "song_30s.wav")
        assert t_fb.sections == []
    finally:
        eng_fb.shutdown()

    # 3) Label-aware Long-Mix prefers outro->intro over pre-chorus->chorus, slices StructureFeatures, and respects silence
    dur_long = 200.0
    n_fl = int(round(dur_long * 8.333))
    sf_long = StructureFeatures(
        duration_sec=dur_long,
        frame_rate_hz=8.333,
        section_probs=np.full((n_fl, 8), 0.125, dtype=np.float32),
        boundary_prob=np.zeros((n_fl,), dtype=np.float32),
        segments=(
            StructureSegment(0.0, 75.0, "verse"),
            StructureSegment(75.0, 90.0, "pre-chorus"),
            StructureSegment(90.0, 98.0, "chorus"),
            StructureSegment(98.0, 102.0, "outro"),
            StructureSegment(102.0, 160.0, "intro"),
            StructureSegment(160.0, dur_long, "outro"),
        ),
    )
    rms_flat = np.full(int(dur_long * 10), -8.0, dtype=np.float32)
    segs = plan_label_aware_segments(sf_long, rms_flat, dur_long, target_seg_sec=90.0, search_half_sec=20.0)
    # Must choose outro->intro at 102.0s instead of pre-chorus->chorus at 90.0s!
    assert len(segs) >= 2 and abs(segs[0][2] - 102.0) < 0.5, f"Expected cut near 102s outro->intro, got {segs}"

    # Silence/intro break respected in evaluate_segment_quality (zero false loud_window_nps_collapse on silence!)
    sf_sil = StructureFeatures(
        duration_sec=30.0,
        frame_rate_hz=8.333,
        section_probs=np.full((250, 8), 0.125, dtype=np.float32),
        boundary_prob=np.zeros((250,), dtype=np.float32),
        segments=(
            StructureSegment(0.0, 15.0, "silence"),
            StructureSegment(15.0, 30.0, "chorus"),
        ),
    )
    notes_after_sil = [
        LosslessNote(15000.0 + 70.0 * k, 15000.0 + 70.0 * k, k % 4, False, 0, 1, 1, 0, 80, None)
        for k in range(200)
    ]
    q_res = evaluate_segment_quality(
        notes_after_sil,
        rms_db_10hz=np.full(300, -6.0, dtype=np.float32),
        core_start_ms=0.0,
        core_end_ms=30000.0,
        diff_token="dan:8th",
        style_major="stream",
        structure=sf_sil,
    )
    assert "loud_window_nps_collapse" not in q_res.reasons

    # generate_long_mix passes sliced StructureFeatures into v4.3 model
    seen_chunk_sf: list[StructureFeatures | None] = []

    def _lm_chart_fn(req, _):
        seen_chunk_sf.append(req.structure)
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        arr = np.arange(300.0, dur_ms - 300.0, 200.0, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=np.array([i % 4 for i in range(arr.size)], dtype=np.uint8),
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    lm_res = generate_long_mix(
        audio_path=wav_30s,
        out_dir=tmp_path / "lm_out",
        work_dir=tmp_path / "lm_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(
            target_seg_sec=25.0,
            min_tail_sec=10.0,
            pad_sec=2.0,
            diff_token="dan:8th",
            style_major="stream",
            style_tech=True,
            max_rerolls=0,
            enable_tempo_phase_split=False,
        ),
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3", chart_fn=_lm_chart_fn),
        structure=_make_sf(30.0),
        device="cpu",
        verbose=False,
    )
    assert lm_res["global_chart_metrics"]["total_notes"] > 0
    assert seen_chunk_sf and all(sf is not None for sf in seen_chunk_sf)


def test_pillar_e_review_regressions_straddling_rest_v43_heal_and_auto_long_mix(tmp_path: Path) -> None:
    """Regression tests for Pillar E code-review blockers B1, B2, B3, W3."""
    import json
    import numpy as np

    from liquid_mania.v4.dataset.osu_lossless import (
        LosslessNote,
        LosslessOsuChart,
        LosslessTimingPoint,
        serialize_osu_lossless,
    )
    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.long_mix import (
        LongMixConfig,
        generate_long_mix,
        heal_active_gaps_in_osu,
    )
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import LiquidManiaV4Net, V4GeneratedChart, V4ModelConfig
    from liquid_mania.v4.structure import StructureFeatures, StructureSegment

    # B1: Premature EOS at 10s straddling [10..18s] active, [18..28s] explicit REST, [28..45s] active
    #     -> gap healer MUST heal BOTH [10..18s] and [28..45s] while placing ZERO notes inside [18..28s]!
    wav_45s = _write_click_wav(tmp_path / "straddle_45s.wav", duration_sec=45.0, bpm=150.0)

    def _eos_then_full_fill(req, _):
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        if dur_ms > 40000.0:
            # Initial pass stops early at 10s (leaving active audio straddling REST [18..28s]!)
            arr = np.arange(400.0, 9600.0, 200.0, dtype=np.float64)
        else:
            # Continuation model fills its entire sub-window (even overlapping into REST edges)
            arr = np.arange(200.0, dur_ms - 200.0, 200.0, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=np.array([i % 4 for i in range(arr.size)], dtype=np.uint8),
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    eng_b1 = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_b1",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3", chart_fn=_eos_then_full_fill),
        max_rerolls=0,
    )
    try:
        t_b1 = eng_b1.analyze_timing(wav_45s, "straddle_45s.wav")
        _, job_b1 = eng_b1.submit_job(
            CreateGenerationJobInput(
                audio_token=t_b1.audio_token,
                difficulty={"type": "dan", "tier": "8th"},
                rc_ln_mode="pure_rice",
                section_overrides=[
                    {"section_index": 1, "start_sec": 18.0, "end_sec": 28.0, "mode": "rest"}
                ],
                seed=9,
            ),
            idempotency_key=None,
        )
        done_b1 = _wait_for_job(eng_b1, job_b1.job_id)
        assert done_b1.status == "COMPLETED"
        lease = eng_b1.acquire_preview_data_lease(job_b1.job_id)
        try:
            prev_b1 = json.loads(lease.path.read_text(encoding="utf-8"))
        finally:
            lease.release()
        ts_b1 = [n[0] for n in prev_b1["notes"]]
        assert any(11000 <= t <= 17000 for t in ts_b1), "Left active span [10..18s] must be healed"
        assert any(30000 <= t <= 43000 for t in ts_b1), "Right active span [28..45s] must be healed"
        assert not any(18000 <= t < 28000 for t in ts_b1), "Protected REST [18..28s] MUST stay untouched!"
    finally:
        eng_b1.shutdown()

    # B2: heal_active_gaps_in_osu() on a REAL tiny v4.3 LiquidManiaV4Net (no KeyError on legacy style:chordjack!)
    wav_20s = _write_click_wav(tmp_path / "heal_v43_20s.wav", duration_sec=20.0, bpm=150.0)
    holed_notes = tuple(
        LosslessNote(400.0 + 200.0 * k, 400.0 + 200.0 * k, k % 4, False, 0, 1, 1, 0, 80, None)
        for k in range(15)
    ) + tuple(
        LosslessNote(16000.0 + 200.0 * k, 16000.0 + 200.0 * k, k % 4, False, 0, 1, 1, 0, 80, None)
        for k in range(15)
    )
    holed_osu = LosslessOsuChart(
        title="HoledV43",
        title_unicode="HoledV43",
        artist="Test",
        artist_unicode="Test",
        creator="v4.3",
        version="Holed",
        tags="v4.3",
        beatmap_id=None,
        beatmapset_id=None,
        audio_filename=wav_20s.name,
        preview_time_ms=0,
        general_sample_set="Normal",
        overall_difficulty=8.0,
        hp_drain_rate=8.0,
        keycount=4,
        timing_points=(LosslessTimingPoint(0, 0.0, 400.0, 4, 1, 0, 100, True, 0),),
        notes=holed_notes,
    )
    osu_in = tmp_path / "holed_v43.osu"
    osu_in.write_text(serialize_osu_lossless(holed_osu, include_green_sv=False), encoding="utf-8")
    tiny_v43 = LiquidManiaV4Net(
        V4ModelConfig(
            frontend_version="v4.3",
            demucs_variant="D0",
            d_model=32,
            enc_layers=1,
            dec_layers=1,
            n_heads=2,
            d_ff=64,
            d_ptr=32,
            d_z=16,
        )
    ).eval()
    sf_20s = StructureFeatures(
        duration_sec=20.0,
        frame_rate_hz=8.333,
        section_probs=np.full((167, 8), 0.125, dtype=np.float32),
        boundary_prob=np.zeros((167,), dtype=np.float32),
        segments=(StructureSegment(0.0, 20.0, "chorus"),),
    )
    heal_res = heal_active_gaps_in_osu(
        osu_path=osu_in,
        audio_path=wav_20s,
        out_dir=tmp_path / "heal_out",
        work_dir=tmp_path / "heal_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(
            diff_token="dan:8th",
            style_major="stream",
            style_tech=True,
            max_steps_per_seg=40,
            min_heal_gap_ms=5000.0,
        ),
        model=tiny_v43,
        structure=sf_20s,
        device="cpu",
        min_gap_ms=5000.0,
    )
    assert heal_res["same_lane_overlaps"] == 0

    # B3 & W3: v4.3 Auto/Tech-only generate_long_mix with max_rerolls=1 must NOT falsely apply legacy chordjack penalty!
    rr_count = {"n": 0}

    def _clean_stream_chart(req, _):
        rr_count["n"] += 1
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        arr = np.arange(200.0, dur_ms - 200.0, 62.5, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=np.array([i % 4 for i in range(arr.size)], dtype=np.uint8),
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    lm_auto = generate_long_mix(
        audio_path=wav_20s,
        out_dir=tmp_path / "lm_auto_out",
        work_dir=tmp_path / "lm_auto_work",
        torch_home=tmp_path / "th",
        config=LongMixConfig(
            target_seg_sec=25.0,
            min_tail_sec=10.0,
            pad_sec=1.0,
            diff_token="dan:7th",
            style_major=None,
            style_tech=True,
            max_rerolls=1,
            enable_tempo_phase_split=False,
        ),
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3", chart_fn=_clean_stream_chart),
        structure=sf_20s,
        device="cpu",
        verbose=False,
    )
    assert lm_auto["conditioning"]["total_rerolls"] == 0
    assert lm_auto["conditioning"]["style_tech"] is True
    assert lm_auto["conditioning"]["style_tags"] == []
    assert "v4.3" in Path(lm_auto["outputs"]["osu_path"]).name


def test_v431_studio_no_legacy_jack_cap_and_closed_loop_sr_reroll(tmp_path: Path) -> None:
    """TDD: v4.3 Studio drops legacy max_fast_jack_streak=3 cap and applies closed-loop diff_token compensation on SR miss."""
    import numpy as np

    from liquid_mania.v4.inference import V4InferenceEngine
    from liquid_mania.v4.inference.schemas import CreateGenerationJobInput
    from liquid_mania.v4.model.liquid_v4_net import V4GeneratedChart

    wav_p = _write_click_wav(tmp_path / "fast_210_40s.wav", duration_sec=40.0, bpm=210.0)

    def _make_chart(dur_ms: float, dt_ms: float, chord_k: int) -> V4GeneratedChart:
        rows_t = np.arange(400.0, dur_ms - 400.0, dt_ms, dtype=np.float64)
        s_list: list[float] = []
        l_list: list[int] = []
        for idx, t in enumerate(rows_t):
            for j in range(chord_k):
                s_list.append(float(t))
                l_list.append((idx + j) % 4)
        arr = np.asarray(s_list, dtype=np.float64)
        return V4GeneratedChart(
            note_start_ms=arr,
            note_end_ms=arr.copy(),
            lanes=np.asarray(l_list, dtype=np.uint8),
            hitsound=np.zeros(arr.size, dtype=np.uint8),
            volume=np.full(arr.size, 80, dtype=np.uint8),
            metadata={},
        )

    # Case 1: Under-shoot on sunny:9.4 (205/210 BPM) -> max_fast_jack_streak is None AND reroll nudges diff_token UP (> sunny:9.50)
    seen_under: list[tuple[str, int | None]] = []

    def _undershoot_then_hit(req, _):
        seen_under.append((req.diff_token, req.max_fast_jack_streak))
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        tok_sr = float(req.diff_token.split(":", 1)[1])
        if tok_sr <= 9.50:
            # Simulates ~4-5* under-shoot on pass 0
            return _make_chart(dur_ms, dt_ms=160.0, chord_k=1)
        # Compensated higher sunny bin hits much higher density
        return _make_chart(dur_ms, dt_ms=72.0, chord_k=3)

    eng_u = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_under",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3", chart_fn=_undershoot_then_hit),
        max_rerolls=2,
    )
    try:
        t_u = eng_u.analyze_timing(wav_p, "fast_210_40s.wav")
        _, job_u = eng_u.submit_job(
            CreateGenerationJobInput(
                audio_token=t_u.audio_token,
                difficulty={"type": "sunny", "value": 9.4},
                rc_ln_mode="pure_rice",
                seed=None,
            ),
            idempotency_key=None,
        )
        done_u = _wait_for_job(eng_u, job_u.job_id)
        assert done_u.status == "COMPLETED"
        assert len(seen_under) >= 2
        assert all(mjs is None for _, mjs in seen_under), f"v4.3 Studio must pass max_fast_jack_streak=None, got {seen_under}"
        assert seen_under[0][0] == "sunny:9.50"
        assert seen_under[1][0].startswith("sunny:")
        assert float(seen_under[1][0].split(":", 1)[1]) > 9.50, f"Expected upward SR compensation, got {seen_under}"
    finally:
        eng_u.shutdown()

    # Case 2: Over-shoot on sunny:4.0 -> reroll nudges diff_token DOWN (< sunny:4.00)
    seen_over: list[str] = []

    def _overshoot_then_hit(req, _):
        seen_over.append(req.diff_token)
        dur_ms = (float(req.waveform.shape[-1]) / 48000.0) * 1000.0
        tok_sr = float(req.diff_token.split(":", 1)[1])
        if tok_sr >= 4.00:
            # Simulates dense ~7* over-shoot
            return _make_chart(dur_ms, dt_ms=85.0, chord_k=2)
        # Compensated lower sunny bin lands near ~3.5-4.5*
        return _make_chart(dur_ms, dt_ms=220.0, chord_k=1)

    eng_o = V4InferenceEngine(
        checkpoint_path=None,
        work_dir=tmp_path / "w_over",
        torch_home=tmp_path / "th",
        device="cpu",
        model=_StubV4Model(demucs_variant="D0", frontend_version="v4.3", chart_fn=_overshoot_then_hit),
        max_rerolls=2,
    )
    try:
        t_o = eng_o.analyze_timing(wav_p, "fast_210_40s.wav")
        _, job_o = eng_o.submit_job(
            CreateGenerationJobInput(
                audio_token=t_o.audio_token,
                difficulty={"type": "sunny", "value": 4.0},
                rc_ln_mode="pure_rice",
                seed=None,
            ),
            idempotency_key=None,
        )
        done_o = _wait_for_job(eng_o, job_o.job_id)
        assert done_o.status == "COMPLETED"
        assert len(seen_over) >= 2
        assert seen_over[0] == "sunny:4.00"
        assert seen_over[1].startswith("sunny:")
        assert float(seen_over[1].split(":", 1)[1]) < 4.00, f"Expected downward SR compensation, got {seen_over}"
    finally:
        eng_o.shutdown()











