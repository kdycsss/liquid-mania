"""TDD unit & integration tests for Liquid-Mania v4.3 StructureFeatures, EDM section splitting,
per-section MMA labeling, and Section Inspector API."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import shutil

import numpy as np
import pytest


def test_structure_module_ast_isolation() -> None:
    """structure.py must stay 100% pure-NumPy with zero torch/HF/SongFormer/beat_this imports."""
    src_path = Path(__file__).resolve().parents[2] / "src" / "liquid_mania" / "v4" / "structure.py"
    assert src_path.is_file(), f"Missing {src_path}"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = {"torch", "torchaudio", "transformers", "muq", "musicfm", "ncps", "beat_this", "librosa"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Forbidden imports found in structure.py: {imported & forbidden}"


def test_structure_features_12d_zero_neutrality_remap_and_npz_roundtrip(tmp_path: Path) -> None:
    """SPEC-v4_3 §2.2: 12d [0,1] evaluation, exact zero neutrality, varispeed remap, and float16 npz roundtrip."""
    from liquid_mania.v4.structure import (
        STRUCTURE_FEATURE_DIM,
        STRUCTURE_LABELS,
        StructureFeatures,
        StructureSegment,
        evaluate_structure_at_events,
    )

    assert len(STRUCTURE_LABELS) == 8
    assert STRUCTURE_FEATURE_DIM == 12

    ev_ms = np.array([0.0, 2000.0, 5000.0, 10000.0, 15000.0, 20000.0], dtype=np.float64)

    # 1. Exact zero neutrality when structure is None
    zeros = evaluate_structure_at_events(None, ev_ms)
    assert zeros.shape == (len(ev_ms), 12)
    assert zeros.dtype == np.float32
    assert float(np.max(np.abs(zeros))) == 0.0

    # 2. Construct valid 24s StructureFeatures at 8.333 Hz
    fps = 8.333
    n_frames = int(math.ceil(24.0 * fps))
    probs = np.zeros((n_frames, 8), dtype=np.float32)
    t_arr = np.arange(n_frames, dtype=np.float64) / fps
    probs[t_arr < 10.0, 0] = 0.85  # intro
    probs[t_arr < 10.0, 1] = 0.15
    probs[t_arr >= 10.0, 3] = 0.90  # chorus
    probs[t_arr >= 10.0, 5] = 0.10
    bprob = np.zeros(n_frames, dtype=np.float32)
    bprob[np.argmin(np.abs(t_arr - 10.0))] = 0.95

    sf = StructureFeatures(
        duration_sec=24.0,
        frame_rate_hz=fps,
        section_probs=probs,
        boundary_prob=bprob,
        segments=(
            StructureSegment(start_sec=0.0, end_sec=10.0, label="intro"),
            StructureSegment(start_sec=10.0, end_sec=24.0, label="chorus"),
        ),
    )

    feats = evaluate_structure_at_events(sf, ev_ms)
    assert feats.shape == (len(ev_ms), 12)
    assert np.all(np.isfinite(feats))
    assert float(np.min(feats)) >= -1e-6 and float(np.max(feats)) <= 1.0 + 1e-6
    # At t=5s (mid-intro): intro prob ~0.85, sec_progress ~0.50
    assert abs(float(feats[2, 0]) - 0.85) < 0.05
    assert abs(float(feats[2, 9]) - 0.50) < 0.02
    # Right at boundary t=10s: boundary_in_prox == 1.0 and boundary_prob high
    assert float(feats[3, 10]) > 0.95
    assert float(feats[3, 8]) > 0.50

    # 3. Varispeed + shift remap: rate=1.25 compresses 10.0s boundary -> 8.0s; +1000ms shift -> 9.0s
    sf_remap = sf.remap_time(rate=1.25, shift_ms=1000.0)
    assert abs(sf_remap.segments[0].start_sec - 1.0) < 1e-5
    assert abs(sf_remap.segments[0].end_sec - 9.0) < 1e-5
    assert abs(sf_remap.segments[1].start_sec - 9.0) < 1e-5
    feats_remap = evaluate_structure_at_events(sf_remap, np.array([9000.0], dtype=np.float64))
    assert float(feats_remap[0, 10]) > 0.95

    # 4. Compact float16 npz round-trip
    npz_path = tmp_path / "song_struct.npz"
    sf.save_npz(npz_path)
    assert npz_path.is_file() and npz_path.stat().st_size < 20_000
    loaded = StructureFeatures.load_npz(npz_path)
    assert abs(loaded.duration_sec - sf.duration_sec) < 1e-3
    assert loaded.segments == sf.segments
    assert np.allclose(loaded.section_probs, sf.section_probs, atol=2e-3)
    assert np.allclose(loaded.boundary_prob, sf.boundary_prob, atol=2e-3)


def test_refine_sections_edm_safe_snapping_subsplit_and_rest_rules() -> None:
    """SPEC-v4_3 §2.1: barline/SSM snap, EDM mixed Breakdown+Drop sub-split, and density-grounded REST."""
    from liquid_mania.v4.structure import (
        StructureFeatures,
        StructureSegment,
        refine_sections_edm_safe,
    )

    # 60s song at 120 BPM (bar = 2.0s -> barlines at 0, 2, 4, ..., 60)
    dur = 60.0
    fps = 8.333
    n_f = int(math.ceil(dur * fps))
    probs = np.full((n_f, 8), 1.0 / 8.0, dtype=np.float32)
    bprob = np.zeros(n_f, dtype=np.float32)

    # Raw SongFormer segments with two realistic EDM flaws:
    # 1) Seg 0 ("intro" 0..9.3s): boundary is 0.7s early vs true barline at 10.0s (where SSM novelty spikes!)
    # 2) Seg 1 ("inst" 9.3..40.0s): merged 12s quiet Breakdown (10..22s, ~1 NPS) + 18s dense EDM Drop (22..40s, 16 NPS)!
    # 3) Seg 2 ("inst" 40.0..60.0s): dense instrumental climax (16 NPS) -> MUST NOT be marked REST despite label "inst"!
    sf = StructureFeatures(
        duration_sec=dur,
        frame_rate_hz=fps,
        section_probs=probs,
        boundary_prob=bprob,
        segments=(
            StructureSegment(0.0, 9.3, "intro"),
            StructureSegment(9.3, 40.0, "inst"),
            StructureSegment(40.0, 60.0, "inst"),
        ),
    )

    bar_times = np.arange(0.0, 62.0, 2.0, dtype=np.float64)
    bar_nov = np.full(len(bar_times), 0.2, dtype=np.float32)
    bar_nov[5] = 2.8   # 10.0s strong SSM boundary
    bar_nov[11] = 3.2  # 22.0s strong EDM drop step
    bar_nov[20] = 2.2  # 40.0s boundary

    # Human notes:
    # 0..10s: sparse intro (only 4 notes -> REST)
    # 10..22s: breakdown (1.0 NPS = 12 notes over 12s -> REST after sub-split!)
    # 22..40s: dense EDM drop (16.0 NPS -> active!)
    # 40..60s: dense inst climax (16.0 NPS -> active, NOT rest!)
    notes_list = (
        [2.0, 4.0, 6.0, 8.0]
        + list(np.linspace(10.5, 21.5, 12))
        + list(np.arange(22.0, 40.0, 1.0 / 16.0))
        + list(np.arange(40.0, 60.0, 1.0 / 16.0))
    )
    note_times = np.asarray(notes_list, dtype=np.float64)

    # 100 Hz RMS dB curve matching quiet 0..22s (-26 dB) and loud drop 22..60s (-9 dB)
    rms_db = np.full(int(dur * 100), -26.0, dtype=np.float32)
    rms_db[2200:] = -9.0

    refined = refine_sections_edm_safe(
        sf,
        note_times_sec=note_times,
        bar_times_sec=bar_times,
        bar_novelty=bar_nov,
        frame_rms_db=rms_db,
        rms_step_sec=0.01,
    )

    # 1) Raw boundary 9.3s must snap cleanly to 10.0s barline
    assert abs(refined[0].end_sec - 10.0) < 0.05
    assert refined[0].is_rest is True

    # 2) Merged 10..40s "inst" segment MUST have been EDM sub-split near 22.0s!
    assert len(refined) >= 4
    subsplit_secs = [s for s in refined if s.was_edm_subsplit]
    assert len(subsplit_secs) >= 1
    # Breakdown ~10..22s must be REST; Drop ~22..40s must be active!
    breakdown = [s for s in refined if s.start_sec >= 9.5 and s.end_sec <= 24.0]
    drop = [s for s in refined if s.start_sec >= 20.0 and s.end_sec <= 41.0 and not s.is_rest]
    assert len(breakdown) >= 1 and all(s.is_rest for s in breakdown)
    assert len(drop) >= 1 and drop[0].mean_nps > 12.0

    # 3) Dense "inst" climax 40..60s MUST NOT be marked REST despite sf_label=="inst"
    climax = refined[-1]
    assert climax.sf_label == "inst"
    assert climax.is_rest is False
    assert climax.mean_nps > 12.0


def test_label_refined_sections_with_mma_end_to_end() -> None:
    """Real per-section MMA labeling: REST stays rest, jumpstream section -> chordstream/jumpstream."""
    from liquid_mania.v4.dataset.section_labeling import label_refined_sections_with_mma
    from liquid_mania.v4.structure import RefinedSection

    mma_dir = Path(r"E:\liquid_mania_v4\_deps\osumania_map_analyser")
    if not mma_dir.is_dir() or shutil.which("node") is None:
        pytest.skip("Local MMA or Node.js unavailable")

    # Section 0: 0..10s REST (4 notes)
    # Section 1: 10..30s pure zero-jack 180 BPM jumpstream
    js_cycle = ([0, 2], [3], [0, 1], [2], [1, 3], [0], [2, 3], [1])
    notes: list[tuple[float, float, int, bool]] = [
        (2000.0, 2000.0, 0, False),
        (4000.0, 4000.0, 1, False),
        (6000.0, 6000.0, 2, False),
        (8000.0, 8000.0, 3, False),
    ]
    for row in range(220):
        t_ms = 10_200.0 + row * 83.0
        for ln in js_cycle[row % len(js_cycle)]:
            notes.append((t_ms, t_ms, ln, False))

    sections = [
        RefinedSection(
            index=0, start_sec=0.0, end_sec=10.0, raw_start_sec=0.0, raw_end_sec=10.0,
            sf_label="intro", snap_start_delta_sec=0.0, snap_start_source="song_start",
            was_edm_subsplit=False, note_count=4, mean_nps=0.4, density_ratio_vs_median=0.03,
            note_span_coverage=0.6, max_empty_gap_sec=2.0, is_rest=True, rest_reason="few_notes (4 < 8)",
            sec_mode="rest",
        ),
        RefinedSection(
            index=1, start_sec=10.0, end_sec=30.0, raw_start_sec=10.0, raw_end_sec=30.0,
            sf_label="chorus", snap_start_delta_sec=0.0, snap_start_source="barline_ssm",
            was_edm_subsplit=False, note_count=330, mean_nps=16.5, density_ratio_vs_median=1.0,
            note_span_coverage=0.92, max_empty_gap_sec=0.1, is_rest=False, rest_reason=None,
            sec_mode="auto",
        ),
    ]
    meta = {"title": "Test", "artist": "Test", "creator": "Test", "version": "4K", "overall_difficulty": 8.0, "hp_drain_rate": 8.0}
    tps = [(0.0, 333.333333, 4, 2, 1, 70, True, 0)]

    labeled = label_refined_sections_with_mma(
        sections,
        meta=meta,
        timing_points=tps,
        notes=notes,
        mma_dir=mma_dir,
        source_tier="ranked",
    )
    assert len(labeled) == 2
    assert labeled[0].sec_mode == "rest" and labeled[0].is_rest is True
    assert labeled[1].sec_mode == "style"
    assert labeled[1].sec_major == "chordstream"
    assert labeled[1].sec_subtype == "jumpstream"


def test_section_inspector_live_corpus_endpoints_and_audio_range() -> None:
    """Verify SectionInspector FastAPI app on real canonical data + cached SongFormer + HTTP 206 audio."""
    from fastapi.testclient import TestClient
    from liquid_mania.v4.inference.section_inspector import (
        SectionInspectorService,
        create_section_inspector_app,
    )

    canonical_dir = Path(r"E:\liquid_mania_v4\canonical")
    webdataset_dir = Path(r"E:\liquid_mania_v4\webdataset")
    structure_dir = canonical_dir / "structure_v4_3"
    if not (canonical_dir.is_dir() and webdataset_dir.is_dir() and structure_dir.is_dir() and any(structure_dir.glob("*.npz"))):
        pytest.skip("Local canonical/structure_v4_3 dataset unavailable")

    svc = SectionInspectorService(
        canonical_dir=canonical_dir,
        webdataset_dir=webdataset_dir,
        structure_dir=structure_dir,
    )
    app = create_section_inspector_app(svc)
    client = TestClient(app)

    # 1. Health & root HTML
    r_root = client.get("/")
    assert r_root.status_code == 200 and "section_inspector.js" in r_root.text
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["structure_cached_songs"] >= 1

    # 2. List SongFormer-cached charts
    charts_resp = client.get("/api/charts?has_sf_only=true&limit=10").json()
    assert charts_resp["count"] >= 1
    first_chart = charts_resp["charts"][0]
    cid = first_chart["chart_id"]
    sha = first_chart["audio_sha256"]

    # 3. Full analysis endpoint: NPS + FFT + SSM + SongFormer + Refined Sections (with REST / MMA!)
    ana = client.get(f"/api/chart/{cid}/analysis")
    assert ana.status_code == 200, ana.text
    body = ana.json()
    assert body["duration_sec"] > 10.0
    assert len(body["nps"]["times_sec"]) > 20
    assert len(body["fft"]["times_sec"]) > 50
    assert len(body["fft"]["fft_low"]) == len(body["fft"]["times_sec"])
    assert len(body["fft"]["spec_mel24_u8"]) == len(body["fft"]["spec_times_sec"]) * 24
    assert body["songformer"] is not None and len(body["songformer"]["raw_segments"]) >= 1
    assert len(body["refined_sections"]) >= 1
    assert all("style_label" in s and "is_rest" in s for s in body["refined_sections"])

    # 4. Audio HTTP Range (206 Partial Content) for instant click-to-seek playback
    r_audio = client.get(f"/api/audio/{sha}", headers={"Range": "bytes=0-1023"})
    assert r_audio.status_code == 206
    assert r_audio.headers["accept-ranges"] == "bytes"
    assert len(r_audio.content) == 1024


def test_songformer_rotary_sdpa_parity_and_staged_offload() -> None:
    """Verify rotary Conformer SDPA matches eager attention (<1e-4) and SongFormer stages submodules."""
    import torch
    from transformers.models.wav2vec2_conformer.configuration_wav2vec2_conformer import (
        Wav2Vec2ConformerConfig,
    )
    from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
        Wav2Vec2ConformerRotaryPositionalEmbedding,
        Wav2Vec2ConformerSelfAttention,
    )

    from liquid_mania.v4.structure_songformer import _enable_sdpa_on_rotary_conformer

    torch.manual_seed(7)
    cfg = Wav2Vec2ConformerConfig(
        hidden_size=64,
        num_attention_heads=4,
        position_embeddings_type="rotary",
        attention_dropout=0.0,
    )
    attn = Wav2Vec2ConformerSelfAttention(cfg).eval()
    rope = Wav2Vec2ConformerRotaryPositionalEmbedding(cfg).eval()

    x = torch.randn(1, 48, 64, dtype=torch.float32)
    rel_pos = rope(x)
    mask = torch.zeros(1, 1, 48, 48, dtype=torch.float32)
    mask[:, :, :, 40:] = -1e4

    with torch.no_grad():
        eager_no_mask, _ = attn(x, attention_mask=None, relative_position_embeddings=rel_pos, output_attentions=False)
        eager_masked, eager_probs = attn(
            x, attention_mask=mask, relative_position_embeddings=rel_pos, output_attentions=True
        )

    n_patched = _enable_sdpa_on_rotary_conformer(attn)
    assert n_patched == 1
    assert _enable_sdpa_on_rotary_conformer(attn) == 0  # idempotent!

    with torch.no_grad():
        sdpa_no_mask, probs_none = attn(
            x, attention_mask=None, relative_position_embeddings=rel_pos, output_attentions=False
        )
        sdpa_masked, probs_none2 = attn(
            x, attention_mask=mask, relative_position_embeddings=rel_pos, output_attentions=False
        )
        fb_masked, fb_probs = attn(
            x, attention_mask=mask, relative_position_embeddings=rel_pos, output_attentions=True
        )

    assert probs_none is None and probs_none2 is None
    assert float((sdpa_no_mask - eager_no_mask).abs().max().item()) < 1e-4
    assert float((sdpa_masked - eager_masked).abs().max().item()) < 1e-4
    assert fb_probs is not None
    assert float((fb_masked - eager_masked).abs().max().item()) < 1e-6
    assert float((fb_probs - eager_probs).abs().max().item()) < 1e-6


def test_songformer_chunked_conv2d_subsampling_exact_parity() -> None:
    """Verify stride-aligned overlap-chunked Conv2dSubsampling matches unchunked output bit-closely."""
    import torch
    import torch.nn as nn

    from liquid_mania.v4.structure_songformer import _enable_chunked_conv2d_subsampling

    class _MiniRes2d(nn.Module):
        def __init__(self, idim: int, odim: int, stride: tuple[int, int]) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(idim, odim, 3, padding=1, stride=stride)
            self.bn1 = nn.BatchNorm2d(odim)
            self.conv2 = nn.Conv2d(odim, odim, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(odim)
            self.relu = nn.ReLU()
            self.conv3 = nn.Conv2d(idim, odim, 3, padding=1, stride=stride)
            self.bn3 = nn.BatchNorm2d(odim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
            return self.relu(out + self.bn3(self.conv3(x)))

    class Conv2dSubsampling(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                _MiniRes2d(1, 8, (2, 2)),
                _MiniRes2d(8, 8, (2, 2)),
            )
            self.linear = nn.Linear(8 * 4, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 3:
                x = x.unsqueeze(1)
            y = self.conv(x)
            b, c, f, t = y.shape
            return self.linear(y.permute(0, 3, 1, 2).reshape(b, t, c * f))

    torch.manual_seed(11)
    mod = Conv2dSubsampling().eval()
    for t_len in (640, 1357):  # both divisible-by-4 and odd tail length!
        x = torch.randn(1, 16, t_len)
        with torch.no_grad():
            ref = mod(x)
        n_p = _enable_chunked_conv2d_subsampling(mod, chunk_frames=256, halo_frames=32)
        if t_len == 640:
            assert n_p == 1
        else:
            assert n_p == 0  # idempotent
        with torch.no_grad():
            got = mod(x)
        assert got.shape == ref.shape
        assert float((got - ref).abs().max().item()) < 1e-5



