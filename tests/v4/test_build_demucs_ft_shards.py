"""Fast CPU unit tests for Pillar A cloud stem sharding (`build_demucs_ft_shards.py`)."""

from __future__ import annotations

import ast
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
from typing import Any
import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from liquid_mania.v4.dataset import build_demucs_ft_shards as bdfs
from liquid_mania.v4.dataset.audio_loader import AudioLoader
from liquid_mania.v4.dataset.schema import (
    STEM_ORDER,
    audio_index_pa_schema,
    demucs_index_pa_schema,
    songs_pa_schema,
)


# ---------------------------------------------------------------------------
# Helpers & Picklable Mock Separators (safe for multiprocessing "spawn")
# ---------------------------------------------------------------------------


def _make_stereo_wav_bytes(
    *,
    duration_sec: float = 0.6,
    sr: int = 44100,
    freq_l: float = 330.0,
    freq_r: float = 440.0,
    amp: float = 0.5,
) -> bytes:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    left = amp * np.sin(2.0 * math.pi * freq_l * t)
    right = amp * np.cos(2.0 * math.pi * freq_r * t)
    interleaved = np.empty(2 * n, dtype=np.float64)
    interleaved[0::2] = left
    interleaved[1::2] = right
    pcm16 = np.rint(np.clip(interleaved, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _build_mini_webdataset(
    root: Path,
    shas: list[str],
    *,
    corrupt_shas: set[str] | None = None,
    with_canonical: bool = True,
) -> tuple[Path, Path | None]:
    wds_dir = root / "webdataset"
    wds_dir.mkdir(parents=True, exist_ok=True)
    corrupt_set = corrupt_shas or set()

    shard_name = "shard_0000.tar"
    shard_path = wds_dir / shard_name
    blobs: dict[str, bytes] = {}
    with tarfile.open(shard_path, "w", format=tarfile.PAX_FORMAT) as tf:
        for i, sha in enumerate(shas):
            if sha in corrupt_set:
                data = b"NOT_VALID_AUDIO_CORRUPT_HEADER_0000"
                mname = f"{sha}.opus"
            else:
                data = _make_stereo_wav_bytes(
                    duration_sec=0.5,
                    freq_l=260.0 + 40.0 * i,
                    freq_r=390.0 + 40.0 * i,
                    amp=0.45,
                )
                mname = f"{sha}.wav"
            blobs[sha] = data
            ti = tarfile.TarInfo(name=mname)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    rows: list[dict[str, Any]] = []
    with tarfile.open(shard_path, "r") as tf:
        for sha in shas:
            ext = "opus" if sha in corrupt_set else "wav"
            mi = tf.getmember(f"{sha}.{ext}")
            rows.append(
                {
                    "audio_sha256": sha,
                    "shard_name": shard_name,
                    "offset_bytes": int(mi.offset_data),
                    "size_bytes": int(mi.size),
                    "codec": "wav_test",
                }
            )
    pq.write_table(pa.Table.from_pylist(rows, schema=audio_index_pa_schema()), wds_dir / "audio_index.parquet")

    can_dir: Path | None = None
    if with_canonical:
        can_dir = root / "canonical"
        can_dir.mkdir(parents=True, exist_ok=True)
        song_rows = []
        for sha in shas:
            rel = f"extra_blobs/{sha[0]}/{sha[:2]}/{sha}.wav"
            p = can_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(blobs[sha])
            song_rows.append(
                {
                    "audio_sha256": sha,
                    "source_root": "extra_blobs",
                    "local_blob_relpath": rel,
                    "duration_sec": 0.5,
                }
            )
        pq.write_table(pa.Table.from_pylist(song_rows, schema=songs_pa_schema()), can_dir / "songs.parquet")

    return wds_dir, can_dir


def _picklable_mock_separator(
    stereo_44k1: np.ndarray,
    *,
    target_len_48k: int | None = None,
    device: str = "cpu",
    torch_home: Path | None = None,
    offload_to_cpu: bool = True,
    model_name: str = "htdemucs_ft",
    shifts: int | None = None,
    overlap: float = 0.25,
) -> np.ndarray:
    """Deterministic picklable 4-stem mock separator producing distinct tonal stems."""
    assert stereo_44k1.ndim == 2 and stereo_44k1.shape[0] == 2
    assert offload_to_cpu is False
    n = int(target_len_48k) if target_len_48k is not None else int(round(stereo_44k1.shape[1] * 48000.0 / 44100.0))
    t = np.arange(n, dtype=np.float32) / 48000.0
    # Distinct amplitudes & frequencies per stem in locked order: drums, bass, vocals, other
    amps = (0.20, 0.35, 0.50, 0.65)
    freqs = (220.0, 330.0, 440.0, 550.0)
    stems = np.stack([a * np.sin(2.0 * np.pi * f * t) for a, f in zip(amps, freqs)], axis=0).astype(np.float32)
    return stems


def _picklable_mock_offload(torch_home: Path | None = None, *, model_name: str | None = None) -> None:
    return None


# ---------------------------------------------------------------------------
# 1. AST & Runtime Import Isolation
# ---------------------------------------------------------------------------


def test_ast_isolation_and_runtime_import_hygiene() -> None:
    """build_demucs_ft_shards.py must have zero banned or heavy ML imports anywhere."""
    fpath = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "liquid_mania"
        / "v4"
        / "dataset"
        / "build_demucs_ft_shards.py"
    )
    tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))

    banned_anywhere = {
        "torch",
        "torchaudio",
        "demucs",
        "huggingface_hub",
        "ncps",
        "beat_this",
        "audio_separator",
        "liquid_mania.inference",
        "liquid_mania.data",
        "liquid_mania.protocol",
    }
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names if a.name != "*"]
        for mod in mods:
            root = mod.split(".")[0]
            for bad in banned_anywhere:
                assert mod != bad and not mod.startswith(f"{bad}.") and root != bad, (
                    f"Forbidden import {mod!r} in build_demucs_ft_shards.py"
                )

    env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys; import liquid_mania.v4.dataset.build_demucs_ft_shards; "
        "leaked = [m for m in ('torch','torchaudio','demucs','huggingface_hub','ncps','beat_this') if m in sys.modules]; "
        "assert not leaked, f'Leaked runtime imports: {leaked}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=30.0)
    assert proc.returncode == 0, f"Runtime import isolation failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Shard Creation, Exact Schema Round-Trip, Param Forwarding & Drive Sync
# ---------------------------------------------------------------------------


def test_webdataset_shard_creation_audioloader_roundtrip_and_param_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shas = [f"{i:064x}" for i in range(1, 4)]
    wds_dir, can_dir = _build_mini_webdataset(tmp_path, shas, with_canonical=True)
    out_dir = tmp_path / "demucs_out"
    drive_dir = tmp_path / "drive_sync"
    torch_home = tmp_path / "torch_home"

    sep_calls: list[dict[str, Any]] = []
    offload_calls: list[tuple[Path | None, str | None]] = []

    def _mock_sep(
        stereo_44k1: np.ndarray,
        *,
        target_len_48k: int | None = None,
        device: str = "auto",
        torch_home: Path | None = None,
        offload_to_cpu: bool = True,
        model_name: str = "htdemucs",
        shifts: int | None = None,
        overlap: float = 0.25,
    ) -> np.ndarray:
        sep_calls.append(
            {
                "shape": stereo_44k1.shape,
                "target_len_48k": target_len_48k,
                "device": device,
                "torch_home": torch_home,
                "offload_to_cpu": offload_to_cpu,
                "model_name": model_name,
                "shifts": shifts,
                "overlap": overlap,
            }
        )
        return _picklable_mock_separator(
            stereo_44k1,
            target_len_48k=target_len_48k,
            device=device,
            torch_home=torch_home,
            offload_to_cpu=offload_to_cpu,
            model_name=model_name,
            shifts=shifts,
            overlap=overlap,
        )

    def _mock_offload(th: Path | None = None, *, model_name: str | None = None) -> None:
        offload_calls.append((th, model_name))

    monkeypatch.setattr(bdfs, "separate_stereo_44k1_to_4stems_48k", _mock_sep)
    monkeypatch.setattr(bdfs, "offload_htdemucs_cache", _mock_offload)

    rc = bdfs.main(
        [
            "--canonical-dir",
            str(can_dir),
            "--webdataset-dir",
            str(wds_dir),
            "--out-dir",
            str(out_dir),
            "--drive-sync-dir",
            str(drive_dir),
            "--model",
            "htdemucs_ft",
            "--shifts",
            "2",
            "--overlap",
            "0.30",
            "--device",
            "cpu",
            "--torch-home",
            str(torch_home),
            "--shard-size",
            "2",
            "--codec",
            "opus",
            "--decode-workers",
            "2",
            "--encode-workers",
            "2",
            "--prefetch",
            "4",
            "--temp-dir",
            str(tmp_path / "explicit_tmp"),
        ]
    )
    assert rc == 0

    # Verify exact forwarding of model_name, shifts, overlap, device, torch_home, offload_to_cpu=False
    assert len(sep_calls) == 3
    for c in sep_calls:
        assert c["model_name"] == "htdemucs_ft"
        assert c["shifts"] == 2
        assert abs(c["overlap"] - 0.30) < 1e-6
        assert c["device"] == "cpu"
        assert Path(c["torch_home"]) == torch_home
        assert c["offload_to_cpu"] is False
        assert c["shape"][0] == 2
    assert offload_calls == [(torch_home, "htdemucs_ft")]

    # Verify 2 shards (2 + 1), byte-exact drive sync, and zero stray .tmp files in both local & drive
    for check_dir in (out_dir, drive_dir):
        shards = sorted(p.name for p in check_dir.glob("demucs_shard_*.tar"))
        assert shards == ["demucs_shard_0000.tar", "demucs_shard_0001.tar"]
        assert list(check_dir.glob("*.tmp")) == []

        idx_tbl = pq.read_table(check_dir / "demucs_index.parquet")
        assert idx_tbl.schema.equals(demucs_index_pa_schema(), check_metadata=False)
        assert idx_tbl.num_rows == 12  # 3 songs x 4 stems

        rows = idx_tbl.to_pylist()
        pks = [(r["audio_sha256"], r["stem_name"]) for r in rows]
        assert len(pks) == len(set(pks))  # strict composite PK uniqueness
        assert set(r["codec"] for r in rows) == {"opus_64k_mono_48k"}

        # Verify all 4 stems of each song live in the EXACT SAME shard
        for sha in shas:
            s_rows = [r for r in rows if r["audio_sha256"] == sha]
            assert [r["stem_name"] for r in s_rows] == list(STEM_ORDER[1:])
            assert len({r["shard_name"] for r in s_rows}) == 1

        summary = json.loads((check_dir / "run_summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "completed"
        assert summary["model"] == "htdemucs_ft"
        assert summary["shifts"] == 2
        assert summary["newly_completed_songs"] == 3
        assert summary["total_completed_songs"] == 3
        assert summary["failed_songs_this_run"] == 0
        assert summary["zero_nan_verified"] is True
        assert summary["shards_written_this_run"] == 2

        manifest = json.loads((check_dir / "drive_sync_manifest.json").read_text(encoding="utf-8"))
        assert manifest["total_shards"] == 2
        assert manifest["pending_sync_shards"] == []

    # Verify byte-identical shard & index replication to drive_sync_dir
    for fname in ("demucs_shard_0000.tar", "demucs_shard_0001.tar", "demucs_index.parquet"):
        assert (drive_dir / fname).read_bytes() == (out_dir / fname).read_bytes()

    # Round-trip compatibility check with production AudioLoader(canonical_dir=None)!
    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=wds_dir, demucs_dir=out_dir) as loader:
        for sha in shas:
            assert loader.has_demucs(sha) is True
            ch5 = loader.load_5ch_48k(sha)
            assert ch5.ndim == 2 and ch5.shape[0] == 5 and ch5.shape[1] > 10000
            assert ch5.dtype == np.float32
            assert np.all(np.isfinite(ch5))
            # Verify locked STEM_ORDER[1:] amplitude ordering (drums < bass < vocals < other)
            rms = [float(np.sqrt(np.mean(ch5[k, 2000:-2000] ** 2))) for k in range(1, 5)]
            assert rms[0] < rms[1] < rms[2] < rms[3], f"Unexpected stem RMS order: {rms}"

    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=wds_dir, demucs_dir=drive_dir) as dloader:
        assert all(dloader.has_demucs(sha) for sha in shas)
        assert dloader.load_5ch_48k(shas[-1]).shape[0] == 5


# ---------------------------------------------------------------------------
# 3. Crash-Safe Resume, Partial Pruning, Duplicate Prevention & Drive Recovery
# ---------------------------------------------------------------------------


def test_resume_skips_completed_prunes_partial_and_recovers_from_drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shas = [f"{i:064x}" for i in range(10, 14)]
    wds_dir, _ = _build_mini_webdataset(tmp_path, shas, with_canonical=False)
    out_dir = tmp_path / "staging"
    drive_dir = tmp_path / "drive"
    torch_home = tmp_path / "torch_home"

    sep_count = {"n": 0}

    def _counting_sep(stereo_44k1: np.ndarray, **kwargs: Any) -> np.ndarray:
        sep_count["n"] += 1
        return _picklable_mock_separator(stereo_44k1, **kwargs)

    # Run 1: process only first 2 songs (--max-songs 2 --shard-size 2)
    rep1 = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=out_dir,
        drive_sync_dir=drive_dir,
        torch_home=torch_home,
        device="cpu",
        shard_size=2,
        max_songs=2,
        codec="pcm16",
        decode_workers=2,
        encode_workers=2,
        separate_fn=_counting_sep,
        offload_fn=_picklable_mock_offload,
    )
    assert rep1["newly_completed_songs"] == 2
    assert rep1["total_completed_songs"] == 2
    assert rep1["shards_written_this_run"] == 1
    assert sep_count["n"] == 2

    # Safety guard: refusing to overwrite existing demucs_index.parquet without --resume or --overwrite
    with pytest.raises(FileExistsError, match="--resume"):
        bdfs.build_demucs_ft_shards(
            webdataset_dir=wds_dir,
            out_dir=out_dir,
            torch_home=torch_home,
            device="cpu",
            codec="pcm16",
            separate_fn=_counting_sep,
            offload_fn=_picklable_mock_offload,
        )

    # Simulate partial crash: drop 'other' stem for song #2 from local & drive index + drop orphan .tmp
    tbl1 = pq.read_table(out_dir / "demucs_index.parquet")
    pruned = [r for r in tbl1.to_pylist() if not (r["audio_sha256"] == shas[1] and r["stem_name"] == "other")]
    for d in (out_dir, drive_dir):
        pq.write_table(pa.Table.from_pylist(pruned, schema=demucs_index_pa_schema()), d / "demucs_index.parquet")
    orphan = out_dir / "demucs_shard_0099.tar.tmp"
    orphan.write_bytes(b"corrupt_partial_shard")

    # Run 2: --resume with --max-songs 2 -> skips shas[0], prunes & re-separates shas[1], adds shas[2]
    sep_count["n"] = 0
    rep2 = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=out_dir,
        drive_sync_dir=drive_dir,
        torch_home=torch_home,
        device="cpu",
        shard_size=2,
        max_songs=2,
        resume=True,
        codec="pcm16",
        decode_workers=2,
        encode_workers=2,
        separate_fn=_counting_sep,
        offload_fn=_picklable_mock_offload,
    )
    assert not orphan.exists()
    assert rep2["already_completed_before_run"] == 1
    assert rep2["pruned_partial_songs"] == 1
    assert rep2["newly_completed_songs"] == 2
    assert rep2["total_completed_songs"] == 3
    assert sep_count["n"] == 2  # shas[0] NOT re-separated!
    assert sorted(p.name for p in drive_dir.glob("demucs_shard_*.tar")) == [
        "demucs_shard_0000.tar",
        "demucs_shard_0001.tar",
    ]

    # Run 3: Simulate brand-new Colab VM with EMPTY local staging dir recovering from drive_dir!
    fresh_staging = tmp_path / "fresh_vm_staging"
    sep_count["n"] = 0
    rep3 = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=fresh_staging,
        drive_sync_dir=drive_dir,
        torch_home=torch_home,
        device="cpu",
        shard_size=2,
        resume=True,
        codec="pcm16",
        decode_workers=2,
        encode_workers=2,
        separate_fn=_counting_sep,
        offload_fn=_picklable_mock_offload,
    )
    assert rep3["already_completed_before_run"] == 3
    assert rep3["newly_completed_songs"] == 1  # ONLY remaining shas[3]!
    assert rep3["total_completed_songs"] == 4
    assert sep_count["n"] == 1

    # Zero duplicate composite keys in final Drive index; all 4 load cleanly via AudioLoader
    final_tbl = pq.read_table(drive_dir / "demucs_index.parquet")
    assert final_tbl.num_rows == 16
    rows = final_tbl.to_pylist()
    assert len({(r["audio_sha256"], r["stem_name"]) for r in rows}) == 16

    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=wds_dir, demucs_dir=drive_dir) as loader:
        for sha in shas:
            assert loader.has_demucs(sha) is True
        # Spot-check 5ch decode across shard 0 (initial), shard 1 (pruned+re-separated), shard 2 (Drive-recovered)
        for sha_chk in (shas[0], shas[1], shas[3]):
            assert loader.load_5ch_48k(sha_chk).shape[0] == 5

    # Run 4: Idempotent no-op resume when 100% done -> zero Demucs calls!
    sep_count["n"] = 0
    rep4 = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=fresh_staging,
        drive_sync_dir=drive_dir,
        torch_home=torch_home,
        device="cpu",
        resume=True,
        codec="pcm16",
        separate_fn=_counting_sep,
        offload_fn=_picklable_mock_offload,
    )
    assert rep4["scheduled_this_run"] == 0
    assert rep4["newly_completed_songs"] == 0
    assert rep4["total_completed_songs"] == 4
    assert sep_count["n"] == 0


# ---------------------------------------------------------------------------
# 4. Corrupt Audio, NaN Stems & Separator Failures Logged and Skipped Cleanly
# ---------------------------------------------------------------------------


def test_corrupt_audio_nan_stems_and_separator_errors_skipped_and_logged(tmp_path: Path) -> None:
    sha_ok = "a" * 64
    sha_corrupt = "b" * 64
    sha_nan = "c" * 64
    sha_oom = "d" * 64
    shas = [sha_ok, sha_corrupt, sha_nan, sha_oom]

    wds_dir, _ = _build_mini_webdataset(tmp_path, shas, corrupt_shas={sha_corrupt}, with_canonical=False)
    out_dir = tmp_path / "demucs_err_test"
    torch_home = tmp_path / "torch_home"

    # Track calls in order (sha_corrupt fails at decode before reaching separator)
    valid_call_idx = {"i": 0}

    def _faulty_sep(stereo_44k1: np.ndarray, **kwargs: Any) -> np.ndarray:
        idx = valid_call_idx["i"]
        valid_call_idx["i"] += 1
        if idx == 0:
            return _picklable_mock_separator(stereo_44k1, **kwargs)
        if idx == 1:
            arr = _picklable_mock_separator(stereo_44k1, **kwargs)
            arr[2, 100] = np.nan  # NaN injected into vocals stem
            return arr
        raise RuntimeError("Simulated CUDA OOM")

    rep = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=out_dir,
        torch_home=torch_home,
        device="cpu",
        shard_size=2,
        codec="pcm16",
        decode_workers=1,
        encode_workers=1,
        prefetch=1,
        separate_fn=_faulty_sep,
        offload_fn=_picklable_mock_offload,
    )

    assert rep["status"] == "completed_with_errors"
    assert rep["newly_completed_songs"] == 1
    assert rep["total_completed_songs"] == 1
    assert rep["failed_songs_this_run"] == 3
    assert rep["nan_failures_this_run"] == 1
    assert rep["zero_nan_verified"] is False

    failed_lines = [
        json.loads(line)
        for line in (out_dir / "failed_songs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(failed_lines) == 3
    by_sha = {r["audio_sha256"]: r for r in failed_lines}
    assert by_sha[sha_corrupt]["stage"] == "decode"
    assert by_sha[sha_nan]["stage"] == "nan_check"
    assert by_sha[sha_oom]["stage"] == "separate"

    idx_tbl = pq.read_table(out_dir / "demucs_index.parquet")
    assert idx_tbl.num_rows == 4
    assert set(idx_tbl["audio_sha256"].to_pylist()) == {sha_ok}

    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=wds_dir, demucs_dir=out_dir) as loader:
        assert loader.has_demucs(sha_ok) is True
        assert loader.has_demucs(sha_corrupt) is False
        assert loader.has_demucs(sha_nan) is False
        assert loader.has_demucs(sha_oom) is False

    # Circuit breaker check (--max-consecutive-errors 2)
    out_cb = tmp_path / "demucs_cb"
    with pytest.raises(RuntimeError, match="consecutive song failures"):
        bdfs.build_demucs_ft_shards(
            webdataset_dir=wds_dir,
            out_dir=out_cb,
            torch_home=torch_home,
            device="cpu",
            codec="pcm16",
            decode_workers=1,
            encode_workers=1,
            prefetch=1,
            max_consecutive_errors=2,
            separate_fn=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("always_fail")),
            offload_fn=_picklable_mock_offload,
        )


# ---------------------------------------------------------------------------
# 5. Local-Ref, Manifest Formats & Codec Variants (flac / opus_96k / pcm16)
# ---------------------------------------------------------------------------


def test_local_ref_manifests_and_codecs_roundtrip(tmp_path: Path) -> None:
    shas = [f"{i:064x}" for i in range(20, 23)]
    wds_dir, can_dir = _build_mini_webdataset(tmp_path, shas, with_canonical=True)
    assert can_dir is not None
    torch_home = tmp_path / "torch_home"

    # Test JSON manifest selecting 2 songs in local_ref mode with FLAC codec
    man_json = tmp_path / "subset.json"
    man_json.write_text(json.dumps({"songs": shas[:2]}), encoding="utf-8")

    out_flac = tmp_path / "out_flac"
    rep_flac = bdfs.build_demucs_ft_shards(
        canonical_dir=can_dir,
        manifest_path=man_json,
        out_dir=out_flac,
        torch_home=torch_home,
        device="cpu",
        shard_size=10,
        codec="flac",
        decode_workers=2,
        encode_workers=2,
        separate_fn=_picklable_mock_separator,
        offload_fn=_picklable_mock_offload,
    )
    assert rep_flac["audio_mode"] == "local_ref"
    assert rep_flac["codec"] == "flac_mono_48k"
    assert rep_flac["newly_completed_songs"] == 2
    with AudioLoader(mode="local_ref", canonical_dir=can_dir, demucs_dir=out_flac) as loader:
        assert loader.has_demucs(shas[0]) is True
        assert loader.has_demucs(shas[1]) is True
        assert loader.has_demucs(shas[2]) is False
        assert loader.load_5ch_48k(shas[0]).shape[0] == 5

    # Test direct manifest_paths (CSV with audio_path) + opus_96k codec
    wav_direct = tmp_path / "direct_song.wav"
    wav_direct.write_bytes(_make_stereo_wav_bytes(duration_sec=0.4))
    man_csv = tmp_path / "direct.csv"
    man_csv.write_text(f"song_id,audio_path\n{'e'*64},{wav_direct}\n", encoding="utf-8")

    out_mp = tmp_path / "out_manifest_paths"
    rep_mp = bdfs.build_demucs_ft_shards(
        manifest_path=man_csv,
        out_dir=out_mp,
        torch_home=torch_home,
        device="cpu",
        codec="opus_96k",
        separate_fn=_picklable_mock_separator,
        offload_fn=_picklable_mock_offload,
    )
    assert rep_mp["audio_mode"] == "manifest_paths"
    assert rep_mp["codec"] == "opus_96k_mono_48k"
    assert rep_mp["newly_completed_songs"] == 1
    assert pq.read_table(out_mp / "demucs_index.parquet").num_rows == 4

    # Codec spec validation errors
    with pytest.raises(ValueError):
        bdfs.resolve_codec_spec("mp3_bad")
    with pytest.raises(ValueError):
        bdfs.resolve_codec_spec("opus", bitrate="invalid")


# ---------------------------------------------------------------------------
# 6. Multi-GPU-Worker Spawn Concurrency & Local Shard Eviction
# ---------------------------------------------------------------------------


def test_multi_gpu_workers_spawn_and_evict_local_shards(tmp_path: Path) -> None:
    shas = [f"{i:064x}" for i in range(30, 34)]
    wds_dir, _ = _build_mini_webdataset(tmp_path, shas, with_canonical=False)
    out_dir = tmp_path / "mp_staging"
    drive_dir = tmp_path / "mp_drive"
    torch_home = tmp_path / "torch_home"

    rep = bdfs.build_demucs_ft_shards(
        webdataset_dir=wds_dir,
        out_dir=out_dir,
        drive_sync_dir=drive_dir,
        evict_local_shards=True,
        torch_home=torch_home,
        device="cpu",
        shard_size=2,
        codec="pcm16",
        gpu_workers=2,
        decode_workers=1,
        encode_workers=2,
        prefetch=4,
        separate_fn=_picklable_mock_separator,
        offload_fn=_picklable_mock_offload,
    )

    assert rep["status"] == "completed"
    assert rep["gpu_workers"] == 2
    assert rep["newly_completed_songs"] == 4
    assert rep["total_completed_songs"] == 4
    assert rep["shards_written_this_run"] == 2
    assert rep["synced_shards_this_run"] == 2
    assert rep["failed_songs_this_run"] == 0
    assert rep["zero_nan_verified"] is True

    # Local staging shards evicted after verified Drive copy; Drive holds both shards intact
    assert list(out_dir.glob("demucs_shard_*.tar")) == []
    assert not (out_dir / "_ipc_tmp").exists()
    assert sorted(p.name for p in drive_dir.glob("demucs_shard_*.tar")) == [
        "demucs_shard_0000.tar",
        "demucs_shard_0001.tar",
    ]

    idx_tbl = pq.read_table(drive_dir / "demucs_index.parquet")
    assert idx_tbl.schema.equals(demucs_index_pa_schema(), check_metadata=False)
    assert idx_tbl.num_rows == 16
    rows = idx_tbl.to_pylist()
    assert len({(r["audio_sha256"], r["stem_name"]) for r in rows}) == 16
    for sha in shas:
        s_rows = [r for r in rows if r["audio_sha256"] == sha]
        assert {r["stem_name"] for r in s_rows} == set(STEM_ORDER[1:])
        assert len({r["shard_name"] for r in s_rows}) == 1

    with AudioLoader(mode="webdataset", canonical_dir=None, webdataset_dir=wds_dir, demucs_dir=drive_dir) as loader:
        for sha in shas:
            assert loader.has_demucs(sha) is True
        # Decode one song from each shard
        shard_rep = {}
        for r in rows:
            shard_rep.setdefault(r["shard_name"], r["audio_sha256"])
        for sha_chk in shard_rep.values():
            ch5 = loader.load_5ch_48k(sha_chk)
            assert ch5.shape[0] == 5 and np.all(np.isfinite(ch5))


# ---------------------------------------------------------------------------
# 7. Zero C: Drive Hygiene (TORCH_HOME guard)
# ---------------------------------------------------------------------------


def test_windows_torch_home_required_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name != "nt":
        pytest.skip("Windows C: drive guard check")
    shas = ["f" * 64]
    wds_dir, _ = _build_mini_webdataset(tmp_path, shas, with_canonical=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    with pytest.raises(ValueError, match="TORCH_HOME"):
        bdfs.build_demucs_ft_shards(
            webdataset_dir=wds_dir,
            out_dir=tmp_path / "out_no_th",
            torch_home=None,
            device="cpu",
            separate_fn=_picklable_mock_separator,
            offload_fn=_picklable_mock_offload,
        )
