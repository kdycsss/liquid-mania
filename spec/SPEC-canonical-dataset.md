# Spec: Canonical Dataset (`canonical-dataset`) — V4

> **Capability Map ID**: `canonical-dataset`  
> **Depends On**: None (Wave 1)  
> **Consumers**: `timing-engine` (optional benchmark script), `eval-and-grpo`, `liquid-v4-model`, `studio-inference` (and future `v4-HB`)

---

## 1. Objective

Build a **model-agnostic, lossless raw audio & 4K beatmap dataset layer** from the user's read-only `osu!lazer` library (`F:\osufile`: `18,904` raw 4K charts across `70,752` blob files / `80.09 GB` as of catalog snapshot, plus standalone `.osz` packs in `F:\osufile\exports\`).

Why this exists: v3 baked lossy `100Hz / hop=240 / n_fft=1024` STFT tensors directly into `.pt` shards—forcing a full rebuild whenever audio representation changes—discarded `4,624` Dan/Tech charts, and dropped per-note `hitSample` volume/sampleset fields. In v4, raw audio references/portable Opus waveforms and exact `float64` `.osu` v14 events are stored **once** in a strict **one-way pipeline** (`build_canonical` → `build_sidecar` → `pack_webdataset`) so any continuous-time LNN frontend, asynchronous trigger, or `v4-HB` extension reuses the dataset with **zero reprocessing**.

---

## 2. Tech Stack & Runtime Prerequisites

- Python `>=3.10` (`.venv\Scripts\python.exe`)
- Wave-1 `pyproject.toml` updates: add **`pyarrow>=15.0`**, **`scipy>=1.11`** (used by `resample_poly` and Wave-1 `timing-engine`), and remove the `C:`-drive `addopts = "--basetemp=.pytest_tmp"` trap in `pyproject.toml:36` (tests use Python stdlib `wave` for WAV fixtures — zero `soundfile` runtime dependency!). Install via **`uv`** (`.venv` is `uv`-managed without `pip.exe`) using `UV_CACHE_DIR=E:\liquid_mania_v4\tmp\uv-cache` and `TEMP=TMP=E:\liquid_mania_v4\tmp\pip-tmp`.
- Canonical audio probing/decoding/encoding: **`ffmpeg`** on `PATH` (single canonical `48,000 Hz` mono `float32` decoder across Local Reference & Cloud Opus modes; genuine 2-channel `44.1 kHz` stereo `ffmpeg` decoder for `D1` Demucs; zero `ffprobe` dependency in `canonical-dataset`).
- Read-only `osu!lazer` Realm indexer: `LazerIndex.exe` (resolved via `--lazer-index-bin`, defaulting to `E:\liquid_mania_v4\_bin\LazerIndex.exe` staged from `E:\liquid_mania_4k_shards\_bin\` in Step 0, or built off-`C:` via `dotnet build` into `E:\liquid_mania_v4\_bin\`; **MUST pass `--temp-dir <scratch_dir>`** so `client.realm` is NEVER copied to `C:`).
- Step-2 (`build_sidecar.py`) tools: `src/liquid_mania/protocol/sunny_rebirth.py` (`analyze_sunny_rebirth`), `src/liquid_mania/protocol/pattern_taxonomy_v3.py` (`detect_vibro_4layer`), and `tools/mma_bridge/analyze_batch.mjs` (Node.js + `--mma-dir E:\liquid_mania_v4\_deps\osumania_map_analyser`, staged in Step 0; zero `annotate_chart_2s_v3` dependency!).
- Optional `demucs` (`htdemucs`, lazily imported strictly inside `--mode demucs` / `separate_stereo_44k1_to_4stems_48k` / `separate_file_5ch_48k`) for Phase-1 Ablation 2 raw-waveform separation.
- **Import Isolation Contract**:
  - **Hard Ban (All of `src/liquid_mania/v4/`)**: ZERO `ncps` and ZERO `beat_this` imports (direct or transitive).
  - **Step-1 `torch`-Free Boundary**: `schema.py`, `osu_lossless.py`, `dedup.py`, and `build_canonical.py` vendor pure-stdlib 4K fingerprinting (`rate_dedup.py`) and tournament regex (`detect_tournament_trait`) directly inside `v4/dataset/` with **zero `liquid_mania.{data,protocol}` or `torch` imports anywhere** (top-level or nested). `audio_loader.py` has **zero module-level `torch`/`demucs`/`huggingface_hub` imports** (lazy `import torch`/`demucs`/`huggingface_hub` permitted strictly inside the Demucs helpers `separate_stereo_44k1_to_4stems_48k`, `separate_file_5ch_48k`, `_redirect_demucs_caches`, and `offload_htdemucs_cache`, verified by both AST and runtime subprocess import checks).
  - **Step-2 & Demucs Lazy `torch`**: `build_sidecar.py` (`sunny_rebirth`/`pattern_taxonomy_v3`, whose parent `protocol/__init__.py` imports `torch`) and `pack_webdataset.py --mode demucs` (`demucs`) lazily import `torch`, bounding Windows `spawn` `ProcessPoolExecutor(max_workers=4)` to keep worker RAM predictable.

---

## 3. Data Contracts & Storage Schemas

### 3.1 Two-Mode Audio Store & Local `E:` Disk Budget (`39.3 GB` Free)

1. **Local Reference Mode (Default on Windows — `< 2 GB` extra audio/metadata)**:
   - `songs.parquet` is the **sole owner** of local audio path resolution (`charts.parquet` stores ONLY portable `audio_sha256`, zero Windows paths!).
   - For `F:\osufile` songs, `local_blob_relpath` uses normalized POSIX `/` separators (`"files/a/ab/<sha256>"`).
   - For `F:\osufile\exports\*.osz` songs whose `audio_sha256` is absent from `F:\osufile\files\`, `build_canonical.py` probes audio via ephemeral `--scratch-dir` (defaulting to `<out_dir>/_tmp` on normal builds or sibling `<out_dir>.dryrun_tmp` under `--dry-run`, always cleaned in `try/finally`) and materializes deduplicated audio blobs into `<out_dir>/extra_blobs/<a/ab/sha256>` (`< 400 MB`) **strictly for surviving `songs.parquet` entries** (zero orphan blobs, zero persistent artifacts and `<out_dir>` untouched under `--dry-run`), collapsing Local Reference Mode to **one unified plain-file loader**.
   - Canonical mix decoding runs `ffmpeg -nostdin -vn -v error -i <path> -ac 1 -ar 48000 -f f32le -` (`timeout=30.0 s`; strips Ogg-Opus `PreSkip` natively, verified `< 0.5 ms` impulse alignment in unit tests).
2. **Cloud Portable Pack Mode (For Colab Ultra / Google Drive — Resumable Atomic Writes)**:
   - **Mix Shards (`--mode mix`, Genuine Stereo `112 kbps` Opus — Enables Cloud Stereo Demucs!)**: Joins `charts.parquet` with `sidecar_v4.parquet` on `chart_id` (failing fast if `sidecar_v4.parquet` is missing or lacks any `chart_id`) and selects every unique `audio_sha256` in `songs.parquet` with `>= 1` non-vibro (`is_vibro_spam == False`) chart across **`train`, `val`, and `benchmark_holdout`** (non-canonical rate clones are already collapsed in Step 1, guaranteeing 100% `local_ref` ↔ `webdataset` referential parity!). Encodes via a single direct `ffmpeg -nostdin -vn -v error -i <path> -ac 2 -ar 48000 -c:a libopus -b:a <bitrate> -application audio -f ogg pipe:1` pass to **genuine stereo `48 kHz` Opus** (default `--bitrate 112k`, `codec = f"opus_{bitrate}_stereo_48k"`, `~2.6 MB/song`, failing fast on unexpected decode/encode errors since Step 1 verified every blob!), packs deterministic sorted `audio_sha256` into `~512 MB` `.tar` shards (`shard_0000.tar`, member `<audio_sha256>.opus`, atomic `.tmp → os.replace`), deletes orphaned `*.tmp` files on startup, and atomically flushes **`audio_index.parquet`** (`*.tmp → os.replace`, recording exact `TarInfo.offset_data` PAX-safe offsets) **after every finalized shard** (idempotent shard-level resume loads existing index rows whose `shard_name` exists on disk and increments from `max_shard_idx + 1`). Because mix shards preserve genuine stereo, **both** Ablation-2 (`2k + val RC`) and conditional full-corpus Demucs can run directly on Colab GPU from uploaded `webdataset/` shards without ever feeding fake mono or burning 5 h / `13–14 GB` locally on Windows!
   - **Demucs 4-Stem Raw-Waveform Shards (`--mode demucs --audio-mode local_ref|webdataset --subset ablation_subset_2k.parquet --include-val-rc`)**:
     - Covers BOTH the `2,000` `train` songs in `ablation_subset_2k.parquet` AND all eligible `val` RC songs (`~500` unique songs via `--include-val-rc`, exact predicate joining `charts.parquet` + `sidecar_v4.parquet`: `split == "val" and chart_mode_v4 in {"PURE_RC", "DECO_LN"} and is_vibro_spam == False and grouped_rows_1ms <= 8000`; fails fast if `sidecar_v4.parquet` is missing!). `--subset` and `--allow-full-corpus` are **mutually exclusive** (fail fast if both are passed; omitting `--subset` fails fast unless `--allow-full-corpus` is explicitly passed!). Under `--allow-full-corpus`, selects all unique `audio_sha256` from `charts.parquet` joined with `sidecar_v4.parquet` where `is_vibro_spam == False` (matching `--mode mix` with zero `songs.parquet` dependency on Colab!).
     - Decodes **genuine 2-channel `44.1 kHz` stereo** via `AudioLoader.load_stereo_44k1(audio_sha256)` (works symmetrically under `--audio-mode webdataset` on Colab AND `--audio-mode local_ref` on Windows; NEVER reusing legacy mono-duplicated `DemucsStemSeparator.separate_file()`!), calls shared **`separate_stereo_44k1_to_4stems_48k(stereo_44k1, target_len_48k=target_len_48k, device=device, torch_home=torch_home, offload_to_cpu=False)`** (with one outer `try/finally` CPU offload + conditional `empty_cache()` after the batch loop; automatically redirecting `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, and `huggingface_hub.constants` for `demucs==4.1.0`!), encodes each of the 4 locked `STEM_ORDER[1:]` stems via `ffmpeg -nostdin -vn -v error -f f32le -ar 48000 -ac 1 -i pipe:0 -c:a libopus -b:a <bitrate> -application audio -f ogg pipe:1` (default `--bitrate 64k`, `codec = f"opus_{bitrate}_mono_48k"`, `~5.5 MB`/song), commits all 4 stems atomically into the same shard (`demucs_shard_0000.tar`, member `<audio_sha256>.<stem_name>.opus`), and atomically flushes **`demucs_index.parquet`** (composite PK `(audio_sha256, stem_name)`) **after every finalized shard** (on resume, retains only existing index rows where all 4 stems of `audio_sha256` exist in a valid shard on disk, pruning any partial `< 4`-stem rows before re-packing!). Full-corpus Demucs runs strictly on Colab/Drive (`--audio-mode webdataset --allow-full-corpus`) ONLY if `D1` wins Ablation 2.
   - **Full-System `E:` Drive Disk Budget (`39.3 GB` free; `C:` `< 2 GB` free — ZERO writes to `C:`)**:
     | Artifact on `E:\liquid_mania_v4\` | Estimated Size | Lifecycle / Budget Rule |
     | :--- | :--- | :--- |
     | `canonical/` (Parquet + optional `extra_blobs/` + `_tmp/`) | `~0.23 GB` measured (`< 2.0 GB` budget) | Persistent local reference store (`extra_blobs/` created only if surviving exports audio is absent from `lazer`; `mma_batch` `<= 1,000` charts/batch, cleaned in `try/finally`) |
     | `tmp/` (`uv-cache`, `pytest`, `studio <= 4 GB`) + `cache/` (`torch`, `critic_salience ~2 GB`) + `checkpoints/` + `v3_baselines/` | `~6.0 – 8.0 GB` | Shared workspace overhead across Waves 1–4 |
     | `webdataset/` (deduplicated canonical-rate mix @ `112 kbps` stereo Opus) | `21.87 GB` measured (`44` shards, `9,478` songs) | Single upload to Drive powers BOTH `D0` training AND Colab stereo `D1` Demucs |
     | `webdataset_demucs_2k/` (`2,000 train + ~500 val` RC @ `64 kbps` mono 4-stem) | `0 GB` local (`~13–14 GB` on Colab/Drive) | Recommended on Colab GPU via `--audio-mode webdataset`; local optional only after pruning `webdataset/` |
     | **Peak Concurrent Local Footprint on `E:` (Colab Demucs workflow)** | **`~21 – 27.5 GB`** | Safely inside `39.3 GB` free (`>= 11.8 GB` headroom); zero local 5h Demucs burn; `FLAC` archival cut (YAGNI) |

### 3.2 Canonical Parquet Schemas & Shared Vocabularies (`src/liquid_mania/v4/dataset/schema.py`)

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

# Single Source of Truth consumed verbatim by eval-and-grpo, liquid-v4-model, and studio-inference:
DAN_TIERS: tuple[str, ...] = (
    "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th",
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "tachyon",
)

STYLE_TAGS: tuple[str, ...] = (
    "tech", "stream", "jumpstream", "handstream", "chordjack",
    "speed", "stamina", "broken", "minijack", "polystream", "pitch_relevant",
)

STEM_ORDER: tuple[str, ...] = ("mix", "drums", "bass", "vocals", "other")

# Single Source of Truth for tier priority across intra-Realm dedup, Step-3 rate collapse, and ablation_subset_2k:
SOURCE_TIER_PRIORITY: tuple[str, ...] = (
    "dan_single", "tech_pack", "tournament",
    "ranked", "loved", "approved", "qualified", "graveyard", "unsubmitted",
)

SPLITS: tuple[str, ...] = ("train", "val", "benchmark_holdout")
CHART_MODES_V4: tuple[str, ...] = ("PURE_RC", "DECO_LN", "HYBRID", "FULL_LN")
# Plus 8 PyArrow schema factory helpers (*_pa_schema) and SourceTier/SplitName/ChartModeV4 Literal aliases.

# 1. songs.parquet (sole owner of local audio path; keyed 1:1 by audio_sha256):
@dataclass(frozen=True)
class CanonicalSongMeta:
    audio_sha256: str              # lowercase hex SHA-256 of raw audio bytes (primary key)
    source_root: Literal["lazer", "extra_blobs"]
    local_blob_relpath: str        # normalized POSIX "/" path: "files/a/ab/<sha256>" or "extra_blobs/a/ab/<sha256>"
    duration_sec: float            # exact verified 48 kHz decoded duration (bounded streamed ffmpeg; corrupt audio quarantined!)

# 2. charts.parquet (100% Colab-portable — zero local file paths; non-canonical rate clones collapsed in Step 1!
#    Sole authoritative chart_mode & DECO_LN heuristics live in sidecar_v4.parquet; Consumer Eligibility Contract: webdataset consumers filter is_vibro_spam == False):
@dataclass(frozen=True)
class CanonicalChartMeta:
    chart_id: str                  # SHA-256 of raw .osu file bytes (1:1 with LazerIndex osu_hash)
    audio_sha256: str              # FK -> songs.parquet (only songs referenced by >=1 retained chart exist in songs.parquet)
    cluster_id: str                # deterministic transitive dedup cluster ID = min(chart_id) in cluster
    pattern_fp: str                # rate- & mirror-invariant 4K row-byte SHA-256 fingerprint ("" when n_rows < 24)
    split: Literal["train", "val", "benchmark_holdout"]
    source_tier: Literal[
        "dan_single", "tech_pack", "tournament",
        "ranked", "loved", "approved", "qualified", "graveyard", "unsubmitted"
    ]
    keycount: int                  # uint8 == 4
    duration_sec: float            # float64 verified audio duration from songs.parquet
    note_count: int                # int32
    grouped_rows_1ms: int          # int32: anchor-grouped <=1.0 ms chord-row count over start_time_ms >= 0.0 (used by Step 2, pack_webdataset & Wave-3 N_hard_max=8000!)
    ln_ratio: float                # float32: ln_notes / max(1, note_count)
    overall_difficulty: float      # float32: [Difficulty] OverallDifficulty (default 8.0)
    hp_drain_rate: float           # float32: [Difficulty] HPDrainRate (default 8.0)
    preview_time_ms: int           # int32: [General] PreviewTime (default -1)
    audio_filename: str            # [General] AudioFilename
    general_sample_set: str        # [General] SampleSet ("Normal"|"Soft"|"Drum", default "Normal")
    has_nontrivial_hitsounds: bool # Chord-row (<=1.0 ms): >=2 distinct (hs_mask_3bit, vol_5bin) AND non-modal frac >= 0.05
    title: str                     # precedence: .osu [Metadata] primary, LazerIndex fallback
    title_unicode: str
    artist: str
    artist_unicode: str
    creator: str
    version: str
    beatmap_id: int | None         # nullable int64: positive int from .osu [Metadata] / LazerIndex; GUID / <=0 / empty -> None
    beatmapset_id: int | None      # nullable int64
    source_origin: Literal["lazer", "exports_osz"]

# 3. Split-partitioned events: events_train.parquet, events_val.parquet, events_benchmark_holdout.parquet
#    Sorted by (chart_id, start_time_ms, lane, end_time_ms), ZSTD, row_group_size=131_072:
#   chart_id:       string
#   start_time_ms:  float64        # exact unrounded .osu float timestamp (negative preserved verbatim!)
#   end_time_ms:    float64        # == start_time_ms for Rice; > start_time_ms for LN (overlapping LNs preserved!)
#   lane:           uint8          # 0..3 = clamp(floor(x * 4 / 512), 0, 3)
#   is_ln:          bool
#   hitsound:       uint8          # raw .osu bitmask clamped 0..255 (bit 0=1 normal, 2=whistle, 4=finish, 8=clap)
#   normal_set:     uint8          # 1..3 resolved via active TimingPoint -> [General] SampleSet (1=Normal, 2=Soft, 3=Drum)
#   addition_set:   uint8          # 1..3 resolved (when 0 on note, inherits resolved normal_set)
#   sample_index:   uint16         # clamped 0..65535; resolved from active TimingPoint when note sample_index == 0
#   volume:         uint8          # 0..100 (resolved from active TimingPoint when note volume == 0; muted 0 preserved)
#   filename:       string | None  # exact custom keysound filename when present, else None

# 4. timing_points.parquet (BOTH red & green lines preserved; sorted by (chart_id, tp_order), ZSTD):
#   chart_id:       string
#   tp_order:       uint32         # 0-based file order preserving simultaneous red+green precedence across Parquet!
#   time_ms:        float64
#   beat_length_ms: float64        # >0 for uninherited red line; <0 for inherited green SV line
#   meter:          uint8          # <=0 -> 4 clamped 1..255 when uninherited; 0..255 when inherited
#   sample_set:     uint8          # clamped 0..3
#   sample_index:   uint16         # clamped 0..65535
#   volume:         uint8          # clamped 0..100
#   uninherited:    bool
#   effects:        uint8          # clamped 0..255 (bit 0 = kiai, bit 3 = omit first barline)

# 5. audio_index.parquet (PK: audio_sha256; flushed atomically after every finalized shard):
#   audio_sha256: string, shard_name: string, offset_bytes: int64 (TarInfo.offset_data),
#   size_bytes: int64, codec: string (e.g. "opus_112k_stereo_48k")
#
# 6. demucs_index.parquet (Composite PK: (audio_sha256, stem_name); flushed atomically after every shard):
#   audio_sha256: string, stem_name: string ("drums"|"bass"|"vocals"|"other"),
#   shard_name: string, offset_bytes: int64 (TarInfo.offset_data),
#   size_bytes: int64, codec: string (e.g. "opus_64k_mono_48k")

# 7. ablation_subset_2k.parquet (STRICTLY 1 primary chart per unique cluster_id / audio_sha256, 2,000 rows max):
#   chart_id: string, audio_sha256: string, cluster_id: string,
#   source_tier: string, primary_stratum: string
```

### 3.3 Lossless `.osu` v14 Data Contract, Parser & Serializer (`osu_lossless.py`)

```python
@dataclass(frozen=True, slots=True)
class LosslessNote:
    start_time_ms: float
    end_time_ms: float
    lane: int                      # 0..3
    is_ln: bool
    hitsound: int                  # 0..255
    normal_set: int                # 1..3 (resolved: 1=Normal, 2=Soft, 3=Drum)
    addition_set: int              # 1..3 (resolved)
    sample_index: int              # 0..65535 (resolved)
    volume: int                    # 0..100 (resolved)
    filename: str | None = None

@dataclass(frozen=True, slots=True)
class LosslessTimingPoint:
    tp_order: int
    time_ms: float
    beat_length_ms: float
    meter: int                     # 1..255 when uninherited (<=0 -> 4); 0..255 when inherited
    sample_set: int                # 0..3
    sample_index: int              # 0..65535
    volume: int                    # 0..100
    uninherited: bool
    effects: int                   # 0..255

@dataclass(frozen=True)
class LosslessOsuChart:
    title: str
    title_unicode: str
    artist: str
    artist_unicode: str
    creator: str
    version: str
    tags: str                      # [Metadata] Tags (required for AI quarantine!)
    beatmap_id: int | None
    beatmapset_id: int | None
    audio_filename: str
    preview_time_ms: int
    general_sample_set: str        # "Normal"|"Soft"|"Drum"
    overall_difficulty: float
    hp_drain_rate: float
    keycount: int                  # == 4
    timing_points: tuple[LosslessTimingPoint, ...]
    notes: tuple[LosslessNote, ...]

class OsuParseError(ValueError):
    """Raised on non-4K, non-Mania, or malformed .osu files with structured `reason: str`."""
    reason: str

def parse_osu_lossless(raw_bytes: bytes, *, stats: dict[str, int] | None = None) -> LosslessOsuChart: ...
def serialize_osu_lossless(chart: LosslessOsuChart, *, include_green_sv: bool = True) -> str: ...
def compute_has_nontrivial_hitsounds(notes: Sequence[LosslessNote]) -> bool: ...  # Reused verbatim by Wave-4 studio-inference!
def compute_grouped_rows_1ms(notes: Sequence[LosslessNote]) -> int: ...  # Shared 1 ms anchor-grouped chord-row count (start_time_ms >= 0.0)
def sanitize_notes_for_sunny(notes: Sequence[tuple[float, float, int, bool]]) -> list[tuple[int, int, int, bool]]: ...  # Pure torch-free shared helper for Wave-1 build_sidecar & Wave-2 EvalChart.to_sunny_notes!
```
- **Edge-Case & Inheritance Rules**:
  - Encoding fallback: `utf-8-sig` → `cp932` → `gb18030` → `latin-1`. Reject non-Mania (`Mode != 3`) or `CircleSize != 4` (parsed via float string `int(round(float(val)))` for `"4.0"`, likewise `PreviewTime` for `"12345.0"`) or malformed `[TimingPoints]`/`[HitObjects]` lines (non-numeric/non-finite numeric fields, `< 2` `[TimingPoints]` columns, `< 5` Rice `[HitObjects]` columns, or `< 6` / truncated Mania LN `endTime`) by raising `OsuParseError(reason=...)`. Valid legacy `.osu` v3–v9 formats with fewer trailing columns default cleanly: `[TimingPoints]` missing trailing columns default to `meter=4, sample_set=0, sample_index=0, volume=100, uninherited=(beat_length_ms > 0), effects=0`; Rice `[HitObjects]` missing col 5 defaults to `hitSample="0:0:0:0:"`; Mania LN (`type & 128`) missing trailing `hitSample` sub-fields after `endTime:` defaults missing fields to `0` / `None`. Missing optional string metadata (`Title`, `TitleUnicode`, `Artist`, `ArtistUnicode`, `Creator`, `Version`, `Tags`, `AudioFilename`) defaults strictly to `""` (NOT `"Unknown"`, enabling `LazerIndex` fallback); `PreviewTime=-1`, `OverallDifficulty`/`HPDrainRate=8.0`, `SampleSet` case-insensitive mapping `{"normal": 1, "soft": 2, "drum": 3}` (fallback `"Normal"`/`1` for `"None"`/`"All"`/empty); `None` IDs serialize as `BeatmapID:0` / `BeatmapSetID:-1`.
  - Lane mapping: `lane = max(0, min(3, math.floor(x * 4.0 / 512.0)))`. Degenerate Mania holds with `end_time_ms <= start_time_ms` are repaired to Rice (`is_ln=False, end_time_ms=start_time_ms`); when optional `stats` dict is passed to `parse_osu_lossless(raw_bytes, stats=stats)`, increments `stats["repaired_degenerate_lns"]` (summed into `build_report.json["repaired_degenerate_lns"]`, keeping `LosslessOsuChart` cleanly round-trip equal!). Negative `start_time_ms` and overlapping same-lane LNs are preserved verbatim.
  - Active TimingPoint lookup preserves file order via `(time_ms, tp_order)` (last matching line with `tp.time_ms <= note.start_time_ms` wins); notes occurring before the earliest TimingPoint in `(time_ms, tp_order)` order inherit that earliest TimingPoint (fallback `sample_set=general_sample_set, sample_index=0, volume=100`).
  - `serialize_osu_lossless` preserves `tp_order` for `[TimingPoints]` and `(start_time_ms, lane, end_time_ms)` for `[HitObjects]`, formats `float64` timestamps as `:.6f` (stripping trailing zeros, preserving `±1e-6 ms` precision at `360,000 ms`) and `beat_length_ms` as `:.9f` (stripping trailing zeros so repeating-decimal BPMs like `180 BPM` incur zero full-song drift!), writes canonical 4K `x = int((lane + 0.5) * 128)`, and writes explicit resolved `normal_set:addition_set:sample_index:volume:filename` (`volume == 0` muted notes round-trip cleanly when their active TP has `volume == 0` under `include_green_sv=True`; when `include_green_sv=False` in v4 export, muted `0` maps to `1` so osu! does not override it with TP volume).
- **`compute_has_nontrivial_hitsounds(notes)` & `sanitize_notes_for_sunny(notes)`**:
  - `compute_has_nontrivial_hitsounds`: Anchor-group sorted notes into chord rows (`note.start_time_ms - row_anchor_t <= 1.0 ms`); per row compute `hs_mask_3bit = bitwise_or((note.hitsound >> 1) & 0x7)` and `vol_5bin = 0 if max_vol == 0 else min(4, (max_vol - 1) // 20)`. Return `True` iff `len(distinct_pairs) >= 2` AND non-modal fraction `1.0 - max_pair_count / total_rows >= 0.05`.
  - `sanitize_notes_for_sunny`: Pure `torch`-free helper taking `(start_ms, end_ms, lane, is_ln)` rows: drops `start_ms < 0.0`, rounds timestamps to integer ms (`s = int(round(start_ms))`, `e = int(round(end_ms)) if is_ln else s`), sorts by `(s, lane, e)`, trims overlapping same-lane LNs via `prev_end = min(prev_end, next_start - 1)`, and converts to Rice (`is_ln = False, e = s`) whenever `e <= s` — guaranteeing 100% bit-identical `sunny_sr` across Wave-1 `build_sidecar.py` and Wave-2 `EvalChart.to_sunny_notes()`!

### 3.4 Independent Audio-Free Sidecar Table (`sidecar_v4.parquet`)

Strictly **audio-free (`~15–20 min` on CPU; streams `events_*.parquet` and predicate-pushdown `timing_points.parquet` in `<= 1,000`-chart batches—passing only valid uninherited redlines to workers—keeping per-worker data-buffer overhead `< 500 MB`, `~2.0–2.5 GB` total pool RSS across 4 Windows `spawn` workers loading `protocol/__init__.py` → `torch`!)** and recomputable anytime without rebuilding `canonical/` (CLI flags include `--mma-bridge`, `--mma-workers` defaulting to `min(8, max(2, workers * 2))`, and `--batch-size`):
- **Schema (`sidecar_v4.parquet`, joined 1:1 on `chart_id: string`)**:
  - `chart_id: string`
  - `sunny_sr: float32` & `sunny_sr_rates: list<float32>` (6 anchors `[0.88, 0.94, 1.00, 1.06, 1.12, 1.18]`): sanitizes notes via shared `osu_lossless.sanitize_notes_for_sunny(...)` → `ManiaNote`, then computes **`analyze_sunny_rebirth(notes, keycount=4, od=8.0, speed_rate=r, with_interlude=False).star_rating`** across ALL 6 rates in `ProcessPoolExecutor(max_workers=4)` (pinned **`od=8.0`** guarantees 100% OD & rounding parity with Wave-2 `eval-and-grpo` & Wave-4 `studio-inference`!).
  - `dan_tier: string | None`: `tools/mma_bridge/analyze_batch.mjs` emits continuous floats (`0.6`, `10.4`, `10.6`, `17.6`); discretize via **half-up integer rounding** `tier_int = int(math.floor(rc_dan_numeric + 0.5))` before bucketing: `< 1` → `None`, `1..10` → `"1st".."10th"`, `11..17` → `"alpha".."eta"`, `>= 18` (`theta`/`iota`/`kappa`) → `"tachyon"`. **Strict Dan-Title Override (gated strictly to `source_tier == "dan_single"`, skipped when `has_rate_tag and abs(rate - 1.0) > 0.02`, NEVER calling `parse_dual_dan_label` on titles!)**: construct tier alternations dynamically from `schema.DAN_TIERS`; run **priority-outer matching** — Pass 1 searches high-priority patterns (Greek/Tachyon `alpha..eta|tachyon` and explicit `<ordinal> dan` / `reform ~ [extra] <ordinal>`) across `version` then `title`, and ONLY if Pass 1 finds no match does Pass 2 search bare ordinals across `version` then `title`, excluding track-slot nouns via negative lookahead `(?!(?:\s*(?:song|track|map|stage|part|section|chart|mix|ver|edition)))` (so `"Dan ~ REFORM ~ Gamma [1st Song - Fastest Crash]"` labels `"gamma"`, NOT `"1st"`, and bare years `"2025"` never match!), taking **strict precedence over MMA** even when MMA emits `ok: false` or `None`.
  - `is_vibro_spam: bool`: 4-layer `detect_vibro_4layer` using `tools/mma_bridge/analyze_batch.mjs --mma-dir <dir> --input-jsonl <in> --output-jsonl <out> --workers <workers>` (mapping `osu_hash = chart_id`) on temporary `.osu` batches (`<= 1,000` charts/batch inside `<canonical_dir>/_tmp/mma_batch/`, proportional timeout **`max(15.0, min(180.0, 15.0 + 0.35 * len(batch)))` s** with binary-split fallback down to single-chart isolation on **both non-zero exit AND `subprocess.TimeoutExpired`**, cleaned in `try/finally`). **MMA Error Safety**: always invoke `detect_vibro_4layer(title=..., version=..., mma_metrics=mma_rec if ok else None, notes=...)` even when MMA emits `ok: false` (so pure-Python Layers 3–4 catch MMA-crashing vibro walls!), treat `ok: false` or `etterna_8d: null` / missing dicts safely as `0.0` for MMA-derived tags (and `dan_tier=None` unless Dan-Title Override matches), and write `<canonical_dir>/sidecar_report.json` (`{total_charts, mma_ok_count, mma_error_count, mma_etterna_null_count, vibro_spam_count, counts_by_chart_mode, counts_by_dan_tier, counts_by_tag, ablation_subset_count, stub_frac_histogram}`, where `stub_frac_histogram` is a `dict[str, int]` bin-label histogram over `ln_ratio > 0` charts with edges `[0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.01]`).
  - `ln_median_beats: float32`, `ln_stub_frac_095: float32`, & `chart_mode_v4: Literal["PURE_RC", "DECO_LN", "HYBRID", "FULL_LN"]`: computed cleanly in Step 2 (keeping Step-1 `charts.parquet` heuristic-free!) via one internal **`_RedlineGrid`** helper shared with `dominant_bpm` and `"polystream"` below (filters uninherited redlines by `isfinite(time_ms) and isfinite(bl) and bl >= 30.0` [`0.0 < 60000.0 / bl <= 2000.0 BPM`], stably sorted by `(time_ms, tp_order)`, last-wins on duplicate `time_ms`, backward `bl_0` extrapolation for `t < t_0` — matching `BeatGrid.from_timing_points` identically!). For all LN notes (`is_ln == True`), let `dur_beats = grid.ms_to_beat(end_time_ms) - grid.ms_to_beat(start_time_ms)`: **`ln_median_beats = median(dur_beats)`** and **`ln_stub_frac_095 = sum(dur_beats < 0.95) / ln_count`** (both `0.0` `float32` when `ln_count == 0`, retained as diagnostic metadata). `chart_mode_v4` is the **sole authoritative chart mode column**: **`PURE_RC`** (`ln_ratio == 0.0`), **`DECO_LN`** (`0.0 < ln_ratio <= 0.10`, rescuing real human RC charts with occasional 0.5-beat decorative holds rather than misclassifying them into `HYBRID` — Wave-3 SFT enforces `>= 1.0 beat` clean sustains at training time), **`FULL_LN`** (`ln_ratio >= 0.45`), and **`HYBRID`** (`0.10 < ln_ratio < 0.45`).
  - `tags: list<string>`: exact deterministic derivation of all **10 audio-free `STYLE_TAGS`** from verified `analyze_batch.mjs` keys (`core_6d`, `subtype_20d`, `etterna_8d`, defaulting missing/`None` dicts or keys to `0.0`) and pure note geometry (zero `annotate_chart_2s_v3` dependency!):
    - `"stream"`: `core_6d["Stream"] >= 0.25`
    - `"jumpstream"`: `subtype_20d["Jumpstream"] >= 0.25`
    - `"handstream"`: `subtype_20d["Handstream"] >= 0.25`
    - `"chordjack"`: `subtype_20d["Chordjacks"] >= 0.25`
    - `"minijack"`: `subtype_20d["Minijacks"] >= 0.15`
    - `"tech"`: `source_tier == "tech_pack"` OR `etterna_8d["Technical"] >= 18.0`
    - `"speed"`: `etterna_8d["Stream"] >= 22.0` AND `dominant_bpm >= 190.0` (`dominant_bpm` adapted from `protocol/events.py:43` over the shared `_RedlineGrid`: intersect each active interval `[tp_i, tp_{i+1})` [extending `tp_0` to `-inf`, `tp_{-1}` to `+inf`] with the active note span `[max(0.0, first_note_ms), min(duration_sec * 1000.0, last_note_ms)]`, take duration-weighted mode BPM rounded to `0.01 BPM`, falling back to `60000.0 / redlines[0].beat_length_ms` if overlap sum is `0`)
    - `"stamina"`: `etterna_8d["Stamina"] >= 20.0` AND `duration_sec >= 120.0`
    - `"broken"`: `core_6d["Coordination"] >= 0.25` AND (`subtype_20d["Jumpstream"] + subtype_20d["Handstream"] < 0.30`)
    - `"polystream"`: `core_6d["Chordstream"] >= 0.25` AND non-duple beat-row fraction `>= 0.10` (anchor-grouped rows `<= 1.0 ms`, `frac = grid.ms_to_beat(t) % 1.0` via shared `_RedlineGrid`, `tol_beats = min(0.015, 6.0 / beat_length_ms)`; a row is non-duple iff `min_dist(frac, {k/8 for k in 0..8}) > tol_beats`, `d_non_duple = min_dist(frac, {k/d for d in (3,5,6,7,12) for k in 1..d-1}) <= tol_beats`, and against `{k/16}` closer-grid assignment holds: `d_non_duple < d_duple_16` AND `d_duple_16 > min(0.008, tol_beats)`)
- **Wave-2 Audio Enrichment Consumer (`audio_sidecar_v4.parquet`)**: Produced explicitly by Wave-2 **`src/liquid_mania/v4/eval/build_audio_sidecar.py`** (defined in `SPEC-eval-and-grpo.md §5`, reusing cached `AudioSalience` + `AudioSSMResult` with zero duplicate decode!). Wave-3 dataset loader merges `audio_sidecar_v4.parquet` (`chart_id`, `pr_corr`, `is_pitch_relevant`) when present to append `"pitch_relevant"` to `tags` and populate `PR_POLARITY` (**`pr_pol:pos` / `pr_pol:neg`**, 1 token never dropped per `SPEC-liquid-v4-model.md:92` — zero `pr_pol:unk`!; if `audio_sidecar_v4.parquet` is absent, `"pitch_relevant"` simply remains omitted from `tags` and empty `tags` fall back to `style:unk`).
- **`ablation_subset_2k.parquet` Construction (`build_sidecar.py --ablation-subset-size 2000 --seed 42`)**:
  - Eligibility: `split == "train"`, `chart_mode_v4 in {"PURE_RC", "DECO_LN"}`, `is_vibro_spam == False`, `grouped_rows_1ms <= 8000` (read directly from `charts.parquet`!), and on real corpora (`len >= 20`) strictly **`3.0 <= sunny_sr <= 9.5` (`3★ ~ Theta-`)** with **`dan_tier != "tachyon"`** (excluding sub-3★ beginners and >9.5★ meme/tachyon outliers!).
  - **Fixed Cardinality & Deterministic Stratification**: Strictly **1 primary chart per unique `cluster_id` / `audio_sha256`** (`min(ablation_subset_size, num_eligible_clusters)` rows; emits a 0-row Parquet with exact schema if 0 clusters are eligible; intra-cluster tie-break: `schema.SOURCE_TIER_PRIORITY` → highest `sunny_sr` → lexicographic `chart_id`). Primary style precedence: `tech > chordjack > handstream > jumpstream > stream > other`; `SOURCE_TIER_GROUP` keeps `dan_single`/`tech_pack`/`tournament` distinct, maps `ranked/loved/approved/qualified → "ranked_loved"`, and `graveyard/unsubmitted → "unranked"`; `primary_stratum = f"{source_tier_group}:{primary_style}"`, stratified proportionally via largest-remainder quota allocation (iterating `primary_stratum` lexicographically, sorting eligible cluster reps by `chart_id`, sampling `quota` with a single `random.Random(seed)` instance).

### 3.5 Curation, AI Quarantine & Leak-Proof Split Policy (`build_canonical.py` + `dedup.py`)

- **AI-Chart Quarantine (Post-`.osu`-Parse so `[Metadata] Tags` Is Checked)**: Reject any chart where `creator`, `tags`, `version`, or `.osz` filename matches `(?i)(mapperatorinator|liquid[-_ ]mania|\(ai\)|\bai[-_ ]generated\b)`, OR `title`/`title_unicode` matches unambiguous tool tokens `(?i)(mapperatorinator|liquid[-_ ]mania|\bai[-_ ]generated\b)` (keeping `\(ai\)` excluded from `title`), OR (`creator.strip().lower() == "ai"` AND (`"ai"` in lowercase tag tokens OR `source_origin == "exports_osz"`)) — catches all verified Mapperatorinator/v3 AI maps without false-flagging legitimate `"Ai"` (愛) mappers!
- **Exports Hygiene, `LazerIndex.exe` Invocation & Post-Validation Intra-Realm Dedup**: `--lazer-dir` and `--exports-dir` are individually optional (at least one required; optional tuning flags `--val-ratio` and `--probe-workers`). Ephemeral scratch (Realm copy, `catalog_4k.json`, `.osz` audio probes) runs inside a run-scoped subdirectory of `--scratch-dir` (so caller-owned shared temp folders are never deleted, defaulting to `<out_dir>/_tmp` or sibling `<out_dir>.dryrun_tmp` under `--dry-run`), always cleaned (including Realm `.realm.lock`/`.realm.management` sidecars) in `try/finally`. When `--lazer-dir` is given, pre-flight read-open test `client.realm`, fail fast if `--lazer-index-bin` is absent, invoke `LazerIndex.exe --lazer-dir <dir> --out-json <scratch_dir>/catalog_4k.json --keycount 4 --temp-dir <scratch_dir>`, and parse `>= 200` catalog `.osu` files in parallel via `ProcessPoolExecutor`. Scan `exports\*.osz` ONLY; enforce Zip Slip path checks (`skip_reasons["zip_slip"]`), streamed `<= 200 MB` per-member cap (`skip_reasons["member_too_large"]`), **`<= 2 GB` (`2,048 MB` compressed on disk AND cumulative streamed uncompressed bytes)** total-archive cap / `BadZipFile` / `zlib.error` / `EOFError` (rolling back the entire rejected archive → `skip_reasons["archive_invalid"]`), Pass 2 bounded `ZipInfo.header_offset` + `sha256 == chart_id` re-read verification, and case-insensitive/slash-normalized `AudioFilename` lookup. **Post-Validation Dedup**: deduplicate ALL surviving valid candidates by `chart_id = sha256(raw_osu_bytes)`.
- **Bounded Streamed `ffmpeg` Audio Verification & Marathon Policy (Zero VBR Lies, Zero `C:\pagefile.sys` Spills)**: Verify EVERY unique candidate audio blob via parallel `ThreadPoolExecutor(max_workers=8)` running bounded streamed `ffmpeg -nostdin -vn -v error -i <path> -ac 1 -ar 48000 -f f32le -t 361.5 -` (counting stdout bytes in `64 KB` chunks, `timeout=30.0 s` → exact decoded `48 kHz` `duration_sec`, `~64 KB` RAM/thread, quarantining any non-zero exit / empty stream / corrupt mid-stream frame / `< 30.0 s` / `> 360.0 s` blob in Step 1 so `pack_webdataset` never hits VBR-header lies!). Retain `30.0 <= duration_sec <= 360.0`, `note_count >= 50`, `keycount == 4`, and **`>= 1` valid uninherited redline satisfying `isfinite(time_ms) and isfinite(bl) and bl >= 30.0`** (`0.0 < 60000.0 / bl <= 2000.0 BPM`, aligned with `BeatGrid.from_timing_points`, while still preserving all raw timing points verbatim in `timing_points.parquet`!). Exclude ONLY true marathons (`duration_sec > 360.0` OR `(title + " " + version + " " + archive_name)` matching `(?i)\b(4[- ]?song|full\s+course|dan\s+course)\b` when `duration_sec > 300.0`) — preserving all 370 single-song `<= 360 s` `Dan ~ REFORM ~ ... (Marathon)` charts!
- **`source_tier` Deterministic Precedence** (over `title + " " + version + " " + archive_name.replace("_", " ")`; `tournament` also includes `creator`):
  1. `dan_single`: regex built dynamically from `schema.DAN_TIERS` matching `(?i)(\bdan\s*[~:-]?\s*reform\b|\bextra\s*dan\b|\b(1st|...|10th)\s*dan\b|\b(alpha|...|tachyon)\s+(dan|training|practice)\b)`
  2. `tech_pack`: matches `(?i)(\btech\s*map\b|\btechnical\s+complexes\b|\btech\s+pack\b|\bburst\s+tech\b|\bjack\s+complexes\b)`
  3. `tournament`: vendored `detect_tournament_trait(title, version, creator)` + normalized `archive_name`
  4. Realm status (`ranked`, `loved`, `approved`, `qualified`, `graveyard`; `wip`/`pending`/`locally_modified`/`unknown_*` and untagged `exports_osz` → `unsubmitted`).
- **Two-Pass Streaming Build, Leak-Proof Clustering, Step-1 Rate-Clone Collapse & `configs/v4/benchmark_holdout.yaml`**:
  - **Two-Pass Streaming RAM Cap (`< 500 MB` host RAM)**: Pass 1 parses `.osu` strictly to extract lightweight metadata/fingerprints (~1 KB/chart) + source locator and immediately drops `notes`/`timing_points`; Pass 2 re-parses only surviving charts in **globally sorted `chart_id` order** across 3 open `events_{split}.parquet` writers + 1 `timing_points.parquet` writer incrementally via `pyarrow.parquet.ParquetWriter` (`131,072`-row groups; preserves exact global `(chart_id, tp_order)` sort on `timing_points.parquet` AND `(chart_id, start_time_ms, lane, end_time_ms)` sort on each `events_{split}.parquet`; emits 0-row schema-valid Parquet when any split has 0 charts).
  - Execute dedup & split in strict 4-step order:
    1. **Pre-Clustered Transitive Clustering & Holdout Marking (`v4/dataset/dedup.py`)**: Anchor-group note rows at `<= 3.0 ms` for `pattern_fp` (`""` when `n_rows < 24`) and `pattern_mid80_fp` (`""` when `n_rows < 100`). **Skip empty `""` values everywhere!** Cluster via one shared deterministic helper:
       - *Stage A (Exact Equivalence Pre-Union)*: Union exact `audio_sha256` and exact non-empty `pattern_fp` into equivalence pre-clusters (so `N` rate clones of a chart count as `1` pre-cluster!).
       - *Stage B (`pattern_mid80_fp`)*: Union non-empty `pattern_mid80_fp` pairs satisfying `min(na, nb) >= 80` AND `abs(na - nb) <= max(10, int(0.05 * min(na, nb)))` where `na, nb` are each chart's `note_count` (matching `rate_dedup.py:312`).
       - *Stage C (`pattern_anchors` Unconditional Cap)*: Count distinct Stage-A pre-clusters per anchor; **unconditionally skip** any anchor bucket with `> 12` distinct pre-clusters (never unioning generic stream anchors across unrelated rate-tagged songs!), and union pre-cluster pairs sharing `>= 2` surviving anchors.
       - *Stage D (Dual ASCII + Unicode Title Keys)*: Index both normalized `(artist, title)` and `(artist_unicode, title_unicode)` (dropping legacy `("", title)` empty-artist fallback and skipping `Various Artists`/pack titles); enforce one unambiguous cap **`<= 16` distinct Stage-A pre-clusters** (invariant across Step 3!), lifting the cap for the **entire bucket** ONLY when a non-empty, non-generic bucket contains `>= 1` direct `benchmark_holdout.yaml`-matched chart (bounded by `max_holdout_fraction <= 0.05`!).
       Assign provisional `cluster_id = min(chart_id)` per cluster; any cluster with `>= 1` chart matching `benchmark_holdout.yaml` gets `split = "benchmark_holdout"`.
    2. **3-Way Split**: Sort remaining `K` non-holdout clusters by `cluster_id` before `rng.shuffle` (`--seed 42`); set `n_val = max(1, int(round(K * 0.05))) if K >= 2 else 0` and assign `shuffled[:n_val]` → `val`, `shuffled[n_val:]` → `train`.
    3. **Step-1 Non-Canonical Rate-Clone Collapse (`[0.50, 2.00]` Wide Rate Regex) & Post-Step-3 Zero-Leak Audit**: Widen vendored `extract_rate_factor`, `_RATE_STRIP_RE`, AND `_RATE_PAREN_BARE_RE` from legacy `[0.60, 1.65]` to **`[0.50, 2.00]`** (`0[.,][5-9]\d?|1[.,]\d\d?|2[.,]0\d?` and `(?:[5-9]\d|1\d\d|200)%`, matching dot & comma decimals and catching all 69 real `1.7x–2.0x` Dan/pack clones in `F:\osufile`!). Within each `(cluster_id, pattern_fp)` sub-cluster (treating ONLY `pattern_fp == ""` charts and size-1 solo rate-tagged clusters as uncollapsible singletons): if `>= 1` member is explicitly pinned by `benchmark_holdout.yaml`'s `chart_id` or `audio_sha256`, **retain all explicitly pinned members and drop all unpinned rate-clone siblings**; otherwise elect **exactly 1** canonical-rate representative sorted by `(int(not is_direct_holdout_match), round(abs(rate - 1.0), 3), int(has_rate_tag), SOURCE_TIER_PRIORITY.index(source_tier), int(source_origin != "lazer"), beatmap_id is None, chart_id)` and drop redundant rate-mod/duplicate clones (`4,481` dropped on real corpus, `12,763` surviving canonical charts). **Recompute post-Step-3 Stage A–D connected components on `surviving`** (unifying any Stage-C/D bucket that shrank across the `12/16` cap after cross-pack rate-clone removal, with `"benchmark_holdout"` precedence and `"val"` vs `"train"` majority vote) and set `cluster_id = min(surviving chart_id)`, then verify **`zero_leak_pass` post-Step-3** (zero cross-split intersection on any clustering edge or holdout matcher; exit non-zero on failure) AND enforce BOTH `holdout_entry_match_counts >= 1` and `max_holdout_fraction <= 0.05` on surviving canonical charts!
    4. **Zero-Orphan Materialization**: Under `--dry-run`, emit `build_report.json` payload to **stdout ONLY** (zero persistent artifacts — no Parquet, no `extra_blobs/`, no `build_report.json`, `<out_dir>` untouched; ephemeral `--scratch-dir` cleaned in `try/finally`). Otherwise, stream `charts.parquet`, `events_{split}.parquet`, `timing_points.parquet`, `songs.parquet`, `extra_blobs/`, and `build_report.json` strictly for surviving charts/songs.
  - **Checked-in `configs/v4/benchmark_holdout.yaml` Schema & Dual Guards**:
    ```yaml
    schema_version: 1            # fail fast if != 1, max_holdout_fraction not in (0, 1], or any entry has all 4 matchers null/empty
    max_holdout_fraction: 0.05   # runaway-cluster guard (post-Step-3): holdout_charts / max(1, total_charts) <= 0.05
    selection_policy: "Phase 2 frozen at 35 curated songs (Fastest Crash ~ Gamma ~ pinned by chart_id + Gamma/Delta Tech, JS, HS, CJ, Stream + 4-song Mid-SR Ranked Variety Ladder), verified via --dry-run"
    entries:                     # OR across entries; within an entry, any non-null field matches:
      - id: "fastest_crash"
        title_regex: "(?i)fastest\\s*crash"    # matches title OR title_unicode
        version_regex: "(?i)fastest\\s*crash"  # matches version
        audio_sha256: null                     # optional exact sha256 or list[str]
        chart_id: null                         # optional exact chart_id or list[str]
    ```
    Record `holdout_entry_match_counts` in `build_report.json` and **fail non-zero if ANY manifest entry matches `0` surviving canonical charts** (preventing silent typo leakage into `train`; `--allow-unmatched-holdout` permitted strictly for synthetic unit tests). `build_report.json` keys: `{zero_leak_pass, raw_4k_candidates, dropped_rate_clones, retained_canonical_charts, rate_clone_samples, holdout_entry_match_counts, counts_by_split, counts_by_source_tier, skip_reasons, repaired_degenerate_lns, leak_details}`, where `rate_clone_samples` is a deterministic list of up to `50` `{kept_chart_id, dropped_chart_id, rate, cluster_id}` records and `leak_details` is `list[{edge_type, cluster_id, splits, sample_chart_ids}]` (`[]` when `zero_leak_pass == True`).

### 3.6 `AudioLoader` Public Python API (`src/liquid_mania/v4/dataset/audio_loader.py`)

```python
class AudioLoader:
    def __init__(
        self,
        *,
        mode: Literal["local_ref", "webdataset"],
        canonical_dir: Path | None = None,
        lazer_dir: Path | None = None,
        webdataset_dir: Path | None = None,
        demucs_dir: Path | None = None,
    ) -> None: ...
    # Validation: mode="local_ref" requires canonical_dir/songs.parquet and requires lazer_dir ONLY if any row has source_root=="lazer";
    # mode="webdataset" requires webdataset_dir/audio_index.parquet (canonical_dir optional; NEVER requiring songs.parquet on Colab!).
    # Stateless per-call I/O: reads each compressed Opus byte slice on demand and pipes it into `ffmpeg -nostdin -vn -v error -i pipe:0 ...`
    # (zero persistent open file descriptors -> structurally immune to Windows WinError 32, DataLoader(spawn) pickle crashes, and thread seek races!).
    # Implements no-op close() / __enter__ / __exit__ for uniform context-manager usage.

    def has_audio(self, audio_sha256: str) -> bool: ...
    def has_demucs(self, audio_sha256: str) -> bool:
        """Returns True iff demucs_dir is set and all 4 stems in STEM_ORDER[1:] exist in demucs_index.parquet."""

    def load_mono_48k(self, audio_sha256: str) -> np.ndarray:
        """Returns 1D float32 mono waveform (S,) at 48,000 Hz via canonical ffmpeg decode (downmixing stereo webdataset Opus cleanly).
        Raises KeyError if audio_sha256 is absent; raises RuntimeError on ffmpeg failure/timeout."""

    def load_stereo_44k1(self, audio_sha256: str) -> np.ndarray:
        """Returns 2D float32 stereo waveform (2, S) at 44,100 Hz under BOTH mode='local_ref' and mode='webdataset'
        (enabling Colab genuine-stereo Demucs directly from stereo webdataset/ mix shards!)."""

    def load_5ch_48k(self, audio_sha256: str) -> np.ndarray:
        """Works under BOTH mode='local_ref' and mode='webdataset' (loading mix via load_mono_48k
        and 4 stems from demucs_dir). Returns 2D float32 (5, S) in locked STEM_ORDER,
        crop/zero-pad aligned to mix length S. Raises KeyError if demucs_dir is None or lacks all 4 stems."""

    def close(self) -> None: ...

def decode_file_mono_48k(path: Path, *, timeout_sec: float = 30.0, max_duration_sec: float | None = None) -> np.ndarray: ...  # returns 1D float32 (S,)
def decode_file_stereo_44k1(path: Path, *, timeout_sec: float = 60.0, max_duration_sec: float | None = None) -> np.ndarray: ...  # returns 2D float32 (2, S) channels-first
def decode_bytes_mono_48k(data: bytes, *, timeout_sec: float = 30.0, max_duration_sec: float | None = None) -> np.ndarray: ...
def decode_bytes_stereo_44k1(data: bytes, *, timeout_sec: float = 60.0, max_duration_sec: float | None = None) -> np.ndarray: ...
def offload_htdemucs_cache(torch_home: Path | None = None) -> None: ...  # Offloads cached htdemucs model(s) to CPU + conditional CUDA empty_cache
# AudioLoader validates source_root in {"lazer","extra_blobs"}, rejects absolute/`..` index paths, and bounds tar slices to 0 < size_bytes <= 200 MB.
# Both decoders pass `-nostdin -vn` (and `-t <max_duration_sec + 0.5>` DoS cap when max_duration_sec is set,
# raising ValueError on duration overflow and RuntimeError on non-zero ffmpeg exit / empty output / timeout!).

def separate_stereo_44k1_to_4stems_48k(
    stereo_44k1: np.ndarray,           # 2D float32 (2, S_44k) genuine stereo at 44.1 kHz
    *,
    target_len_48k: int | None = None,
    device: str = "auto",              # "auto" -> "cuda" if torch.cuda.is_available() else "cpu" (safe on CPU-only .venv!)
    torch_home: Path | None = None,
    offload_to_cpu: bool = True,       # False for Colab batch runs (caller offloads once in outer try/finally)
) -> np.ndarray:
    """Single source of truth for D1 separation (reused by pack_webdataset & separate_file_5ch_48k):
    resolves torch_home (or os.environ['TORCH_HOME'], raising ValueError if unset so weights never download to C:!),
    sets TORCH_HOME, HF_HOME = torch_home/'huggingface', HF_HUB_CACHE = torch_home/'huggingface'/'hub', and
    torch.hub.set_dir(str(torch_home)) before importing demucs/huggingface_hub (and patches huggingface_hub.constants
    directly if already loaded — required by demucs==4.1.0's demucs/hf.py:get_hf_model!). Caches one htdemucs instance
    per torch_home; explicitly moves model.to(resolved_device) before running model.eval() + torch.inference_mode() +
    apply_model(model, torch.from_numpy(stereo_44k1).unsqueeze(0), shifts=0, split=True, overlap=0.25, progress=False,
    device=resolved_device)[0] under Ampere-gated CUDA autocast (bf16 if cc>=8 else fp16; fp32 on CPU) inside try/finally
    (offloading model to CPU + conditional empty_cache when offload_to_cpu=True). Reorders stems strictly by
    model.sources.index(stem_name) into STEM_ORDER[1:], downmixes via mean(axis=0), resamples 44.1 -> 48 kHz via
    scipy.signal.resample_poly(160, 147) cast to float32, and crop/zero-pads to target_len_48k (if set). Returns (4, S)."""

def separate_file_5ch_48k(
    path: Path,
    *,
    device: str = "auto",
    torch_home: Path | None = None,
    timeout_sec: float = 60.0,
    max_duration_sec: float | None = None,
) -> np.ndarray:
    """Thin file wrapper reused by Wave-4 studio-inference: decodes mix via decode_file_mono_48k and genuine stereo via
    decode_file_stereo_44k1, calls separate_stereo_44k1_to_4stems_48k(..., target_len_48k=len(mix), offload_to_cpu=True),
    and returns stacked 2D float32 (5, S) in locked STEM_ORDER."""
```

---

## 4. Commands

*(On Windows (`os.name == "nt"`), or when `--temp-dir` / `--scratch-dir` is passed, CLI entrypoints redirect `TMP`, `TEMP`, `TMPDIR`, and `tempfile.tempdir` to `<scratch_dir>` [default `<out_dir>/_tmp`, sibling `<out_dir>.dryrun_tmp` under `--dry-run`, or `<canonical_dir>/_tmp` for `build_sidecar`], avoiding slow Drive FUSE temp I/O on Colab Linux! Demucs entrypoints set `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `torch.hub.set_dir(...)`, and `huggingface_hub.constants` before loading `htdemucs`.)*

```powershell
# 0. Install Wave-1 deps via uv (.venv has no pip.exe; cache & temp strictly on E:) & idempotently stage LazerIndex.exe + MMA deps
$env:UV_CACHE_DIR = "E:\liquid_mania_v4\tmp\uv-cache"
$env:TEMP = $env:TMP = "E:\liquid_mania_v4\tmp\pip-tmp"
New-Item -ItemType Directory -Force -Path $env:UV_CACHE_DIR, $env:TEMP, "E:\liquid_mania_v4\_bin", "E:\liquid_mania_v4\_deps\osumania_map_analyser" | Out-Null
uv pip install --python C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -e ".[dev]"
# Stage companion DLLs & MMA analyzer idempotently (wildcard globs prevent nested dirs on re-run):
Copy-Item -Recurse -Force E:\liquid_mania_4k_shards\_bin\* E:\liquid_mania_v4\_bin\
Copy-Item -Recurse -Force E:\liquid_mania_4k_shards\_deps\osumania_map_analyser\* E:\liquid_mania_v4\_deps\osumania_map_analyser\

# 1. Index & build local canonical Parquet (add --dry-run to audit counts/leaks to stdout with zero persistent writes; ephemeral scratch in sibling <out_dir>.dryrun_tmp cleaned in try/finally)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m liquid_mania.v4.dataset.build_canonical `
  --lazer-dir F:\osufile `
  --exports-dir F:\osufile\exports `
  --lazer-index-bin E:\liquid_mania_v4\_bin\LazerIndex.exe `
  --holdout-manifest configs/v4/benchmark_holdout.yaml `
  --out-dir E:\liquid_mania_v4\canonical `
  --seed 42

# 2. Compute audio-free Sidecar v4 (<canonical_dir>/sidecar_v4.parquet + sidecar_report.json + ablation_subset_2k.parquet)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m liquid_mania.v4.dataset.build_sidecar `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --mma-dir E:\liquid_mania_v4\_deps\osumania_map_analyser `
  --deco-ln-max-stub-frac 0.20 `
  --ablation-subset-size 2000 `
  --workers 4 --seed 42

# 3a. Export deduplicated cloud WebDataset mix shards (genuine stereo 112k Opus + audio_index.parquet; skips rate clones & all-vibro songs)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m liquid_mania.v4.dataset.pack_webdataset `
  --mode mix `
  --canonical-dir E:\liquid_mania_v4\canonical `
  --lazer-dir F:\osufile `
  --out-dir E:\liquid_mania_v4\webdataset `
  --bitrate 112k --max-shard-mb 512 --workers 16

# 3b. Phase-1 Ablation-2 Demucs 4-stem shards (recommended on Colab GPU from stereo webdataset/ via --audio-mode webdataset;
#     local Windows optional via --audio-mode local_ref --lazer-dir F:\osufile; add --allow-full-corpus only if D1 wins Ablation 2!)
python -m liquid_mania.v4.dataset.pack_webdataset \
  --mode demucs --audio-mode webdataset \
  --canonical-dir /content/drive/MyDrive/liquid_mania_v4/canonical \
  --webdataset-dir /content/drive/MyDrive/liquid_mania_v4/webdataset \
  --subset /content/drive/MyDrive/liquid_mania_v4/canonical/ablation_subset_2k.parquet \
  --include-val-rc \
  --out-dir /content/drive/MyDrive/liquid_mania_v4/webdataset_demucs_2k \
  --torch-home /content/drive/MyDrive/liquid_mania_v4/cache/torch \
  --device auto --bitrate 64k --max-shard-mb 512

# 4. Run module test suite (basetemp strictly on E:, never C:)
C:\Users\DDyc\.gemini\antigravity\scratch\liquid-mania\.venv\Scripts\python.exe -m pytest tests/v4/test_canonical_dataset.py -q --basetemp=E:\liquid_mania_v4\tmp\pytest
```

---

## 5. Project Structure, File Allowlist & Incremental Build Phases

```text
Modify:
  pyproject.toml                                    # Add pyarrow>=15.0, scipy>=1.11; remove C:-drive addopts="--basetemp=.pytest_tmp"
Create:
  configs/v4/benchmark_holdout.yaml                 # Checked-in immutable ~35-song holdout manifest + max_holdout_fraction guard
  src/liquid_mania/v4/__init__.py
  src/liquid_mania/v4/dataset/__init__.py           # __all__ exporting ONLY Step-1 torch-free symbols (schema, osu_lossless, dedup, audio_loader)
  src/liquid_mania/v4/dataset/schema.py             # DAN_TIERS, STYLE_TAGS, STEM_ORDER, SOURCE_TIER_PRIORITY, Parquet dataclasses (+grouped_rows_1ms)
  src/liquid_mania/v4/dataset/osu_lossless.py       # Slotted LosslessNote/TimingPoint, LosslessOsuChart, parse_osu_lossless(stats=...), OsuParseError, compute_has_nontrivial_hitsounds, sanitize_notes_for_sunny
  src/liquid_mania/v4/dataset/dedup.py              # Pure-stdlib vendored 4K fingerprints, pre-clustered 3-way leak-proof splitter & [0.50, 2.00] Step-1 rate-clone collapse
  src/liquid_mania/v4/dataset/build_canonical.py    # Two-pass streaming F:\osufile + exports\*.osz ingestion, bounded streamed ffmpeg verification, AI quarantine, zero-orphan Parquet writer
  src/liquid_mania/v4/dataset/build_sidecar.py      # Audio-free od=8.0 Sunny 6-rate curve, shared _RedlineGrid DECO_LN/BPM/polystream heuristics, MMA/vibro, DAN_TIERS, 10 STYLE_TAGS, ablation_subset_2k
  src/liquid_mania/v4/dataset/pack_webdataset.py    # Per-shard atomic 112k stereo mix + PAX-safe audio_index + Colab/local 64k stereo-sourced Demucs (train 2k + val RC)
  src/liquid_mania/v4/dataset/audio_loader.py       # Stateless per-call 48kHz mono / 44.1kHz stereo ffmpeg loader & shared genuine-stereo D1 helpers (HF_HOME/TORCH_HOME redirected, shifts=0, AMP, sources reordered)
  tests/v4/test_canonical_dataset.py
```

**Incremental Build Phases**: Phase 1 (`pyproject.toml` + `schema.py` + `osu_lossless.py` + `dedup.py` + `benchmark_holdout.yaml` seeded with `fastest_crash` + schema) → Phase 2 (`build_canonical.py` + `audio_loader.py` + `--dry-run` audit verifying/freezing all ~35 curated holdout entries → full canonical build) → Phase 3 (`build_sidecar.py` + `ablation_subset_2k.parquet`) → Phase 4 (`pack_webdataset.py` + cloud shard export).

---

## 6. Testing Strategy (`tests/v4/test_canonical_dataset.py`)

1. **`.osu` v14 Lossless Round-Trip**: Negative & sub-ms `float64` timestamps (`±1e-6 ms`), legacy `.osu` v3–v9 column defaults, degenerate LN repair (`stats["repaired_degenerate_lns"]` counted while preserving exact `LosslessOsuChart` round-trip equality!), overlapping LNs, simultaneous red+green TP `tp_order` preservation (`meter <= 0 -> 4` uninherited, `0..255` inherited), earliest-TP pre-redline inheritance, resolved `normal_set`/`addition_set` in `1..3`, `uint8`/`uint16` clamping, `volume == 0`, custom `filename`, `OsuParseError` skip logging.
2. **AI Quarantine, `.osz` Security, Redline Filter & Marathon Filter**: Rejects Mapperatorinator / Liquid-Mania / `(AI)` (including `Title: audio` and tool-tagged titles), preserves legitimate `"Ai"` mappers, blocks Zip Slip & streamed Zip Bombs (`200 MB`/member, `2 GB` total archive compressed & streamed uncompressed), ignores unpacked folders/`.osk`/`[delete]`, filters charts lacking `>= 1` valid `<= 2000.0 BPM` (`bl >= 30.0 ms`) redline, retains `<= 360 s` `Dan ~ REFORM ~ (Marathon)` single-song charts while excluding `> 360 s` marathons, writes zero persistent artifacts (leaving `<out_dir>` uncreated/untouched while cleaning `--scratch-dir`) under `--dry-run`, and guarantees global `(chart_id, tp_order)` sort on `timing_points.parquet`.
3. **Split Integrity, Rate-Clone Collapse & Holdout Guards**: Zero cross-split intersection under Stage A–D pre-clustered fanout caps (generic `> 12` stream anchors skipped unconditionally; Stage-D `<= 16` distinct Stage-A pre-clusters; empty `""` fingerprints skipped cleanly); verifies all `Fastest Crash` pack variants land in `benchmark_holdout`, `[0.50, 2.00]` rate clones (including `1.7x–2.0x` and `%` tags in `_RATE_STRIP_RE`/`_RATE_PAREN_BARE_RE`) collapse deterministically while keeping pinned holdout `chart_id`/`audio_sha256` entries and dropping unpinned rate-clone siblings, `cluster_id = min(surviving chart_id)` & `zero_leak_pass` run post-Step-3, `max_holdout_fraction` rejects runaway regexes, and post-Step-3 zero-match lower guard rejects typos.
4. **Sidecar, `STYLE_TAGS` & `ablation_subset_2k`**: Verifies shared `sanitize_notes_for_sunny` + `analyze_sunny_rebirth(..., od=8.0, with_interlude=False)` 6-rate curve, continuous float `rc_dan_numeric` half-up rounding (`0.6 -> "1st"`, `13.6 -> "delta"`, `17.6 -> "tachyon"`), `dan_single` priority-outer Dan-Title override (excluding `"1st Song"` track-slot nouns, skipping non-`1.0x` rate clones, overriding MMA `ok: false`, NOT triggering on `"2025"`!), `detect_vibro_4layer` Layers 3–4 fallback on MMA `ok: false` & proportional timeout / `TimeoutExpired` binary-split, `etterna_8d: null` guard, unified `_RedlineGrid` (`bl >= 30.0 ms`) powering interval-overlap `dominant_bpm`, `1/5, 1/7, 1/12`-safe `"polystream"`, and gap-free Step-2 `chart_mode_v4` (`ln_median_beats`/`ln_stub_frac_095`, `0.0` on `ln_count == 0`), `compute_has_nontrivial_hitsounds`, and `ablation_subset_2k.parquet` 1-row-per-cluster strata invariants.
5. **`AudioLoader` & `pack_webdataset` Parity**: Verifies `48 kHz` mono & `(2, S)` `44.1 kHz` stereo `float32` decode + `max_duration_sec` `ValueError` cap, stereo `112k` Opus `< 0.5 ms` impulse alignment, `TarInfo.offset_data` PAX-safe lookup, `AudioLoader(mode="webdataset", canonical_dir=None, ...)` + 4-stem `has_demucs()`, per-shard atomic resume (including partial `< 4`-stem pruning on `--mode demucs`), stateless per-call I/O (`has_audio()` / Windows `spawn` pickle & multi-thread safety with zero persistent FDs), `--mode mix` missing-sidecar fail-fast, `--mode demucs --audio-mode webdataset` + `--include-val-rc` + mutually exclusive `--subset`/`--allow-full-corpus` guard, `separate_stereo_44k1_to_4stems_48k` `TORCH_HOME` + `HF_HOME` + `HF_HUB_CACHE` + `huggingface_hub.constants` redirection, `model.to(resolved_device)`, `shifts=0` & `model.sources.index(stem)` reordering (`vocals` vs `other` verified!), `device="auto"`, and split AST + runtime import check (zero `ncps`/`beat_this` anywhere; zero `torch` anywhere in `schema`/`osu_lossless`/`dedup`/`build_canonical`; zero module-level `torch`/`demucs` in `audio_loader.py`).
6. **Real-Corpus Regression (`@pytest.mark.skipif` when `F:\osufile` absent)**: 100 random real `.osu` charts pass 100% semantic-lossless round-trip; zero writes to `C:` and zero mutations to `F:\osufile`.

---

## 7. Boundaries & Success Criteria

- **Always**: Keep `F:\osufile` strictly **read-only**; keep all outputs/temps/caches strictly on `E:\liquid_mania_v4\`; verify `build_report.json["zero_leak_pass"] == True`.
- **Ask First**: Adding beatmap sources outside `F:\osufile`; running full-corpus Demucs locally instead of Colab.
- **Never**: Write any cache, Realm copy, pip cache, or pytest temp to `C:`; bake 100 Hz STFT tensors into shards; feed fake mono to `htdemucs`; train on AI-generated beatmaps; mutate `F:\osufile`.
- **Success Criteria**:
  1. Ingests `F:\osufile` + `F:\osufile\exports\*.osz` into `E:\liquid_mania_v4\canonical\` with **0 bytes modified** in `F:\osufile`, **0 bytes written** to `C:`, and **`< 2 GB`** local Parquet + `extra_blobs/` footprint.
  2. Recovers `>= 1,500` single-song Dan/Tech/Tournament charts discarded by v3 while excluding AI maps, marathons `> 360 s`, Step-1 collapsed rate-mod duplicates (`~3,104` logged in `build_report.json`), and vibro spam via Sidecar.
  3. `100%` semantic-lossless `.osu` round-trip on unit tests + 100 random real charts; `0` cross-split leaks (`zero_leak_pass == True`).
  4. Audio-free `build_sidecar.py` finishes full corpus in `< 15 min` CPU with zero audio reads; Local vs Cloud Opus impulse alignment error `< 0.5 ms`.

---

## 8. Alternatives Considered

| Choice | Rejected Alternative(s) | Why Rejected |
| :--- | :--- | :--- |
| **Split-partitioned Parquet (`events_{split}.parquet`)** | Year-sharded `events_YYYY.parquet` / SQLite / LMDB | `LazerIndex.exe` & `.osu` v14 have no `year` field; SQLite is ~5× larger; split-partitioned ZSTD Parquet isolates `benchmark_holdout` physically with fast row-group pruning. |
| **`48 kHz` stereo Opus `112k` mix (+ Colab `64k` 2k+val Demucs)** | Mono `96k` mix / `160k` Opus / `48 kHz` FLAC | Mono `96k` blocks cloud genuine-stereo full-corpus Demucs (forcing local 5h Demucs & disk juggling); `160k`/FLAC overflows `E:`; stereo `112k` (`~13–17.5 GB`) fits `E:` cleanly and enables BOTH `D0` training and Colab stereo `D1` Demucs from one upload! |
| **One-way `canonical` → `sidecar` → `webdataset` + Step-1 rate-clone collapse** | Filtering vibro in Step 1 OR retaining dead rate clones in Parquet | Eliminates circular Step-1/Step-2 MMA deadlock, saves 15–20% Step-2 CPU + `4–6 GB` on `E:`, and guarantees 100% `local_ref` ↔ `webdataset` referential parity (zero Colab `KeyError`!). |
| **Genuine stereo `44.1 kHz` `ffmpeg` (`decode_file_stereo_44k1`)** | Reusing legacy `DemucsStemSeparator.separate_file()` | Legacy `decode_audio_ffmpeg` forces mono `-ac 1`, duplicates mono to fake stereo (degrading `htdemucs` separation!), and lacks `subprocess` timeout. |
| **Pinned `od=8.0` `analyze_sunny_rebirth` in Sidecar** | Variable chart `overall_difficulty` | Eliminates systematic `5–15%` OD skew between SFT training targets, Dan medians, Wave-2 `R_diff`, and Wave-4 `measured_sunny_sr`. |

---

## 9. Risks & Mitigations

| Risk | Likelihood / Impact | Mitigation |
| :--- | :--- | :--- |
| **AI maps or `Fastest Crash` pack variants leak into `train`** | High / Critical | Post-parse AI quarantine + version-aware `benchmark_holdout.yaml` + Stage A–D pre-clustered `pattern_fp`/`pattern_anchors` clustering (with holdout title-bucket lift bounded by `max_holdout_fraction`) + automated `zero_leak_pass` hard exit. |
| **`C:` exhaustion (`< 2 GB` free) or `E:` overflow (`39.3 GB` free)** | High / High | Remove `pyproject.toml` `C:` `addopts`, force `UV_CACHE_DIR`/`TMP`/`TEMP`/`TMPDIR`/`--temp-dir`/`TORCH_HOME`/`HF_HOME`/`HF_HUB_CACHE` on `E:`, use slotted two-pass streaming (`< 500 MB` RAM), collapse rate clones, and run Demucs on Colab GPU from stereo `webdataset/`. |
| **Ablation 2 `D1` `KeyError` on `val` or interrupted Demucs run** | High / High | Mandatory `--include-val-rc` on `--mode demucs` + idempotent shard-level resume pruning partial `< 4`-stem rows with atomic `.tmp → os.replace`. |
| **Corrupt `.osz`, Zip Slip/Bombs, locked `client.realm`, or VBR-lie/corrupt audio** | Medium / Medium | Pre-flight Realm lock check; Zip Slip + streamed `200 MB` per-member / `2 GB` total-archive caps; bounded streamed `ffmpeg` verification on all unique audio blobs in Step 1. |
| **Windows `DataLoader(spawn)` pickle crash or thread `.tar` seek race** | Medium / High | Stateless per-call `with open(shard_path, "rb")` + `ffmpeg -i pipe:0` in `AudioLoader` (zero persistent open descriptors between calls), verified under multi-process & multi-thread reads. |

---

## 10. Out of Scope (Deferred)

- Automatic splitting of `> 360 s` multi-song Dan marathon courses into individual tracks (v4.1).
- Non-4K keymodes (5K/6K/7K) and lossless FLAC archival.
