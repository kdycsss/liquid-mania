"""Configuration dataclasses and YAML loaders for Liquid-Mania."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProtocolConfig:
    sample_rate: int = 24000
    hop_length: int = 240
    n_fft: int = 1024
    n_mels: int = 80
    n_chroma_bands: int = 24
    n_flux_bands: int = 24
    use_stems: bool = False
    audio_dim: int = 128
    cond_dim: int = 57
    protocol_version: str = "v1.1"
    onset_sigma_frames: float = 1.5
    min_dt_sec: float = 0.005
    max_dt_sec: float = 4.0

    @property
    def fps(self) -> float:
        return float(self.sample_rate) / float(self.hop_length)


@dataclass
class ModelConfig:
    max_keycount: int = 10
    d_cond: int = 128
    d_model: int = 256
    n_conv_layers: int = 6
    conv_dilations: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    conv_kernel_size: int = 5
    downsample_factor: int = 16
    use_timing_input: bool = False
    timing_in_dim: int = 3
    use_acoustic_enricher: bool = False
    encoder_bicfc: bool = False
    encoder_macro_type: str = "gqa_only"  # "gqa_only" | "bicfc" | "beat_bicfc"
    use_section_heads: bool = False
    use_sunny_heads: bool = False
    n_gqa_layers: int = 2
    n_heads: int = 8
    n_kv_heads: int = 2
    d_cfc: int = 256
    cfc_layers: int = 2
    cfc_mixed_memory: bool = True
    use_continuous_time: bool = False
    timing_head_type: str = "hawkes"  # "hawkes" | "metrical"
    use_physiological_state: bool = False
    use_anticipatory_cond: bool = False
    use_action_aware_motif: bool = False
    motif_min_gap_sec: float = 0.0
    lookahead_offsets: list[int] = field(default_factory=lambda: [0, 5, 15, 40])
    beat_lookahead_offsets: list[float] = field(default_factory=list)
    event_gqa_layers: int = 1
    event_gqa_heads: int = 8
    event_gqa_kv_heads: int = 2
    motif_top_k: int = 8
    motif_min_gap: int = 16
    motif_heads: int = 4
    d_lane_ar: int = 64
    hawkes_dim: int = 64
    hawkes_quad_points: int = 16
    dropout: float = 0.1


@dataclass
class LossWeightsConfig:
    onset: float = 1.5
    onset_count: float = 0.3
    density: float = 0.5
    sv: float = 0.25
    beat: float = 0.5
    downbeat: float = 0.5
    local_diff: float = 0.3
    lane: float = 1.0
    tpp: float = 0.0
    metrical_time: float = 0.0
    sunny_phys: float = 0.0
    anti_bullet: float = 0.0
    chord_size: float = 0.0
    hand_balance: float = 0.0
    section_energy: float = 0.0
    section_boundary: float = 0.0
    stem_focus: float = 0.0
    stem_consistency: float = 0.0


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 40
    batch_size: int = 8
    grad_accum_steps: int = 2
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    amp_dtype: str = "bf16"
    grad_checkpoint_encoder: bool = True
    grad_checkpoint_encoder_layers: int | None = None
    compile_encoder: bool = False
    mirror_aug_prob: float = 0.5
    cond_dropout_prob: float = 0.2
    frame_jitter_prob: float = 0.5
    spec_augment_prob: float = 0.3
    time_stretch_prob: float = 0.25
    timing_input_dropout_prob: float = 0.0
    sharp_onset_sigma: float | None = None
    onset_focal_alpha: float = 0.75
    compute_section_and_stem_targets: bool = False
    max_frames: int = 18000
    max_events: int = 2500
    num_workers: int = 2
    cache_shards: int = 48
    preload_all_shards: bool = False
    sidecar_path: str | None = None
    use_v3_sampler: bool = False
    mode_targets: dict[str, float] = field(default_factory=lambda: {"RC": 0.45, "HB": 0.45, "LN": 0.10})
    max_oversample_cap: float = 3.5
    save_every_epochs: int = 2
    val_every_epochs: int = 1
    ema_decay: float = 0.999
    ema_warmup_steps: int = 0
    scheduled_sampling_prob: float = 0.15
    label_smoothing: float = 0.08
    sv_loss_active_only: bool = False
    log_grad_norms: bool = False
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    empty_class_weight: float = 0.35
    ln_head_class_weight: float = 1.15
    ln_tail_class_weight: float = 1.35


@dataclass
class ProjectConfig:
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    kwargs: dict[str, Any] = {}
    for field_name in cls.__dataclass_fields__:
        if field_name not in data:
            continue
        val = data[field_name]
        if field_name == "loss_weights" and isinstance(val, dict):
            kwargs[field_name] = _merge_dataclass(LossWeightsConfig, val)
        else:
            kwargs[field_name] = val
    return cls(**kwargs)


def load_yaml_config(*paths: str | Path) -> ProjectConfig:
    """Load and merge one or more YAML config files into ProjectConfig."""
    merged: dict[str, Any] = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for section in ("protocol", "model", "train"):
            if section in raw and isinstance(raw[section], dict):
                merged.setdefault(section, {}).update(raw[section])

    return ProjectConfig(
        protocol=_merge_dataclass(ProtocolConfig, merged.get("protocol")),
        model=_merge_dataclass(ModelConfig, merged.get("model")),
        train=_merge_dataclass(TrainConfig, merged.get("train")),
    )


def save_yaml_config(cfg: ProjectConfig, path: str | Path) -> None:
    """Serialize ProjectConfig to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False, allow_unicode=True)
