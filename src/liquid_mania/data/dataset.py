"""PyTorch Dataset and padding collator with time-stretch, frame jitter, and SpecAugment."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler, Subset

from ..protocol.audio_features import dequantize_audio_int8
from ..protocol.events import (
    apply_condition_dropout,
    apply_condition_dropout_v3,
    build_condition_vector_v3,
    compute_metrical_phase_features,
    compute_physiological_features,
)
from ..protocol.schema import COND_DIM_V3, TimingPoint
from .shard_io import load_shard_index, read_shard


def _splat_sharp_onsets(
    frame_positions: torch.Tensor,
    num_frames: int,
    sigma_frames: float,
) -> torch.Tensor:
    """Render soft Gaussian peaks at continuous fractional frame positions."""
    arr = torch.zeros(num_frames, dtype=torch.float32)
    if num_frames <= 0 or frame_positions.numel() == 0:
        return arr
    sig = max(0.2, float(sigma_frames))
    radius = int(math.ceil(3.0 * sig))
    pos_np = frame_positions.detach().cpu().numpy()
    out_np = np.zeros(num_frames, dtype=np.float32)
    for f_pos in pos_np:
        c = int(round(float(f_pos)))
        lo = max(0, c - radius)
        hi = min(num_frames, c + radius + 1)
        if hi > lo:
            idx = np.arange(lo, hi, dtype=np.float32)
            k = np.exp(-0.5 * ((idx - float(f_pos)) / sig) ** 2).astype(np.float32)
            out_np[lo:hi] = np.maximum(out_np[lo:hi], k)
    return torch.from_numpy(out_np)


def _compute_section_and_stem_targets(
    audio_feat: torch.Tensor,
    event_time_sec: torch.Tensor,
    lane_states: torch.Tensor,
    local_diff_target: torch.Tensor,
    num_frames: int,
    fps: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive 100Hz section energy/boundary curves and per-event 4-stem focus weights without shard reprocessing."""
    n_ev = int(event_time_sec.shape[0])
    if num_frames <= 0:
        return (
            torch.zeros(0, dtype=torch.float32),
            torch.zeros(0, dtype=torch.float32),
            torch.full((n_ev, 4), 0.25, dtype=torch.float32),
        )

    # 1. Event-rate smoothed 4s activity envelope blended with MMA local difficulty
    imp = torch.zeros(num_frames, dtype=torch.float32)
    if n_ev > 0:
        f_idx = torch.round(event_time_sec * fps).long().clamp(0, num_frames - 1)
        active = ((lane_states == 1) | (lane_states == 2) | (lane_states == 3)).sum(dim=-1).float().clamp(min=1.0)
        imp.index_add_(0, f_idx, active)

    win = min(num_frames, max(1, int(round(4.0 * fps))))
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    rate = F.avg_pool1d(F.pad(imp.view(1, 1, -1), (pad_l, pad_r), mode="replicate"), kernel_size=win, stride=1).view(-1)
    rate_p95 = float(torch.quantile(rate, 0.95).item()) if rate.numel() > 16 else float(rate.max().item())
    rate_norm = (rate / max(1e-4, rate_p95)).clamp(0.0, 1.0)
    diff_norm = (local_diff_target.float() * 20.0 / 16.0).clamp(0.0, 1.0)
    section_energy = (0.65 * rate_norm + 0.35 * diff_norm).clamp(0.0, 1.0)

    # 2. Section boundary peaks where 4s future vs 4s past energy jumps sharply
    if num_frames >= 200:
        w2 = min(num_frames, int(round(4.0 * fps)))
        past_avg = F.avg_pool1d(F.pad(section_energy.view(1, 1, -1), (w2 - 1, 0), mode="replicate"), kernel_size=w2, stride=1).view(-1)
        fut_avg = F.avg_pool1d(F.pad(section_energy.view(1, 1, -1), (0, w2 - 1), mode="replicate"), kernel_size=w2, stride=1).view(-1)
        delta_e = (fut_avg - past_avg).abs().numpy()
        peaks: list[int] = []
        min_gap = int(round(4.0 * fps))
        cands = [
            (float(delta_e[f]), f)
            for f in range(1, num_frames - 1)
            if delta_e[f] >= 0.22 and delta_e[f] >= delta_e[f - 1] and delta_e[f] >= delta_e[f + 1]
        ]
        cands.sort(reverse=True)
        for _, f in cands:
            if all(abs(f - prev) >= min_gap for prev in peaks):
                peaks.append(f)
        section_boundary = _splat_sharp_onsets(torch.tensor(peaks, dtype=torch.float32), num_frames, sigma_frames=10.0)
    else:
        section_boundary = torch.zeros(num_frames, dtype=torch.float32)

    # 3. 4-stem dominance distribution (drums, bass, vocals, other) from flux channels [136:144, 152:160, 168:176, 184:192]
    if n_ev > 0 and audio_feat.shape[-1] >= 192:
        stem_flux = torch.stack(
            [
                audio_feat[:, 136:144].mean(dim=-1),
                audio_feat[:, 152:160].mean(dim=-1),
                audio_feat[:, 168:176].mean(dim=-1),
                audio_feat[:, 184:192].mean(dim=-1),
            ],
            dim=-1,
        )  # (T, 4)
        mean_s = stem_flux.mean(dim=0, keepdim=True)
        std_s = stem_flux.std(dim=0, keepdim=True).clamp(min=1e-3)
        z_stem = ((stem_flux - mean_s) / std_s).clamp(-3.0, 5.0)
        pos = (event_time_sec * fps).float().clamp(0.0, max(0.0, float(num_frames - 1)))
        f0 = pos.floor().long()
        f1 = (f0 + 1).clamp(max=max(0, num_frames - 1))
        alpha = (pos - f0.float()).unsqueeze(-1)
        ev_stem = z_stem[f0] + alpha * (z_stem[f1] - z_stem[f0])  # (N, 4)
        if n_ev > 1:
            k_ev = min(n_ev, 13)
            p_l = k_ev // 2
            p_r = k_ev - 1 - p_l
            ev_smooth = F.avg_pool1d(
                F.pad(ev_stem.transpose(0, 1).unsqueeze(0), (p_l, p_r), mode="replicate"),
                kernel_size=k_ev,
                stride=1,
            ).squeeze(0).transpose(0, 1)
        else:
            ev_smooth = ev_stem
        stem_focus = F.softmax(ev_smooth * 1.5, dim=-1)
    else:
        stem_focus = torch.full((n_ev, 4), 0.25, dtype=torch.float32)

    return section_energy, section_boundary, stem_focus


class LiquidManiaDataset(Dataset[dict[str, Any]]):
    """Dataset reading song-grouped .pt shards (supports int8 quantized and fp16 audio)."""

    def __init__(
        self,
        shard_dir: str | Path,
        keycount_filter: int | None = None,
        tier_filter: str | None = None,
        mirror_prob: float = 0.0,
        cond_dropout_prob: float = 0.0,
        frame_jitter_prob: float = 0.0,
        spec_augment_prob: float = 0.0,
        time_stretch_prob: float = 0.0,
        timing_input_dropout_prob: float = 0.0,
        sharp_onset_sigma: float | None = None,
        compute_section_and_stem_targets: bool = False,
        max_frames: int = 18000,
        max_events: int = 2500,
        cache_shards: int = 16,
        preload_all_shards: bool = False,
        sidecar_path: str | Path | None = None,
        sidecar_filter_only: bool = True,
        expected_split: str | None = None,
        protocol_version: str = "v1.1",
        timing_in_dim: int = 3,
        use_physiological_state: bool = False,
        dynamic_cond_train: bool = True,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.mirror_prob = mirror_prob
        self.cond_dropout_prob = cond_dropout_prob
        self.frame_jitter_prob = frame_jitter_prob
        self.spec_augment_prob = spec_augment_prob
        self.time_stretch_prob = time_stretch_prob
        self.timing_input_dropout_prob = timing_input_dropout_prob
        self.sharp_onset_sigma = sharp_onset_sigma
        self.compute_section_and_stem_targets = compute_section_and_stem_targets
        self.max_frames = max_frames
        self.max_events = max_events
        self.preload_all_shards = bool(preload_all_shards)
        self.cache_shards = 100000 if self.preload_all_shards else cache_shards
        self.protocol_version = str(protocol_version or "v1.1").strip().lower()
        self.is_v3 = self.protocol_version == "v3"
        self.timing_in_dim = int(timing_in_dim)
        self.use_physiological_state = bool(use_physiological_state)
        self.dynamic_cond_train = bool(dynamic_cond_train)
        self._cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

        # Optional v3 sidecar (zero Demucs reprocessing for existing shards + automatic Vibro filtering!)
        self._sidecar_by_hash: dict[str, dict[str, Any]] = {}
        self._sidecar_bid_map: dict[str, str] = {}
        if sidecar_path is not None and Path(sidecar_path).exists():
            sc = torch.load(Path(sidecar_path), map_location="cpu", weights_only=False)
            self._sidecar_by_hash = sc.get("by_osu_hash", {})
            self._sidecar_bid_map = sc.get("bid_to_osu_hash", {})

        entries = load_shard_index(self.shard_dir)
        if keycount_filter is not None:
            entries = [e for e in entries if int(e["keycount"]) == int(keycount_filter)]
        if tier_filter is not None:
            entries = [e for e in entries if e.get("tier", "core") == tier_filter]

        if self._sidecar_by_hash and sidecar_filter_only:
            filtered_entries: list[dict[str, Any]] = []
            exp_sp = str(expected_split).strip().lower() if expected_split is not None else None
            for e in entries:
                sc = self._lookup_sidecar(e)
                if sc is None:
                    continue
                if exp_sp is not None:
                    sc_sp = sc.get("split")
                    if sc_sp is not None and str(sc_sp).strip().lower() != exp_sp:
                        continue
                filtered_entries.append(e)
            entries = filtered_entries

        self.entries = entries
        self.v3_records: list[dict[str, Any]] = [self._meta_for_sampler(e) for e in self.entries]

        if self.preload_all_shards:
            unique_shards = sorted({str(e["shard"]) for e in self.entries})
            for sh in unique_shards:
                self._get_shard(sh)

    def _lookup_sidecar(self, entry: dict[str, Any], chart: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not self._sidecar_by_hash:
            return None
        oh = str(entry.get("osu_hash") or (chart.get("osu_hash") if chart else "") or "")
        if oh and oh in self._sidecar_by_hash:
            return self._sidecar_by_hash[oh]
        bid = str(entry.get("beatmap_id") or (chart.get("beatmap_id") if chart else "") or "")
        if bid and bid in self._sidecar_bid_map:
            return self._sidecar_by_hash.get(self._sidecar_bid_map[bid])
        return None

    def _meta_for_sampler(self, entry: dict[str, Any]) -> dict[str, Any]:
        sc = self._lookup_sidecar(entry)
        if sc is not None:
            return {
                "mode_tag": sc.get("mode_tag", "RC"),
                "ln_ratio": sc.get("ln_ratio", 0.0),
                "rc_dan": sc.get("rc_dan"),
                "ln_dan": sc.get("ln_dan"),
                "sunny_sr": sc.get("sunny_sr", 5.0),
                "dominant_bpm": float(sc.get("dominant_bpm", 140.0)),
                "is_core": bool(sc.get("is_core", False)),
                "quality_score": float(sc.get("quality_score", 0.6)),
                "tier": "core" if sc.get("is_core") else "extended",
            }
        return {
            "mode_tag": entry.get("mode_tag", "RC"),
            "ln_ratio": entry.get("ln_ratio", 0.0),
            "rc_dan": entry.get("rc_dan"),
            "ln_dan": entry.get("ln_dan"),
            "star_rating": entry.get("star_rating", 5.0),
            "tier": entry.get("tier", "core"),
            "is_core": str(entry.get("tier", "core")).lower() == "core",
            "quality_score": 0.8 if str(entry.get("tier", "core")).lower() == "core" else 0.5,
        }

    def _build_v3_cond_and_targets(
        self,
        sc: dict[str, Any] | None,
        chart: dict[str, Any],
        cur_t_len: int,
        is_mirrored: bool,
        eff_rate: float = 1.0,
        stem_focus_target: torch.Tensor | None = None,
        event_time_sec: torch.Tensor | None = None,
        pre_stretch_t_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
        """Build 74-dim v3 dynamic condition sequence `(S_aligned, 74)`, 100Hz Sunny target `(T, 6)`, `sv_active`, and `sunny_phys_valid`."""
        pr_pol = -1.0 if is_mirrored else 1.0
        has_stem_focus = bool(
            stem_focus_target is not None
            and stem_focus_target.ndim == 2
            and stem_focus_target.shape[0] > 0
            and stem_focus_target.shape[-1] == 4
            and float((stem_focus_target - 0.25).abs().max().item()) > 1e-4
        )
        s_target_default = max(1, int(math.ceil(float(max(1, cur_t_len)) / 200.0)))
        if sc is None:
            # Graceful fallback if running v3 model on synthetic test shard without sidecar
            legacy = chart["cond_vec"].to(torch.float32)
            sr = float(legacy[0].item() * 10.0) if legacy.numel() >= 2 and legacy[1] > 0.5 else float(chart.get("star_rating", 5.0))
            lr = float(legacy[5].item()) if legacy.numel() >= 11 and legacy[10] > 0.5 else 0.0
            sf_mean = stem_focus_target.float().mean(dim=0) if has_stem_focus else None
            cv = build_condition_vector_v3(
                keycount=int(chart["keycount"]),
                osu_sr=sr * (eff_rate ** 0.65),
                sunny_sr=sr * (eff_rate ** 0.65),
                ln_ratio=lr,
                mode_tag=str(chart.get("mode_tag", "RC")),
                quality_score=0.8 if str(chart.get("tier", "core")) == "core" else 0.55,
                is_core=(str(chart.get("tier", "core")) == "core"),
                pr_polarity=pr_pol,
                stem_focus=sf_mean,
            )
            sunny_100 = torch.zeros(cur_t_len, 6, dtype=torch.float32)
            sv_active = bool(chart["sv_target"].abs().max().item() > 0.03) if "sv_target" in chart else False
            return cv.unsqueeze(0).expand(s_target_default, -1).clone(), sunny_100, sv_active, True

        win_sec = max(0.5, float(sc.get("window_sec", 2.0)))
        s_raw = int(sc["sunny_2s"].shape[0])
        if pre_stretch_t_len is not None and pre_stretch_t_len > 0:
            s_pre = max(1, int(math.ceil((float(pre_stretch_t_len) / 100.0) / win_sec)))
            s_valid = max(1, min(s_raw, s_pre))
        else:
            s_pre = max(1, s_raw)
            s_valid = s_pre

        sunny_2s = sc["sunny_2s"][:s_valid].to(torch.float32)            # (S, 7)
        skill_2s = sc["skill_10d_2s"][:s_valid].to(torch.float32)        # (S, 10)
        sub_2s = sc["sub_20d_2s"][:s_valid].to(torch.float32)            # (S, 20)
        mode_2s = sc["mode_2s"][:s_valid].to(torch.float32)              # (S, 3)
        lr_2s = sc["ln_ratio_2s"][:s_valid].to(torch.float32)            # (S,)
        hb_2s = sc["hb_row_ratio_2s"][:s_valid].to(torch.float32)        # (S,)
        nps_2s = sc["nps_2s"][:s_valid].to(torch.float32) * eff_rate     # (S,)
        cd_2s = sc["chord_density_2s"][:s_valid].to(torch.float32)       # (S,)
        sunny_sr_base = float(sc.get("sunny_sr", 5.0))
        # Exact Sunny SR local delta (matching inference priors_v3.py / service.py `/3.0` scale)
        ld_2s = sunny_2s[:, 6] * 10.0 - sunny_sr_base                    # (S,)
        S = int(sunny_2s.shape[0])

        # Aggregate event-level 4-stem focus onto the same S 2-second windows (zero sidecar rebuild!)
        stem_2s: torch.Tensor | None = None
        stem_global: torch.Tensor | None = None
        if has_stem_focus and S > 0:
            sf_f = stem_focus_target.float()
            sf_g = sf_f.mean(dim=0)
            sf_g = sf_g / sf_g.sum().clamp(min=1e-6)
            stem_global = sf_g
            stem_2s = sf_g.unsqueeze(0).expand(S, -1).clone()
            if event_time_sec is not None and event_time_sec.numel() == sf_f.shape[0]:
                eff_win_sec = win_sec / max(0.25, float(eff_rate))
                w_idx = torch.floor(event_time_sec.float() / max(0.25, eff_win_sec)).long().clamp(0, S - 1)
                sums = torch.zeros(S, 4, dtype=torch.float32)
                cnts = torch.zeros(S, 1, dtype=torch.float32)
                sums.index_add_(0, w_idx, sf_f)
                cnts.index_add_(0, w_idx, torch.ones(sf_f.shape[0], 1, dtype=torch.float32))
                occ = cnts.squeeze(-1) > 0.5
                if bool(occ.any().item()):
                    w_mean = sums[occ] / cnts[occ].clamp(min=1.0)
                    w_mean = w_mean / w_mean.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    stem_2s[occ] = w_mean

        # Multi-granularity dynamic conditioning: 60% 2s fine, 25% 8-16s section-smoothed, 15% chart-global
        gran_r = float(torch.rand(1).item()) if self.dynamic_cond_train else 0.0
        if gran_r >= 0.85 or S <= 1:
            # Broadcast chart-global controls across all S windows
            skill_use = sc["skill_10d"].to(torch.float32).unsqueeze(0).expand(S, -1)
            sub_use = sc["sub_20d"].to(torch.float32).unsqueeze(0).expand(S, -1)
            sunny_use = sc["sunny_global_7d"].to(torch.float32).unsqueeze(0).expand(S, -1)
            lr_use = torch.full((S,), float(sc.get("ln_ratio", 0.0)), dtype=torch.float32)
            hb_use = torch.full((S,), float(sc.get("hb_row_ratio", 0.0)), dtype=torch.float32)
            m_tag = str(sc.get("mode_tag", "RC"))
            m_one = torch.tensor([1.0 if m_tag == "RC" else 0.0, 1.0 if m_tag == "HB" else 0.0, 1.0 if m_tag == "LN" else 0.0])
            mode_use = m_one.unsqueeze(0).expand(S, -1)
            nps_use = torch.full((S,), float(nps_2s.mean().item()), dtype=torch.float32)
            cd_use = torch.full((S,), float(cd_2s.mean().item()), dtype=torch.float32)
            ld_use = torch.zeros(S, dtype=torch.float32)
            stem_use = stem_global.unsqueeze(0).expand(S, -1) if stem_global is not None else None
        elif gran_r >= 0.60 and S >= 4:
            # 8-16s section-smoothed trajectories (pool kernel 5..8 windows)
            k_pool = min(S, int(torch.randint(4, 9, (1,)).item()))
            p_l = k_pool // 2
            p_r = k_pool - 1 - p_l

            def _sm(t: torch.Tensor) -> torch.Tensor:
                if t.ndim == 1:
                    return F.avg_pool1d(F.pad(t.view(1, 1, -1), (p_l, p_r), mode="replicate"), k_pool, stride=1).view(-1)
                return F.avg_pool1d(F.pad(t.T.unsqueeze(0), (p_l, p_r), mode="replicate"), k_pool, stride=1).squeeze(0).T

            skill_use = _sm(skill_2s)
            sub_use = _sm(sub_2s)
            sunny_use = _sm(sunny_2s)
            lr_use = _sm(lr_2s)
            hb_use = _sm(hb_2s)
            mode_use = _sm(mode_2s)
            nps_use = _sm(nps_2s)
            cd_use = _sm(cd_2s)
            ld_use = _sm(ld_2s)
            if stem_2s is not None:
                stem_sm = _sm(stem_2s).clamp(min=0.0)
                stem_use = stem_sm / stem_sm.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            else:
                stem_use = None
        else:
            skill_use, sub_use, sunny_use = skill_2s, sub_2s, sunny_2s
            lr_use, hb_use, mode_use = lr_2s, hb_2s, mode_2s
            nps_use, cd_use, ld_use = nps_2s, cd_2s, ld_2s
            stem_use = stem_2s

        # Build (S, 74) vectorized tensor matching schema.COND_GROUPS_V3
        cond_seq = torch.zeros(S, COND_DIM_V3, dtype=torch.float32)
        is_stretched = abs(float(eff_rate) - 1.0) >= 1e-3
        rate_sr = eff_rate ** 0.65
        cond_seq[:, 0] = min(1.5, float(sc.get("osu_sr", 5.0)) * rate_sr / 10.0)
        cond_seq[:, 1] = min(1.5, sunny_sr_base * rate_sr / 10.0)
        cond_seq[:, 2] = 1.0
        # Drop Dan under time stretch (non-linear under rate scaling)
        if not is_stretched:
            if sc.get("rc_dan") is not None:
                cond_seq[:, 3] = max(-0.15, min(1.25, float(sc["rc_dan"]) / 20.0))
                cond_seq[:, 4] = 1.0
            if sc.get("ln_dan") is not None:
                cond_seq[:, 5] = max(0.0, min(1.25, float(sc["ln_dan"]) / 18.0))
                cond_seq[:, 6] = 1.0
        cond_seq[:, 7] = (ld_use * rate_sr).clamp(-3.0, 3.0) / 3.0

        cond_seq[:, 8] = lr_use.clamp(0.0, 1.0)
        cond_seq[:, 9] = hb_use.clamp(0.0, 1.0)
        cond_seq[:, 10:13] = mode_use.clamp(0.0, 1.0)
        cond_seq[:, 13] = 1.0

        cond_seq[:, 14:24] = skill_use.clamp(0.0, 1.0)
        cond_seq[:, 24] = 1.0
        cond_seq[:, 25:45] = sub_use.clamp(0.0, 1.0)
        cond_seq[:, 45] = 1.0
        # Drop non-linear Sunny 7D physics under time stretch (keep [46:54] zeroed & sunny_phys_valid=False)
        if not is_stretched:
            cond_seq[:, 46:53] = sunny_use.clamp(-2.0, 10.0)
            cond_seq[:, 53] = 1.0

        cond_seq[:, 54] = (nps_use / 30.0).clamp(0.0, 2.0)
        cond_seq[:, 55] = cd_use.clamp(0.0, 1.0)
        cond_seq[:, 56] = 1.0
        sv_m = str(sc.get("sv_mode_eff", "none")).lower()
        cond_seq[:, 57] = 1.0 if sv_m == "none" else 0.0
        cond_seq[:, 58] = 1.0 if sv_m == "subtle" else 0.0
        cond_seq[:, 59] = 1.0 if sv_m == "dynamic" else 0.0
        cond_seq[:, 60] = 1.0
        cond_seq[:, 61] = 1.0 if sc.get("is_tournament", False) else 0.0
        cond_seq[:, 62] = 1.0 if sc.get("is_ln_pack", False) else 0.0
        cond_seq[:, 63] = 1.0 if sc.get("is_multi_bpm", False) else 0.0
        cond_seq[:, 64] = 1.0

        cond_seq[:, 65] = float(sc.get("quality_score", 0.6))
        cond_seq[:, 66] = 1.0 if sc.get("is_core", False) else 0.0
        cond_seq[:, 67] = min(1.0, float(sc.get("hand_imbalance", 0.0)))
        cond_seq[:, 68] = pr_pol
        cond_seq[:, 69] = 1.0
        if stem_use is not None:
            cond_seq[:, 70:74] = stem_use.clamp(0.0, 1.0)

        # 1. Right-pad trailing audio outro (past last note) to pre-stretch s_pre WITHOUT stretching timestamps!
        if cond_seq.shape[0] < s_pre:
            pad_n = s_pre - cond_seq.shape[0]
            cond_seq = torch.cat([cond_seq, cond_seq[-1:].expand(pad_n, -1)], dim=0)

        # 2. If time-stretch changed duration (`cur_t_len != pre_stretch_t_len`), resample linearly to exact s_target
        #    so every item in a collated batch satisfies `S == ceil(T / (100 * win_sec))` with zero drift.
        s_target = max(1, int(math.ceil(float(max(1, cur_t_len)) / (100.0 * win_sec))))
        if cond_seq.shape[0] != s_target:
            cond_rs = F.interpolate(
                cond_seq.T.unsqueeze(0),
                size=s_target,
                mode="linear",
                align_corners=False,
            ).squeeze(0).T
            # Keep binary presence flags & polarity crisp
            for fi in (2, 4, 6, 13, 24, 45, 53, 56, 60, 64, 66, 69):
                cond_rs[:, fi] = (cond_rs[:, fi] > 0.5).float()
            cond_rs[:, 68] = pr_pol
            if stem_use is not None:
                sf_r = cond_rs[:, 70:74].clamp(min=0.0)
                sf_s = sf_r.sum(dim=-1, keepdim=True)
                cond_rs[:, 70:74] = torch.where(sf_s > 0.15, sf_r / sf_s.clamp(min=1e-6), torch.zeros_like(sf_r))
            cond_seq = cond_rs

        # Upsample 2s Sunny curves [J, X, P, A, R, D] to 100Hz (T, 6) with zero-padded trailing silence
        s6 = sunny_2s[:, [0, 1, 2, 3, 4, 6]]  # (S, 6)
        if s6.shape[0] < s_pre:
            s6 = torch.cat([s6, torch.zeros(s_pre - s6.shape[0], 6, dtype=torch.float32)], dim=0)
        sunny_100 = F.interpolate(
            s6.T.unsqueeze(0), size=max(1, cur_t_len), mode="linear", align_corners=False
        ).squeeze(0).T
        sv_active = bool(sc.get("sv_has_true_effect", False))
        return cond_seq, sunny_100, sv_active, (not is_stretched)

    def __len__(self) -> int:
        return len(self.entries)

    def _get_shard(self, shard_name: str) -> list[dict[str, Any]]:
        if shard_name in self._cache:
            self._cache.move_to_end(shard_name)
            return self._cache[shard_name]
        data = read_shard(self.shard_dir / shard_name)
        self._cache[shard_name] = data
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)
        return data

    def _apply_time_stretch(
        self,
        audio_feat: torch.Tensor,
        onset_target: torch.Tensor,
        density_target: torch.Tensor,
        sv_target: torch.Tensor,
        beat_target: torch.Tensor,
        downbeat_target: torch.Tensor,
        local_diff_target: torch.Tensor,
        frame_idx: torch.Tensor,
        dt_sec: torch.Tensor,
        ln_held_sec: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        rate = float(torch.empty(1).uniform_(0.90, 1.15).item())
        old_t = audio_feat.shape[0]
        new_t = max(16, min(self.max_frames, int(round(old_t / rate))))
        if new_t == old_t:
            return (
                audio_feat,
                onset_target,
                density_target,
                sv_target,
                beat_target,
                downbeat_target,
                local_diff_target,
                frame_idx,
                dt_sec,
                ln_held_sec,
                cond_vec,
            )

        eff_rate = float(old_t) / float(new_t)

        # Resample 100Hz acoustic features and dense targets linearly
        audio_rs = F.interpolate(
            audio_feat.transpose(0, 1).unsqueeze(0),
            size=new_t,
            mode="linear",
            align_corners=False,
        ).squeeze(0).transpose(0, 1)

        def _interp_1d(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t.view(1, 1, -1), size=new_t, mode="linear", align_corners=False).view(-1)

        onset_rs = _interp_1d(onset_target).clamp(0.0, 1.0)
        density_rs = _interp_1d(density_target).clamp(0.0, 1.0)
        sv_rs = _interp_1d(sv_target)
        beat_rs = _interp_1d(beat_target).clamp(0.0, 1.0)
        downbeat_rs = _interp_1d(downbeat_target).clamp(0.0, 1.0)
        local_diff_rs = (_interp_1d(local_diff_target) * (eff_rate ** 0.65)).clamp(0.0, 1.5)

        frame_rs = torch.round(frame_idx.float() / eff_rate).long().clamp(0, new_t - 1)
        dt_sec_rs = (dt_sec / eff_rate).clamp(0.005, 4.0)
        ln_held_rs = (ln_held_sec / eff_rate).clamp(0.0, 4.0)

        cond_rs = cond_vec.clone()
        if cond_rs.shape[-1] >= 57:
            # Update SR and NPS when present; drop Dan since Dan is non-linear under rate scaling
            if cond_rs[1] > 0.5:
                cond_rs[0] = (cond_rs[0] * (eff_rate ** 0.65)).clamp(0.0, 1.5)
            cond_rs[2:5] = 0.0
            if cond_rs[52] > 0.5:
                cond_rs[50] = (cond_rs[50] * eff_rate).clamp(0.0, 2.0)

        return (
            audio_rs,
            onset_rs,
            density_rs,
            sv_rs,
            beat_rs,
            downbeat_rs,
            local_diff_rs,
            frame_rs,
            dt_sec_rs,
            ln_held_rs,
            cond_rs,
        )

    def _apply_spec_augment(self, audio_feat: torch.Tensor) -> torch.Tensor:
        out = audio_feat.clone()
        n_masks = int(torch.randint(1, 3, (1,)).item())
        for _ in range(n_masks):
            width = int(torch.randint(4, 11, (1,)).item())
            start = int(torch.randint(0, max(1, 80 - width), (1,)).item())
            out[:, start : start + width] = 0.0
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.entries[idx]
        shard = self._get_shard(meta["shard"])
        song = shard[meta["song_offset"]]
        chart = song["charts"][meta["chart_offset"]]

        if "audio_feat_i8" in song:
            audio_feat = dequantize_audio_int8(
                song["audio_feat_i8"],
                song["audio_scale"],
                song["audio_zero"],
            )
        else:
            audio_feat = song["audio_feat"].to(torch.float32)

        onset_target = chart["onset_target"].to(torch.float32)
        density_target = chart["density_target"].to(torch.float32)
        sv_target = chart["sv_target"].to(torch.float32)
        beat_t = chart.get("beat_target")
        beat_target = beat_t.to(torch.float32) if beat_t is not None else torch.zeros_like(onset_target)
        downbeat_t = chart.get("downbeat_target")
        downbeat_target = downbeat_t.to(torch.float32) if downbeat_t is not None else torch.zeros_like(onset_target)
        local_diff_t = chart.get("local_diff_target")
        local_diff_target = local_diff_t.to(torch.float32) if local_diff_t is not None else torch.zeros_like(onset_target)

        t_len = min(audio_feat.shape[0], self.max_frames)
        audio_feat = audio_feat[:t_len]
        onset_target = onset_target[:t_len]
        density_target = density_target[:t_len]
        sv_target = sv_target[:t_len]
        beat_target = beat_target[:t_len]
        downbeat_target = downbeat_target[:t_len]
        local_diff_target = local_diff_target[:t_len]

        frame_idx = chart["frame_idx"].to(torch.long)
        valid_ev = (frame_idx < t_len).nonzero(as_tuple=False).squeeze(-1)
        if len(valid_ev) > self.max_events:
            valid_ev = valid_ev[: self.max_events]

        frame_idx = frame_idx[valid_ev]
        ts_t = chart.get("timestamps_ms")
        event_time_sec = (
            ts_t[valid_ev].to(torch.float32) / 1000.0
            if ts_t is not None
            else frame_idx.to(torch.float32) / 100.0
        )
        dt_sec = chart["dt_sec"][valid_ev].to(torch.float32)
        dt_beats = chart["dt_beats"][valid_ev].to(torch.float32)
        lane_states = chart["lane_states"][valid_ev].to(torch.long)
        active_ln_mask = chart["active_ln_mask"][valid_ev].to(torch.float32)
        ln_held_sec = chart["ln_held_sec"][valid_ev].to(torch.float32)
        cond_vec = chart["cond_vec"].to(torch.float32)

        # Sanitize corrupted/extreme numerical outliers from raw .osu gimmick redlines or fp16 audio stats
        audio_feat = torch.nan_to_num(audio_feat, nan=0.0, posinf=0.0, neginf=0.0)
        cond_vec = torch.nan_to_num(cond_vec, nan=0.0, posinf=0.0, neginf=0.0)
        sv_target = torch.nan_to_num(sv_target, nan=0.0, posinf=0.0, neginf=0.0).clamp(-3.0, 3.0)
        local_diff_target = torch.nan_to_num(local_diff_target, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.5)
        dt_sec = torch.nan_to_num(dt_sec, nan=0.1, posinf=4.0, neginf=0.005).clamp(0.005, 4.0)
        dt_beats = torch.nan_to_num(dt_beats, nan=0.2, posinf=256.0, neginf=0.0).clamp(0.0, 256.0)
        event_time_sec = torch.nan_to_num(event_time_sec, nan=0.0, posinf=600.0, neginf=0.0).clamp(
            0.0, max(0.0, float(t_len - 1) / 100.0)
        )

        eff_rate_total = 1.0
        if self.time_stretch_prob > 0.0 and torch.rand(1).item() < self.time_stretch_prob and len(frame_idx) > 0:
            old_t_stretch = audio_feat.shape[0]
            (
                audio_feat,
                onset_target,
                density_target,
                sv_target,
                beat_target,
                downbeat_target,
                local_diff_target,
                frame_idx,
                dt_sec,
                ln_held_sec,
                cond_vec,
            ) = self._apply_time_stretch(
                audio_feat,
                onset_target,
                density_target,
                sv_target,
                beat_target,
                downbeat_target,
                local_diff_target,
                frame_idx,
                dt_sec,
                ln_held_sec,
                cond_vec,
            )
            eff_rate_total = float(old_t_stretch) / float(audio_feat.shape[0])
            event_time_sec = (event_time_sec / eff_rate_total).clamp(0.0, max(0.0, float(audio_feat.shape[0] - 1) / 100.0))

        cur_t_len = audio_feat.shape[0]
        if self.sharp_onset_sigma is not None and len(event_time_sec) > 0:
            onset_target = _splat_sharp_onsets(event_time_sec * 100.0, cur_t_len, sigma_frames=self.sharp_onset_sigma)

        if self.compute_section_and_stem_targets:
            section_energy_target, section_boundary_target, stem_focus_target = _compute_section_and_stem_targets(
                audio_feat=audio_feat,
                event_time_sec=event_time_sec,
                lane_states=lane_states,
                local_diff_target=local_diff_target,
                num_frames=cur_t_len,
                fps=100.0,
            )
        else:
            section_energy_target = torch.zeros(cur_t_len, dtype=torch.float32)
            section_boundary_target = torch.zeros(cur_t_len, dtype=torch.float32)
            stem_focus_target = torch.full((len(event_time_sec), 4), 0.25, dtype=torch.float32)

        if self.frame_jitter_prob > 0.0 and torch.rand(1).item() < self.frame_jitter_prob and len(frame_idx) > 0:
            jitter = torch.randint(-1, 2, frame_idx.shape, dtype=torch.long)
            frame_idx = (frame_idx + jitter).clamp(0, max(0, cur_t_len - 1))

        if self.spec_augment_prob > 0.0 and torch.rand(1).item() < self.spec_augment_prob:
            audio_feat = self._apply_spec_augment(audio_feat)

        is_mirrored = bool(self.mirror_prob > 0.0 and torch.rand(1).item() < self.mirror_prob)
        if is_mirrored:
            lane_states = torch.flip(lane_states, dims=[-1])
            active_ln_mask = torch.flip(active_ln_mask, dims=[-1])
            ln_held_sec = torch.flip(ln_held_sec, dims=[-1])

        sc = self._lookup_sidecar(meta, chart) if (self.is_v3 or self._sidecar_by_hash) else None
        sunny_phys_target: torch.Tensor | None = None
        sunny_phys_valid = True
        sv_active = bool(sv_target.abs().max().item() > 0.03) if sv_target.numel() > 0 else False
        if self.is_v3:
            cond_vec, sunny_phys_target, sv_active, sunny_phys_valid = self._build_v3_cond_and_targets(
                sc=sc,
                chart=chart,
                cur_t_len=cur_t_len,
                is_mirrored=is_mirrored,
                eff_rate=eff_rate_total,
                stem_focus_target=stem_focus_target if self.compute_section_and_stem_targets else None,
                event_time_sec=event_time_sec,
                pre_stretch_t_len=t_len,
            )
            if self.cond_dropout_prob > 0.0:
                cond_vec = apply_condition_dropout_v3(
                    cond_vec,
                    group_drop_prob=self.cond_dropout_prob,
                    preserve_pr_polarity=True,
                )
        elif self.cond_dropout_prob > 0.0:
            cond_vec = apply_condition_dropout(cond_vec, group_drop_prob=self.cond_dropout_prob)

        timing_dropped = bool(self.timing_input_dropout_prob > 0.0 and torch.rand(1).item() < self.timing_input_dropout_prob)
        if self.timing_in_dim >= 12:
            if timing_dropped:
                timing_in = torch.zeros(cur_t_len, self.timing_in_dim, dtype=torch.float32)
            elif sc is not None and sc.get("redlines"):
                red_tps = [
                    TimingPoint(
                        time_ms=float(t_ms) / eff_rate_total,
                        beat_length=max(10.0, float(bl) / eff_rate_total),
                        meter=int(m),
                        uninherited=True,
                    )
                    for (t_ms, bl, m) in sc["redlines"]
                ]
                t12 = compute_metrical_phase_features(red_tps, cur_t_len, fps=100.0)
                if self.timing_in_dim > 12:
                    t12 = torch.cat([t12, torch.zeros(cur_t_len, self.timing_in_dim - 12)], dim=-1)
                timing_in = t12
            else:
                # Fallback 12-ch approximation when sidecar redlines are absent
                timing_in = torch.zeros(cur_t_len, self.timing_in_dim, dtype=torch.float32)
                timing_in[:, 0] = beat_target
                timing_in[:, 11] = downbeat_target
        else:
            if timing_dropped:
                timing_in = torch.zeros(cur_t_len, 3, dtype=torch.float32)
            else:
                timing_in = torch.stack(
                    [beat_target, downbeat_target, torch.ones_like(beat_target)],
                    dim=-1,
                )

        item_out: dict[str, Any] = {
            "song_id": song["song_id"],
            "beatmap_id": chart.get("beatmap_id", ""),
            "keycount": int(chart["keycount"]),
            "cond_vec": cond_vec,
            "audio_feat": audio_feat,
            "timing_in": timing_in,
            "timing_dropped": timing_dropped,
            "onset_target": onset_target,
            "density_target": density_target,
            "sv_target": sv_target,
            "sv_active_mask": sv_active,
            "beat_target": beat_target,
            "downbeat_target": downbeat_target,
            "local_diff_target": local_diff_target,
            "section_energy_target": section_energy_target,
            "section_boundary_target": section_boundary_target,
            "stem_focus_target": stem_focus_target,
            "frame_idx": frame_idx,
            "event_time_sec": event_time_sec,
            "dt_sec": dt_sec,
            "dt_beats": dt_beats,
            "lane_states": lane_states,
            "active_ln_mask": active_ln_mask,
            "ln_held_sec": ln_held_sec,
            "sunny_phys_valid": torch.tensor(sunny_phys_valid, dtype=torch.bool),
        }
        if sunny_phys_target is not None:
            item_out["sunny_phys_target"] = sunny_phys_target
        if self.use_physiological_state:
            item_out["phys_feat"] = compute_physiological_features(
                timestamps_ms=(event_time_sec * 1000.0).numpy(),
                lane_states=lane_states,
                active_ln_mask=active_ln_mask,
                ln_held_sec=ln_held_sec,
                keycount=int(chart["keycount"]),
            )
        return item_out


def collate_mania_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length frame, condition, and event sequences into a uniform batch."""
    bsz = len(batch)
    max_t = max(item["audio_feat"].shape[0] for item in batch)
    max_n = max(max(1, item["frame_idx"].shape[0]) for item in batch)
    max_k = max(item["keycount"] for item in batch)
    d_audio = batch[0]["audio_feat"].shape[-1]
    d_cond = batch[0]["cond_vec"].shape[-1]
    d_timing = batch[0]["timing_in"].shape[-1] if "timing_in" in batch[0] else 3
    cond_is_3d = any(item["cond_vec"].ndim == 2 for item in batch)
    has_sunny = any("sunny_phys_target" in item for item in batch)
    has_phys = any("phys_feat" in item for item in batch)

    audio_feat = torch.zeros(bsz, max_t, d_audio, dtype=torch.float32)
    timing_in = torch.zeros(bsz, max_t, d_timing, dtype=torch.float32)
    timing_dropped = torch.zeros(bsz, dtype=torch.bool)
    onset_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    density_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    sv_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    sv_active_mask = torch.zeros(bsz, dtype=torch.bool)
    beat_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    downbeat_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    local_diff_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    section_energy_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    section_boundary_target = torch.zeros(bsz, max_t, dtype=torch.float32)
    sunny_phys_target = torch.zeros(bsz, max_t, 6, dtype=torch.float32) if has_sunny else None
    sunny_phys_valid = torch.ones(bsz, dtype=torch.bool)
    frame_mask = torch.zeros(bsz, max_t, dtype=torch.bool)

    if cond_is_3d:
        max_c = max((item["cond_vec"].shape[0] if item["cond_vec"].ndim == 2 else 1) for item in batch)
        cond_vec = torch.zeros(bsz, max_c, d_cond, dtype=torch.float32)
    else:
        cond_vec = torch.zeros(bsz, d_cond, dtype=torch.float32)
    keycount = torch.zeros(bsz, dtype=torch.long)

    frame_idx = torch.zeros(bsz, max_n, dtype=torch.long)
    event_time_sec = torch.zeros(bsz, max_n, dtype=torch.float32)
    dt_sec = torch.full((bsz, max_n), 0.1, dtype=torch.float32)
    dt_beats = torch.full((bsz, max_n), 0.2, dtype=torch.float32)
    lane_states = torch.zeros(bsz, max_n, max_k, dtype=torch.long)
    active_ln_mask = torch.zeros(bsz, max_n, max_k, dtype=torch.float32)
    ln_held_sec = torch.zeros(bsz, max_n, max_k, dtype=torch.float32)
    stem_focus_target = torch.full((bsz, max_n, 4), 0.25, dtype=torch.float32)
    d_phys = max((item["phys_feat"].shape[-1] for item in batch if "phys_feat" in item), default=0) if has_phys else 0
    phys_feat = torch.zeros(bsz, max_n, d_phys, dtype=torch.float32) if has_phys else None
    event_mask = torch.zeros(bsz, max_n, dtype=torch.bool)

    for b, item in enumerate(batch):
        t_len = item["audio_feat"].shape[0]
        n_len = item["frame_idx"].shape[0]
        k = item["keycount"]

        audio_feat[b, :t_len] = item["audio_feat"]
        if "timing_in" in item:
            ti = item["timing_in"]
            timing_in[b, :t_len, : ti.shape[-1]] = ti
        timing_dropped[b] = bool(item.get("timing_dropped", False))
        onset_target[b, :t_len] = item["onset_target"]
        density_target[b, :t_len] = item["density_target"]
        sv_target[b, :t_len] = item["sv_target"]
        sv_active_mask[b] = bool(item.get("sv_active_mask", False))
        if "beat_target" in item:
            beat_target[b, :t_len] = item["beat_target"]
        if "downbeat_target" in item:
            downbeat_target[b, :t_len] = item["downbeat_target"]
        if "local_diff_target" in item:
            local_diff_target[b, :t_len] = item["local_diff_target"]
        if "section_energy_target" in item:
            section_energy_target[b, :t_len] = item["section_energy_target"]
        if "section_boundary_target" in item:
            section_boundary_target[b, :t_len] = item["section_boundary_target"]
        if sunny_phys_target is not None and "sunny_phys_target" in item:
            sunny_phys_target[b, :t_len] = item["sunny_phys_target"]
        if "sunny_phys_valid" in item:
            spv = item["sunny_phys_valid"]
            sunny_phys_valid[b] = bool(spv.item()) if isinstance(spv, torch.Tensor) else bool(spv)
        frame_mask[b, :t_len] = True

        cv = item["cond_vec"]
        if cond_is_3d:
            if cv.ndim == 2:
                c_len = cv.shape[0]
                cond_vec[b, :c_len] = cv
                if c_len < cond_vec.shape[1] and c_len > 0:
                    cond_vec[b, c_len:] = cv[-1:]
            else:
                cond_vec[b] = cv.unsqueeze(0)
        else:
            cond_vec[b] = cv
        keycount[b] = k

        if n_len > 0:
            frame_idx[b, :n_len] = item["frame_idx"]
            event_time_sec[b, :n_len] = item.get("event_time_sec", item["frame_idx"].to(torch.float32) / 100.0)
            dt_sec[b, :n_len] = item["dt_sec"]
            dt_beats[b, :n_len] = item["dt_beats"]
            lane_states[b, :n_len, :k] = item["lane_states"]
            active_ln_mask[b, :n_len, :k] = item["active_ln_mask"]
            ln_held_sec[b, :n_len, :k] = item["ln_held_sec"]
            if "stem_focus_target" in item:
                stem_focus_target[b, :n_len] = item["stem_focus_target"]
            if phys_feat is not None and "phys_feat" in item:
                pf = item["phys_feat"]
                phys_feat[b, :n_len, : pf.shape[-1]] = pf
            event_mask[b, :n_len] = True

    out: dict[str, Any] = {
        "audio_feat": audio_feat,
        "timing_in": timing_in,
        "timing_dropped": timing_dropped,
        "frame_mask": frame_mask,
        "onset_target": onset_target,
        "density_target": density_target,
        "sv_target": sv_target,
        "sv_active_mask": sv_active_mask,
        "beat_target": beat_target,
        "downbeat_target": downbeat_target,
        "local_diff_target": local_diff_target,
        "section_energy_target": section_energy_target,
        "section_boundary_target": section_boundary_target,
        "stem_focus_target": stem_focus_target,
        "cond_vec": cond_vec,
        "keycount": keycount,
        "frame_idx": frame_idx,
        "event_time_sec": event_time_sec,
        "dt_sec": dt_sec,
        "dt_beats": dt_beats,
        "lane_states": lane_states,
        "active_ln_mask": active_ln_mask,
        "ln_held_sec": ln_held_sec,
        "event_mask": event_mask,
        "sunny_phys_valid": sunny_phys_valid,
    }
    if sunny_phys_target is not None:
        out["sunny_phys_target"] = sunny_phys_target
    if phys_feat is not None:
        out["phys_feat"] = phys_feat
    return out


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Noisy length-bucketed batch sampler with optional shard-windowing to limit shard cache thrashing."""

    def __init__(
        self,
        lengths: Sequence[int | float],
        batch_size: int,
        shuffle: bool = True,
        noise_ratio: float = 0.15,
        drop_last: bool = False,
        seed: int = 42,
        shard_ids: Sequence[str] | None = None,
        shard_window_size: int = 24,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.lengths = [float(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.noise_ratio = max(0.0, min(0.5, float(noise_ratio)))
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.shard_ids = [str(s) for s in shard_ids] if shard_ids is not None else None
        self.shard_window_size = int(shard_window_size)
        self._epoch = 0

    @classmethod
    def from_dataset(
        cls,
        dataset: Any,
        batch_size: int,
        shuffle: bool = True,
        noise_ratio: float = 0.15,
        drop_last: bool = False,
        seed: int = 42,
        shard_window_size: int = 24,
    ) -> LengthBucketBatchSampler:
        if isinstance(dataset, Subset) and hasattr(dataset.dataset, "entries"):
            entries = [dataset.dataset.entries[i] for i in dataset.indices]
        elif hasattr(dataset, "entries"):
            entries = dataset.entries
        else:
            entries = None

        if entries is not None:
            lengths = [float(e.get("num_events") or e.get("num_frames") or 1.0) for e in entries]
            shard_ids = [str(e.get("shard", "")) for e in entries] if any(e.get("shard") for e in entries) else None
        else:
            lengths = [1.0] * len(dataset)
            shard_ids = None

        return cls(
            lengths=lengths,
            batch_size=batch_size,
            shuffle=shuffle,
            noise_ratio=noise_ratio,
            drop_last=drop_last,
            seed=seed,
            shard_ids=shard_ids,
            shard_window_size=shard_window_size,
        )

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.lengths)
        if n == 0:
            return
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        if self.shard_ids is not None and len(self.shard_ids) == n and self.shard_window_size > 0:
            shard_groups: dict[str, list[int]] = {}
            for idx, sid in enumerate(self.shard_ids):
                shard_groups.setdefault(sid, []).append(idx)
            unique_shards = sorted(shard_groups.keys())
            if len(unique_shards) > self.shard_window_size:
                if self.shuffle:
                    rng.shuffle(unique_shards)
                carry: list[int] = []
                for w_start in range(0, len(unique_shards), self.shard_window_size):
                    win_shards = unique_shards[w_start : w_start + self.shard_window_size]
                    win_indices = carry + [i for s in win_shards for i in shard_groups[s]]
                    if self.shuffle:
                        win_indices.sort(
                            key=lambda i: self.lengths[i] * rng.uniform(1.0 - self.noise_ratio, 1.0 + self.noise_ratio)
                        )
                    else:
                        win_indices.sort(key=lambda i: self.lengths[i])

                    full_end = (len(win_indices) // self.batch_size) * self.batch_size
                    win_batches = [
                        win_indices[pos : pos + self.batch_size]
                        for pos in range(0, full_end, self.batch_size)
                    ]
                    carry = win_indices[full_end:]
                    if self.shuffle:
                        rng.shuffle(win_batches)
                    yield from win_batches

                if carry and not self.drop_last:
                    yield carry
                return

        indices = list(range(n))
        if self.shuffle:
            indices.sort(key=lambda i: self.lengths[i] * rng.uniform(1.0 - self.noise_ratio, 1.0 + self.noise_ratio))
        else:
            indices.sort(key=lambda i: self.lengths[i])

        batches: list[list[int]] = []
        for start in range(0, n, self.batch_size):
            batch = indices[start : start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                continue
            batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)

        yield from batches

    def __len__(self) -> int:
        n = len(self.lengths)
        if n == 0:
            return 0
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
