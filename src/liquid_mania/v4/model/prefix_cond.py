"""Stage-3 Decoder-only Prefix Conditioning, Training Dropout & Exact CFG Helpers.

Implements ``SPEC-liquid-v4-model.md §3.3``:
- ``PrefixVocab`` imports canonical ``DAN_TIERS`` and lowercase ``STYLE_TAGS`` from
  ``liquid_mania.v4.dataset.schema`` (single source of truth; zero duplication).
- Token groups: ``<PAD>``, ``diff:unk``, ``dan:<tier>``, ``sunny:<0.25-bin>`` in ``[2.00, 12.00]``,
  ``rc_mode:{pure_rice,deco_ln_only}``, ``pr_pol:{pos,neg}``, ``style:unk``, ``style:<tag>``.
- Independent training dropout (``p=0.15`` diff -> ``diff:unk``; ``p=0.20`` all styles ->
  ``[style:unk]`` else ``p=0.25`` per tag; ``rc_mode`` and ``pr_pol`` never dropped).
- Exact CFG pair builder validating disjoint positive/negative style tags, holding
  ``DIFF_TOKEN``, ``RC_LN_MODE``, and ``PR_POLARITY`` identical across ``pos``/``neg``,
  and short-circuiting to 1x decoder pass when ``pos_tokens == neg_tokens`` or ``cfg_scale == 1.0``.
- Strict post-CFG dtype-safe legality masking (``-1e4`` for ``fp16``, ``-1e9`` for ``fp32/bf16``).

Zero ``ncps``, ``beat_this``, ``torchaudio``, ``v4.eval``, or legacy ``liquid_mania`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
from typing import Any

import numpy as np
import torch
from torch import Tensor

from liquid_mania.v4.dataset.schema import (
    DAN_TIERS,
    STYLE_MAJORS,
    STYLE_SUBTYPES,
    STYLE_SUBTYPES_BY_MAJOR,
    STYLE_TAGS,
    StyleCondition,
    validate_style_condition,
)

# ---------------------------------------------------------------------------
# Canonical Prefix Token Constants (SPEC-liquid-v4-model.md §3.3)
# ---------------------------------------------------------------------------

PAD_TOKEN: str = "<PAD>"
DIFF_UNK_TOKEN: str = "diff:unk"
STYLE_UNK_TOKEN: str = "style:unk"
RC_MODE_PURE_RICE: str = "rc_mode:pure_rice"
RC_MODE_DECO_LN_ONLY: str = "rc_mode:deco_ln_only"
PR_POL_POS: str = "pr_pol:pos"
PR_POL_NEG: str = "pr_pol:neg"

SUNNY_MIN_SR: float = 2.00
SUNNY_MAX_SR: float = 12.00
SUNNY_STEP_SR: float = 0.25
SUNNY_BINS: tuple[str, ...] = tuple(
    f"sunny:{SUNNY_MIN_SR + idx * SUNNY_STEP_SR:.2f}"
    for idx in range(int(round((SUNNY_MAX_SR - SUNNY_MIN_SR) / SUNNY_STEP_SR)) + 1)
)

DEFAULT_P_DIFF_DROP: float = 0.15
DEFAULT_P_STYLE_DROP_ALL: float = 0.20
DEFAULT_P_STYLE_DROP_EACH: float = 0.25

# v4.3 Hierarchical Style Dropout defaults (SPEC-v4_3 §2.3 #2 + Gate G0 anti-dilution)
DEFAULT_V43_P_STYLE_DROP_ALL: float = 0.15
DEFAULT_V43_P_SUB_DROP: float = 0.35
DEFAULT_V43_P_TECH_DROP: float = 0.30
# v4.4 sharper SFT Tech contrast boundary (SPEC-v4_4 Rev 5)
DEFAULT_V44_P_TECH_DROP: float = 0.08
STYLE_TECH_TOKEN: str = "style:tech"

_VALID_DAN_SET: frozenset[str] = frozenset(DAN_TIERS)
_VALID_STYLE_SET: frozenset[str] = frozenset(STYLE_TAGS)
_VALID_MAJOR_SET: frozenset[str] = frozenset(STYLE_MAJORS)
_VALID_SUBTYPE_SET: frozenset[str] = frozenset(STYLE_SUBTYPES)


def _canonical_prefix_tokens() -> tuple[str, ...]:
    """Legacy v4.0/v4.2 77-token prefix vocabulary (retained for v4.0/v4.2 checkpoint loading)."""
    return (
        PAD_TOKEN,
        DIFF_UNK_TOKEN,
        *(f"dan:{tier}" for tier in DAN_TIERS),
        *SUNNY_BINS,
        RC_MODE_PURE_RICE,
        RC_MODE_DECO_LN_ONLY,
        PR_POL_POS,
        PR_POL_NEG,
        STYLE_UNK_TOKEN,
        *(f"style:{tag}" for tag in STYLE_TAGS),
    )


def _canonical_prefix_tokens_v43() -> tuple[str, ...]:
    """v4.3 clean hierarchical 78-token prefix vocabulary (3 majors + 8 subtypes + independent tech)."""
    return (
        PAD_TOKEN,
        DIFF_UNK_TOKEN,
        *(f"dan:{tier}" for tier in DAN_TIERS),
        *SUNNY_BINS,
        RC_MODE_PURE_RICE,
        RC_MODE_DECO_LN_ONLY,
        PR_POL_POS,
        PR_POL_NEG,
        STYLE_UNK_TOKEN,
        *(f"major:{m}" for m in STYLE_MAJORS),
        *(f"sub:{s}" for s in STYLE_SUBTYPES),
        STYLE_TECH_TOKEN,
    )


def _rand_uniform(rng: np.random.Generator | random.Random | None) -> float:
    if rng is None:
        return random.random()
    if isinstance(rng, np.random.Generator):
        return float(rng.random())
    return float(rng.random())


@dataclass(frozen=True)
class CFGPrefixPair:
    """Paired positive/negative prefix sequences for exact Decoder CFG."""

    pos_tokens: list[str]
    neg_tokens: list[str]
    pos_ids: list[int]
    neg_ids: list[int]
    is_identical: bool


@dataclass(frozen=True)
class DualAxisCFGPrefixes:
    """Factorized 3-branch Dual-Axis Tech CFG prefixes (SPEC-v4_4 Rev 5).

    - ``pos``:    ``[diff, rc, pr, major:M, (sub:S), style:tech]``
    - ``mid``:    ``[diff, rc, pr, major:M, (sub:S)]`` (same Major+Subtype WITHOUT ``style:tech``)
    - ``uncond``: ``[diff, rc, pr, style:unk]`` (or optional explicit negative major/tech)

    When ``is_dual_axis`` is False (``style_tech=False`` or ``style_major is None``),
    ``mid_* == pos_*`` so callers collapse cleanly to standard 2-branch CFG.
    """

    pos_tokens: list[str]
    mid_tokens: list[str]
    uncond_tokens: list[str]
    pos_ids: list[int]
    mid_ids: list[int]
    uncond_ids: list[int]
    is_dual_axis: bool
    is_identical: bool


class PrefixVocab:
    """Canonical Decoder-only prefix conditioning vocabulary (v4.0/v4.2 77-tok or v4.3 78-tok hierarchical)."""

    def __init__(
        self,
        tokens: Sequence[str] | None = None,
        *,
        vocab_version: str = "v4.2",
    ) -> None:
        if tokens is not None:
            tok_tuple = tuple(str(t) for t in tokens)
        elif str(vocab_version) in ("v4.3", "v4.4"):
            tok_tuple = _canonical_prefix_tokens_v43()
        else:
            tok_tuple = _canonical_prefix_tokens()
        if not tok_tuple or tok_tuple[0] != PAD_TOKEN:
            raise ValueError(f"PrefixVocab must start with {PAD_TOKEN!r} at index 0")
        if len(set(tok_tuple)) != len(tok_tuple):
            raise ValueError("PrefixVocab contains duplicate tokens")
        self._tokens: tuple[str, ...] = tok_tuple
        self._tok2id: dict[str, int] = {tok: idx for idx, tok in enumerate(tok_tuple)}
        self._is_v43: bool = "major:stream" in self._tok2id

    @property
    def is_hierarchical(self) -> bool:
        return self._is_v43

    @classmethod
    def for_version(cls, frontend_version: str) -> PrefixVocab:
        return cls(vocab_version="v4.3" if str(frontend_version) in ("v4.3", "v4.4") else "v4.2")

    @property
    def tokens(self) -> tuple[str, ...]:
        return self._tokens

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @property
    def pad_id(self) -> int:
        return 0

    def to_list(self) -> list[str]:
        return list(self._tokens)

    @classmethod
    def from_tokens(cls, tokens: Sequence[str]) -> PrefixVocab:
        return cls(tokens=tokens)

    def token_to_id(self, token: str) -> int:
        if token not in self._tok2id:
            raise KeyError(f"Unknown prefix token {token!r}")
        return self._tok2id[token]

    def id_to_token(self, token_id: int) -> str:
        idx = int(token_id)
        if idx < 0 or idx >= len(self._tokens):
            raise IndexError(f"Prefix token id {idx} out of range [0, {len(self._tokens)})")
        return self._tokens[idx]

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        return [self.token_to_id(t) for t in tokens]

    def decode_ids(self, ids: Sequence[int]) -> list[str]:
        return [self.id_to_token(int(i)) for i in ids]

    @staticmethod
    def format_dan_token(dan_tier: str) -> str:
        tier = str(dan_tier).strip().lower()
        if tier.startswith("dan:"):
            tier = tier[4:]
        if tier not in _VALID_DAN_SET:
            raise ValueError(f"Unknown dan_tier={dan_tier!r}; expected one of {DAN_TIERS}")
        return f"dan:{tier}"

    @staticmethod
    def format_sunny_token(sunny_sr: float) -> str:
        val = float(sunny_sr)
        if not math.isfinite(val):
            raise ValueError(f"sunny_sr must be finite, got {sunny_sr!r}")
        # Round to nearest 0.25 and clamp strictly to [2.00, 12.00]
        quant = round(val * 4.0) / 4.0
        clamped = min(SUNNY_MAX_SR, max(SUNNY_MIN_SR, quant))
        return f"sunny:{clamped:.2f}"

    def format_diff_token(self, diff_token: str | None) -> str:
        if diff_token is None:
            return DIFF_UNK_TOKEN
        tok = str(diff_token).strip().lower()
        if not tok or tok == DIFF_UNK_TOKEN:
            return DIFF_UNK_TOKEN
        if tok.startswith("dan:"):
            return self.format_dan_token(tok[4:])
        if tok.startswith("sunny:"):
            raw = tok[6:]
            try:
                val = float(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid sunny diff token {diff_token!r}") from exc
            return self.format_sunny_token(val)
        raise ValueError(
            f"Invalid diff_token={diff_token!r}; expected 'dan:<tier>', 'sunny:<sr>', or 'diff:unk'"
        )

    @staticmethod
    def format_rc_mode_token(rc_ln_mode: str) -> str:
        raw = str(rc_ln_mode).strip().lower()
        if raw in ("pure_rice", RC_MODE_PURE_RICE):
            return RC_MODE_PURE_RICE
        if raw in ("deco_ln_only", RC_MODE_DECO_LN_ONLY):
            return RC_MODE_DECO_LN_ONLY
        raise ValueError(
            f"Invalid rc_ln_mode={rc_ln_mode!r}; expected 'pure_rice' or 'deco_ln_only'"
        )

    @staticmethod
    def format_pr_polarity_token(pr_polarity: str = PR_POL_POS) -> str:
        raw = str(pr_polarity).strip().lower()
        if raw in ("pos", PR_POL_POS):
            return PR_POL_POS
        if raw in ("neg", PR_POL_NEG):
            return PR_POL_NEG
        raise ValueError(f"Invalid pr_polarity={pr_polarity!r}; expected 'pr_pol:pos' or 'pr_pol:neg'")

    @classmethod
    def flip_pr_polarity(cls, pr_polarity: str) -> str:
        tok = cls.format_pr_polarity_token(pr_polarity)
        return PR_POL_NEG if tok == PR_POL_POS else PR_POL_POS

    @staticmethod
    def normalize_style_tags(style_tags: Sequence[str] | None) -> tuple[str, ...]:
        if not style_tags:
            return ()
        seen: set[str] = set()
        out: list[str] = []
        for raw in style_tags:
            tag = str(raw).strip().lower()
            if tag.startswith("style:"):
                tag = tag[6:]
            if tag == "unk":
                continue
            if tag not in _VALID_STYLE_SET:
                raise ValueError(f"Unknown style tag {raw!r}; expected subset of {STYLE_TAGS}")
            if tag not in seen:
                seen.add(tag)
                out.append(tag)
        return tuple(out)

    def sample_diff_token(
        self,
        dan_tier: str | None,
        sunny_sr: float | None,
        *,
        rng: np.random.Generator | random.Random | None = None,
    ) -> str:
        """Sample ``dan:<tier>`` vs ``sunny:<bin>`` 50/50 when both are present."""
        has_dan = dan_tier is not None and str(dan_tier).strip() != ""
        has_sunny = sunny_sr is not None and math.isfinite(float(sunny_sr))
        if has_dan and has_sunny:
            if _rand_uniform(rng) < 0.5:
                return self.format_dan_token(str(dan_tier))
            return self.format_sunny_token(float(sunny_sr))  # type: ignore[arg-type]
        if has_dan:
            return self.format_dan_token(str(dan_tier))
        if has_sunny:
            return self.format_sunny_token(float(sunny_sr))  # type: ignore[arg-type]
        return DIFF_UNK_TOKEN

    def build_prefix_tokens(
        self,
        diff_token: str | None,
        rc_ln_mode: str,
        pr_polarity: str = PR_POL_POS,
        style_tags: Sequence[str] | None = (),
    ) -> list[str]:
        """Build canonical v4.0/v4.2 prefix token list ``[DIFF, RC_MODE, PR_POL, *STYLES]``."""
        if self._is_v43:
            raise ValueError(
                "Legacy build_prefix_tokens() cannot be used with v4.3 hierarchical PrefixVocab; "
                "use build_hierarchical_prefix_tokens()"
            )
        diff_tok = self.format_diff_token(diff_token)
        rc_tok = self.format_rc_mode_token(rc_ln_mode)
        pr_tok = self.format_pr_polarity_token(pr_polarity)
        norm_styles = self.normalize_style_tags(style_tags)
        style_toks = [f"style:{t}" for t in norm_styles] if norm_styles else [STYLE_UNK_TOKEN]
        return [diff_tok, rc_tok, pr_tok, *style_toks]

    @staticmethod
    def _parse_hierarchical_from_tokens(style_tags: Sequence[str] | None) -> StyleCondition:
        """Parse hierarchical tokens ('major:jacks', 'sub:minijacks', 'style:tech') into StyleCondition."""
        if not style_tags:
            return StyleCondition()
        major: str | None = None
        subtype: str | None = None
        tech = False
        for raw in style_tags:
            t = str(raw).strip().lower()
            if not t or t in ("unk", STYLE_UNK_TOKEN):
                continue
            if t.startswith("major:"):
                val = t[6:]
                if major is not None and major != val:
                    raise ValueError(f"Multiple conflicting style_majors: {major!r} vs {val!r}")
                major = val
            elif t.startswith("sub:"):
                val = t[4:]
                if subtype is not None and subtype != val:
                    raise ValueError(f"Multiple conflicting style_subtypes: {subtype!r} vs {val!r}")
                subtype = val
            elif t in ("tech", STYLE_TECH_TOKEN):
                tech = True
            elif t in _VALID_MAJOR_SET:
                if major is not None and major != t:
                    raise ValueError(f"Multiple conflicting style_majors: {major!r} vs {t!r}")
                major = t
            elif t in _VALID_SUBTYPE_SET:
                if subtype is not None and subtype != t:
                    raise ValueError(f"Multiple conflicting style_subtypes: {subtype!r} vs {t!r}")
                subtype = t
            else:
                raise ValueError(f"Unknown v4.3 hierarchical style token: {raw!r}")
        return validate_style_condition(major, subtype, tech)

    def build_hierarchical_prefix_tokens(
        self,
        diff_token: str | None,
        rc_ln_mode: str,
        *,
        style_major: str | None = None,
        style_subtype: str | None = None,
        style_tech: bool = False,
        pr_polarity: str = PR_POL_POS,
    ) -> list[str]:
        """Build v4.3 hierarchical prefix tokens (never emits orphan sub: without major:)."""
        if not self._is_v43:
            raise ValueError("build_hierarchical_prefix_tokens requires PrefixVocab(vocab_version='v4.3')")
        diff_tok = self.format_diff_token(diff_token)
        rc_tok = self.format_rc_mode_token(rc_ln_mode)
        pr_tok = self.format_pr_polarity_token(pr_polarity)
        cond = validate_style_condition(style_major, style_subtype, style_tech)
        if cond.is_auto:
            return [diff_tok, rc_tok, pr_tok, STYLE_UNK_TOKEN]
        st: list[str] = []
        if cond.major is not None:
            st.append(f"major:{cond.major}")
        if cond.subtype is not None:
            st.append(f"sub:{cond.subtype}")
        if cond.tech:
            st.append(STYLE_TECH_TOKEN)
        return [diff_tok, rc_tok, pr_tok, *st]

    def apply_hierarchical_training_dropout(
        self,
        diff_token: str | None,
        rc_ln_mode: str,
        *,
        style_major: str | None = None,
        style_subtype: str | None = None,
        style_tech: bool = False,
        pr_polarity: str = PR_POL_POS,
        rng: np.random.Generator | random.Random | None = None,
        p_diff_drop: float = DEFAULT_P_DIFF_DROP,
        p_style_drop_all: float = DEFAULT_V43_P_STYLE_DROP_ALL,
        p_sub_drop: float = DEFAULT_V43_P_SUB_DROP,
        p_tech_drop: float = DEFAULT_V43_P_TECH_DROP,
        p_tech_only: float | None = None,
    ) -> list[str]:
        """Apply v4.3 hierarchical dropout with asymmetric p_tech_only anti-dilution (never emits orphan sub:)."""
        if not self._is_v43:
            raise ValueError("apply_hierarchical_training_dropout requires PrefixVocab(vocab_version='v4.3')")
        diff_tok = self.format_diff_token(diff_token)
        if _rand_uniform(rng) < float(p_diff_drop):
            diff_tok = DIFF_UNK_TOKEN
        rc_tok = self.format_rc_mode_token(rc_ln_mode)
        pr_tok = self.format_pr_polarity_token(pr_polarity)

        cond = validate_style_condition(style_major, style_subtype, style_tech)
        if cond.is_auto or _rand_uniform(rng) < float(p_style_drop_all):
            return [diff_tok, rc_tok, pr_tok, STYLE_UNK_TOKEN]

        # Asymmetric p_tech_only prevents stream/minitrills from monopolizing standalone style:tech
        if p_tech_only is None:
            if cond.major == "stream" and cond.subtype == "minitrills":
                eff_p_tech_only = 0.08
            elif cond.major == "jacks" or (cond.major == "chordstream" and cond.subtype == "handstream"):
                eff_p_tech_only = 0.25
            else:
                eff_p_tech_only = 0.15
        else:
            eff_p_tech_only = float(p_tech_only)

        if cond.tech and _rand_uniform(rng) < eff_p_tech_only:
            return [diff_tok, rc_tok, pr_tok, STYLE_TECH_TOKEN]

        st: list[str] = []
        if cond.major is not None:
            st.append(f"major:{cond.major}")
            if cond.subtype is not None and _rand_uniform(rng) >= float(p_sub_drop):
                st.append(f"sub:{cond.subtype}")
            if cond.tech and _rand_uniform(rng) >= float(p_tech_drop):
                st.append(STYLE_TECH_TOKEN)
        elif cond.tech:
            st.append(STYLE_TECH_TOKEN)

        if not st:
            st = [STYLE_UNK_TOKEN]
        return [diff_tok, rc_tok, pr_tok, *st]

    def build_hierarchical_cfg_prefix_pair(
        self,
        diff_token: str | None,
        rc_ln_mode: str,
        *,
        style_major: str | None = None,
        style_subtype: str | None = None,
        style_tech: bool = False,
        negative_style_major: str | None = None,
        negative_style_tech: bool = False,
        pr_polarity: str = PR_POL_POS,
    ) -> CFGPrefixPair:
        """Build v4.3 CFG pair (default neg = [style:unk]; optional low-level negative major/tech supported)."""
        pos_cond = validate_style_condition(style_major, style_subtype, style_tech)
        neg_cond = validate_style_condition(negative_style_major, None, negative_style_tech)
        if pos_cond.major is not None and neg_cond.major is not None and pos_cond.major == neg_cond.major:
            raise ValueError(f"positive and negative style_major must be disjoint; both={pos_cond.major!r}")
        if pos_cond.tech and neg_cond.tech:
            raise ValueError("positive and negative style_tech cannot both be True")

        pos_tokens = self.build_hierarchical_prefix_tokens(
            diff_token,
            rc_ln_mode,
            style_major=pos_cond.major,
            style_subtype=pos_cond.subtype,
            style_tech=pos_cond.tech,
            pr_polarity=pr_polarity,
        )
        neg_tokens = self.build_hierarchical_prefix_tokens(
            diff_token,
            rc_ln_mode,
            style_major=neg_cond.major,
            style_subtype=None,
            style_tech=neg_cond.tech,
            pr_polarity=pr_polarity,
        )
        pos_ids = self.encode_tokens(pos_tokens)
        neg_ids = self.encode_tokens(neg_tokens)
        return CFGPrefixPair(
            pos_tokens=pos_tokens,
            neg_tokens=neg_tokens,
            pos_ids=pos_ids,
            neg_ids=neg_ids,
            is_identical=(pos_ids == neg_ids),
        )

    def build_dual_axis_tech_cfg_prefixes(
        self,
        diff_token: str | None,
        rc_ln_mode: str,
        *,
        style_major: str | None = None,
        style_subtype: str | None = None,
        style_tech: bool = False,
        negative_style_major: str | None = None,
        negative_style_tech: bool = False,
        pr_polarity: str = PR_POL_POS,
    ) -> DualAxisCFGPrefixes:
        """Build 3-branch Dual-Axis Tech CFG prefixes (degenerates to 2-branch when non-tech or no major)."""
        pair = self.build_hierarchical_cfg_prefix_pair(
            diff_token,
            rc_ln_mode,
            style_major=style_major,
            style_subtype=style_subtype,
            style_tech=style_tech,
            negative_style_major=negative_style_major,
            negative_style_tech=negative_style_tech,
            pr_polarity=pr_polarity,
        )
        pos_cond = validate_style_condition(style_major, style_subtype, style_tech)
        is_dual = bool(pos_cond.tech and pos_cond.major is not None)
        if is_dual:
            mid_tokens = self.build_hierarchical_prefix_tokens(
                diff_token,
                rc_ln_mode,
                style_major=pos_cond.major,
                style_subtype=pos_cond.subtype,
                style_tech=False,
                pr_polarity=pr_polarity,
            )
            mid_ids = self.encode_tokens(mid_tokens)
        else:
            mid_tokens = list(pair.pos_tokens)
            mid_ids = list(pair.pos_ids)
        return DualAxisCFGPrefixes(
            pos_tokens=pair.pos_tokens,
            mid_tokens=mid_tokens,
            uncond_tokens=pair.neg_tokens,
            pos_ids=pair.pos_ids,
            mid_ids=mid_ids,
            uncond_ids=pair.neg_ids,
            is_dual_axis=is_dual,
            is_identical=(pair.is_identical and not is_dual),
        )

    def apply_training_dropout(
        self,
        diff_token: str | None,
        rc_ln_mode: str,
        pr_polarity: str = PR_POL_POS,
        style_tags: Sequence[str] | None = (),
        *,
        rng: np.random.Generator | random.Random | None = None,
        p_diff_drop: float = DEFAULT_P_DIFF_DROP,
        p_style_drop_all: float = DEFAULT_P_STYLE_DROP_ALL,
        p_style_drop_each: float = DEFAULT_P_STYLE_DROP_EACH,
    ) -> list[str]:
        """Apply §3.3 training dropout (``rc_mode`` & ``pr_pol`` are NEVER dropped)."""
        if self._is_v43:
            raise ValueError(
                "Legacy apply_training_dropout() cannot be used with v4.3 hierarchical PrefixVocab; "
                "use apply_hierarchical_training_dropout()"
            )
        diff_tok = self.format_diff_token(diff_token)
        if _rand_uniform(rng) < float(p_diff_drop):
            diff_tok = DIFF_UNK_TOKEN

        rc_tok = self.format_rc_mode_token(rc_ln_mode)
        pr_tok = self.format_pr_polarity_token(pr_polarity)

        norm_styles = self.normalize_style_tags(style_tags)
        if not norm_styles or _rand_uniform(rng) < float(p_style_drop_all):
            kept_styles: tuple[str, ...] = ()
        else:
            kept_styles = tuple(
                tag for tag in norm_styles if _rand_uniform(rng) >= float(p_style_drop_each)
            )
        style_toks = [f"style:{t}" for t in kept_styles] if kept_styles else [STYLE_UNK_TOKEN]
        return [diff_tok, rc_tok, pr_tok, *style_toks]

    def build_cfg_prefix_pair(
        self,
        diff_token: str | None,
        rc_ln_mode: str,
        style_tags: Sequence[str] | None = (),
        negative_style_tags: Sequence[str] | None = (),
        *,
        pr_polarity: str = PR_POL_POS,
    ) -> CFGPrefixPair:
        """Build paired pos/neg CFG prefix sequences holding diff/rc_mode/pr_pol identical."""
        if self._is_v43:
            pos_cond = self._parse_hierarchical_from_tokens(style_tags)
            neg_cond = self._parse_hierarchical_from_tokens(negative_style_tags)
            if neg_cond.subtype is not None:
                raise ValueError(
                    f"negative_style_tags cannot include a subtype ({neg_cond.subtype!r}) in v4.3; "
                    "pass major and/or tech only"
                )
            return self.build_hierarchical_cfg_prefix_pair(
                diff_token,
                rc_ln_mode,
                style_major=pos_cond.major,
                style_subtype=pos_cond.subtype,
                style_tech=pos_cond.tech,
                negative_style_major=neg_cond.major,
                negative_style_tech=neg_cond.tech,
                pr_polarity=pr_polarity,
            )
        pos_styles = self.normalize_style_tags(style_tags)
        neg_styles = self.normalize_style_tags(negative_style_tags)
        overlap = set(pos_styles).intersection(neg_styles)
        if overlap:
            raise ValueError(
                f"style_tags and negative_style_tags must be disjoint; overlap={sorted(overlap)}"
            )

        pos_tokens = self.build_prefix_tokens(diff_token, rc_ln_mode, pr_polarity, pos_styles)
        neg_tokens = self.build_prefix_tokens(diff_token, rc_ln_mode, pr_polarity, neg_styles)
        pos_ids = self.encode_tokens(pos_tokens)
        neg_ids = self.encode_tokens(neg_tokens)
        return CFGPrefixPair(
            pos_tokens=pos_tokens,
            neg_tokens=neg_tokens,
            pos_ids=pos_ids,
            neg_ids=neg_ids,
            is_identical=(pos_ids == neg_ids),
        )

    @staticmethod
    def should_short_circuit_cfg(
        pos_ids: Sequence[int],
        neg_ids: Sequence[int],
        cfg_scale: float,
    ) -> bool:
        """Return True when Decoder CFG collapses cleanly to a single 1x pass."""
        return float(cfg_scale) == 1.0 or list(pos_ids) == list(neg_ids)

    def pad_prefix_batch(
        self,
        id_seqs: Sequence[Sequence[int]],
        *,
        device: str | torch.device | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Pad variable-length prefix ID sequences -> ``(prefix_ids, non_pad_mask)``."""
        if not id_seqs:
            raise ValueError("id_seqs must be non-empty")
        max_len = max(len(seq) for seq in id_seqs)
        if max_len <= 0:
            raise ValueError("Prefix sequences must be non-empty")
        bsz = len(id_seqs)
        ids = torch.full((bsz, max_len), self.pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        for b, seq in enumerate(id_seqs):
            n = len(seq)
            if n > 0:
                ids[b, :n] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[b, :n] = True
        return ids, mask


# ---------------------------------------------------------------------------
# Strict Post-CFG Blending & Dtype-Safe Legality Masking (§3.3)
# ---------------------------------------------------------------------------


def dtype_mask_value(dtype: torch.dtype) -> float:
    """Return dtype-safe finite mask fill: ``-1e4`` for ``fp16``, ``-1e9`` for ``fp32/bf16/fp64``."""
    if dtype == torch.float16:
        return -1e4
    return -1e9


def build_dual_axis_tech_cfg_prefixes(
    vocab: PrefixVocab,
    diff_token: str | None,
    rc_ln_mode: str,
    *,
    style_major: str | None = None,
    style_subtype: str | None = None,
    style_tech: bool = False,
    negative_style_major: str | None = None,
    negative_style_tech: bool = False,
    pr_polarity: str = PR_POL_POS,
) -> DualAxisCFGPrefixes:
    """Module-level convenience wrapper around ``PrefixVocab.build_dual_axis_tech_cfg_prefixes``."""
    return vocab.build_dual_axis_tech_cfg_prefixes(
        diff_token,
        rc_ln_mode,
        style_major=style_major,
        style_subtype=style_subtype,
        style_tech=style_tech,
        negative_style_major=negative_style_major,
        negative_style_tech=negative_style_tech,
        pr_polarity=pr_polarity,
    )


def blend_cfg_logits(
    pos_logits: Tensor,
    neg_logits: Tensor | None,
    cfg_scale: float,
) -> Tensor:
    """Blend RAW unmasked style-bearing discrete logits: ``neg + w * (pos - neg)``.

    MUST be invoked strictly BEFORE applying legality masks so ``(-inf) - (-inf) = NaN``
    is structurally impossible.
    """
    w = float(cfg_scale)
    if neg_logits is None or w == 1.0:
        return pos_logits
    return neg_logits + w * (pos_logits - neg_logits)


def blend_dual_axis_cfg_logits(
    pos_logits: Tensor,
    mid_logits: Tensor,
    uncond_logits: Tensor,
    cfg_scale: float,
    tech_cfg_scale: float,
) -> Tensor:
    """Factorized Dual-Axis Tech CFG blending strictly BEFORE legality masking.

    ``logits = uncond + cfg_scale * (mid - uncond) + tech_cfg_scale * (pos - mid)``.
    """
    return (
        uncond_logits
        + float(cfg_scale) * (mid_logits - uncond_logits)
        + float(tech_cfg_scale) * (pos_logits - mid_logits)
    )


def apply_legality_mask(logits: Tensor, legal_mask: Tensor) -> Tensor:
    """Apply dtype-safe legality mask (``-1e4`` fp16 / ``-1e9`` fp32/bf16) strictly AFTER CFG."""
    mask_val = dtype_mask_value(logits.dtype)
    return logits.masked_fill(~legal_mask.to(device=logits.device, dtype=torch.bool), mask_val)


def __getattr__(name: str) -> Any:  # pragma: no cover
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_P_DIFF_DROP",
    "DEFAULT_P_STYLE_DROP_ALL",
    "DEFAULT_P_STYLE_DROP_EACH",
    "DEFAULT_V43_P_STYLE_DROP_ALL",
    "DEFAULT_V43_P_SUB_DROP",
    "DEFAULT_V43_P_TECH_DROP",
    "DEFAULT_V44_P_TECH_DROP",
    "DIFF_UNK_TOKEN",
    "PAD_TOKEN",
    "PR_POL_NEG",
    "PR_POL_POS",
    "RC_MODE_DECO_LN_ONLY",
    "RC_MODE_PURE_RICE",
    "STYLE_TECH_TOKEN",
    "STYLE_UNK_TOKEN",
    "SUNNY_BINS",
    "SUNNY_MAX_SR",
    "SUNNY_MIN_SR",
    "SUNNY_STEP_SR",
    "CFGPrefixPair",
    "DualAxisCFGPrefixes",
    "PrefixVocab",
    "apply_legality_mask",
    "blend_cfg_logits",
    "blend_dual_axis_cfg_logits",
    "build_dual_axis_tech_cfg_prefixes",
    "dtype_mask_value",
]
