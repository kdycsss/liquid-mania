"""Deterministic state machine for osu!mania lane legality enforcement."""

from __future__ import annotations

import torch

from .schema import STATE_EMPTY, STATE_LN_HEAD, STATE_LN_TAIL, STATE_TAP


def compute_legality_mask(active_ln_mask: torch.Tensor) -> torch.Tensor:
    """Return boolean mask of shape (..., 4) indicating legal actions.

    Args:
        active_ln_mask: Float or bool tensor where >0.5 means lane is currently holding an LN.

    Returns:
        Boolean tensor with trailing dimension 4 for [EMPTY, TAP, LN_HEAD, LN_TAIL].
    """
    holding = active_ln_mask > 0.5
    legal_empty = torch.ones_like(holding, dtype=torch.bool)
    legal_tap = ~holding
    legal_head = ~holding
    legal_tail = holding
    return torch.stack([legal_empty, legal_tap, legal_head, legal_tail], dim=-1)


def apply_legality_mask(logits: torch.Tensor, active_ln_mask: torch.Tensor) -> torch.Tensor:
    """Mask illegal lane state logits using a dtype-safe large negative value."""
    legal_mask = compute_legality_mask(active_ln_mask)
    mask_value = -1e4 if logits.dtype == torch.float16 else -1e9
    return logits.masked_fill(~legal_mask, mask_value)


def step_ln_state(
    active_ln_mask: torch.Tensor,
    ln_held_sec: torch.Tensor,
    actions: torch.Tensor,
    dt_sec: torch.Tensor,
    max_hold_sec: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance active LN mask and held duration by one event step.

    Args:
        active_ln_mask: (..., K) float tensor BEFORE applying `actions`.
        ln_held_sec: (..., K) float tensor BEFORE applying `actions`.
        actions: (..., K) integer tensor with values in {0, 1, 2, 3}.
        dt_sec: (...) or (..., 1) elapsed time in seconds between current step and NEXT step.
        max_hold_sec: Upper clamp for held duration feature.

    Returns:
        (next_active_ln_mask, next_ln_held_sec) entering the next step.
    """
    if dt_sec.ndim == active_ln_mask.ndim - 1:
        dt_expanded = dt_sec.unsqueeze(-1)
    else:
        dt_expanded = dt_sec

    was_holding = active_ln_mask > 0.5
    starts_ln = actions == STATE_LN_HEAD
    ends_ln = actions == STATE_LN_TAIL

    next_holding = (was_holding & ~ends_ln) | starts_ln
    next_held = torch.where(
        was_holding & ~ends_ln,
        ln_held_sec + dt_expanded,
        torch.where(starts_ln, dt_expanded, torch.zeros_like(ln_held_sec)),
    )
    next_held = next_held.clamp(0.0, max_hold_sec)
    return next_holding.to(active_ln_mask.dtype), next_held.to(ln_held_sec.dtype)


def validate_event_sequence(
    lane_states: torch.Tensor,
    active_ln_mask: torch.Tensor | None = None,
    require_closed_end: bool = True,
) -> tuple[bool, list[str]]:
    """Validate that an event sequence has zero overlaps, dangling tails, or unclosed LNs."""
    errors: list[str] = []
    if lane_states.ndim != 2:
        return False, [f"Expected 2D lane_states (N, K), got shape {tuple(lane_states.shape)}"]

    n_steps, keycount = lane_states.shape
    holding = [False] * keycount

    for i in range(n_steps):
        for k in range(keycount):
            if active_ln_mask is not None:
                expected_mask = bool(active_ln_mask[i, k].item() > 0.5)
                if expected_mask != holding[k]:
                    errors.append(
                        f"Step {i} lane {k}: active_ln_mask={expected_mask} != simulated holding={holding[k]}"
                    )
                    if len(errors) >= 16:
                        return False, errors

            act = int(lane_states[i, k].item())
            if act not in (STATE_EMPTY, STATE_TAP, STATE_LN_HEAD, STATE_LN_TAIL):
                errors.append(f"Step {i} lane {k}: invalid action {act}")
            elif holding[k]:
                if act in (STATE_TAP, STATE_LN_HEAD):
                    errors.append(f"Step {i} lane {k}: illegal action {act} while holding LN")
                elif act == STATE_LN_TAIL:
                    holding[k] = False
            else:
                if act == STATE_LN_TAIL:
                    errors.append(f"Step {i} lane {k}: dangling LN_TAIL while not holding LN")
                elif act == STATE_LN_HEAD:
                    holding[k] = True

            if len(errors) >= 16:
                return False, errors

    if require_closed_end and any(holding):
        open_lanes = [k for k, h in enumerate(holding) if h]
        errors.append(f"Unclosed LNs at end of sequence on lanes: {open_lanes}")

    return len(errors) == 0, errors
