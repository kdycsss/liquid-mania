from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from liquid_mania.protocol import (
    STATE_EMPTY,
    STATE_LN_HEAD,
    STATE_LN_TAIL,
    STATE_TAP,
    apply_legality_mask,
    compute_legality_mask,
    events_to_beatmap,
    step_ln_state,
    validate_event_sequence,
)


def test_legality_mask_values() -> None:
    active = torch.tensor([0.0, 1.0])
    mask = compute_legality_mask(active)
    assert mask.shape == (2, 4)
    assert mask[0].tolist() == [True, True, True, False]
    assert mask[1].tolist() == [True, False, False, True]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_apply_legality_mask_no_nans_across_dtypes(dtype: torch.dtype) -> None:
    logits = torch.randn(4, 7, 4, dtype=dtype, requires_grad=True)
    active = torch.randint(0, 2, (4, 7)).float()
    masked = apply_legality_mask(logits, active)
    probs = F.softmax(masked.float(), dim=-1)
    assert torch.isfinite(probs).all()

    # Sample guaranteed-legal target from legal entries
    legal = compute_legality_mask(active)
    targets = torch.zeros(4, 7, dtype=torch.long)
    for b in range(4):
        for k in range(7):
            targets[b, k] = STATE_LN_TAIL if legal[b, k, STATE_LN_TAIL] else STATE_TAP

    loss = F.cross_entropy(masked.float().view(-1, 4), targets.view(-1))
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_200_step_random_rollout_always_legal() -> None:
    torch.manual_seed(123)
    k = 7
    active = torch.zeros(1, k)
    held = torch.zeros(1, k)
    actions_seq = []
    masks_seq = []

    for i in range(200):
        masks_seq.append(active[0].clone())
        logits = torch.randn(1, k, 4)
        masked = apply_legality_mask(logits, active)
        probs = F.softmax(masked, dim=-1)
        act = torch.multinomial(probs.view(k, 4), num_samples=1).view(1, k)
        actions_seq.append(act[0].clone())
        active, held = step_ln_state(active, held, act, torch.tensor([0.08]))

    lane_states = torch.stack(actions_seq, dim=0)
    active_hist = torch.stack(masks_seq, dim=0)
    ok, errs = validate_event_sequence(lane_states, active_hist, require_closed_end=False)
    assert ok, f"Rollout produced illegal states: {errs}"

    # events_to_beatmap must auto-close any open LNs at end
    ts = torch.arange(100, 100 + 200 * 80, 80, dtype=torch.int32)
    bmap = events_to_beatmap(ts, lane_states, keycount=k, close_open_lns=True)
    assert all(
        (not n.is_ln) or (n.end_time_ms > n.start_time_ms)
        for n in bmap.notes
    )
    assert (lane_states != STATE_EMPTY).any()
