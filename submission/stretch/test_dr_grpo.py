"""Hand-worked numerical tests for Bonus S4 (Dr. GRPO vs GRPO vs DAPO)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_advantage_hand_worked():
    """So sánh tính tay: rewards = [1, 0, 0, 1], G = 4.

    - GRPO chia std mẫu (sqrt(1/3) + 1e-4) -> ±0.86587543
    - Dr. GRPO không chia std -> mean = 0.5 -> [+0.5, -0.5, -0.5, +0.5]
    """
    rewards = [1.0, 0.0, 0.0, 1.0]
    dr_adv, dr_zero = dr_grpo_advantages(rewards, G=4)
    grpo_adv, grpo_zero = group_advantages(rewards, G=4, scale="group")
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert dr_zero == 0.0 and grpo_zero == 0.0
    # Với nhóm khó hơn [1, 0, 0, 0]: GRPO phóng đại |A| lên 1.500 (vì std = 0.5),
    # trong khi Dr. GRPO giữ nguyên hiệu thưởng thuần [+0.75, -0.25, -0.25, -0.25].
    hard_dr, _ = dr_grpo_advantages([1.0, 0.0, 0.0, 0.0], G=4)
    hard_grpo, _ = group_advantages([1.0, 0.0, 0.0, 0.0], G=4, scale="group")
    assert hard_dr == pytest.approx([0.75, -0.25, -0.25, -0.25])
    assert hard_grpo[0] == pytest.approx(0.75 / (0.5 + 1e-4), abs=1e-6)
    assert grpo_adv[0] != dr_adv[0]


def test_dr_grpo_zero_std_group():
    adv, zero_frac = dr_grpo_advantages([1.1, 1.1, 1.1, 1.1], G=4)
    assert adv == [0.0, 0.0, 0.0, 0.0]
    assert zero_frac == 1.0


def test_dr_grpo_aggregate_loss_hand_worked():
    """Ví dụ tính tay trên 2 completion có độ dài khác nhau:
    per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask      = [[1],    [1,   1,   1,   0  ]]
    max_len   = 4

    - GRPO:    ((-1/1) + (3/3)) / 2 = 0.0
    - DAPO:    (-1 + 1 + 1 + 1) / 4 = 0.5
    - Dr.GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    """
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
