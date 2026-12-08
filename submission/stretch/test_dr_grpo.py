"""Test S4 với ví dụ tính tay. Chạy: python -m pytest submission/stretch -q

Ví dụ 1 (advantage), nhóm reward [1, 0, 0, 1], G = 4:
  mean = 0.5  ->  Dr. GRPO: [0.5, -0.5, -0.5, 0.5]
  GRPO chia thêm cho std mẫu sqrt(1/3) ≈ 0.57735 (+1e-4) -> ±0.86588.
  Nhóm [1, 1, 1, 0.9]: mean = 0.975, std mẫu = 0.05.
    Dr. GRPO: [0.025, 0.025, 0.025, -0.075]
    GRPO:     [0.025/0.0501, ..., -0.075/0.0501] ≈ [0.499, 0.499, 0.499, -1.497]
  -> GRPO khuếch đại chênh lệch nhỏ (chỉ do format/phạt độ dài) lên gần 20 lần.

Ví dụ 2 (gộp loss), per_token [[-1], [1, 1, 1, 5]], mask [[1], [1, 1, 1, 0]], max_len = 4:
  GRPO:     mean(-1/1, 3/3)            = 0.0
  DAPO:     (-1 + 1 + 1 + 1) / 4       = 0.5
  Dr. GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 0.25
"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate


def test_advantage_hand_example():
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]


def test_grpo_amplifies_small_std_but_dr_grpo_does_not():
    dr = dr_grpo_advantages([1, 1, 1, 0.9], 4)
    grpo, _ = group_advantages([1, 1, 1, 0.9], 4)
    assert dr == pytest.approx([0.025, 0.025, 0.025, -0.075])
    assert grpo == pytest.approx([0.499, 0.499, 0.499, -1.497], abs=1e-3)


def test_aggregate_hand_example():
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_aggregate(tokens, mask, 4) == 0.25


def test_length_independent_weight():
    # Cùng loss mỗi token = 1: GRPO cho mọi completion trọng số 1 bất kể dài ngắn,
    # Dr. GRPO cho completion dài đóng góp tỷ lệ thuận với số token.
    short, long = [[1.0]], [[1.0] * 4]
    assert aggregate_loss(short, [[1]], "grpo") == aggregate_loss(long, [[1] * 4], "grpo") == 1.0
    assert dr_grpo_aggregate(short, [[1]], 4) == 0.25
    assert dr_grpo_aggregate(long, [[1] * 4], 4) == 1.0


def test_empty_and_bad_args():
    assert dr_grpo_aggregate([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0] * 5], [[1] * 5], 4)
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1.0]], [[1]], 0)
