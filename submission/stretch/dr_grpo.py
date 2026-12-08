"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai nguồn thiên lệch của GRPO:
  1. Chia advantage cho std nhóm: nhóm gần như đồng điểm (std nhỏ) bị phóng đại.
     Dr. GRPO chỉ trừ trung bình nhóm (tương đương group_advantages(scale="none")).
  2. Chia loss mỗi completion cho độ dài của chính nó: completion sai mà dài bị phạt nhẹ
     hơn trên mỗi token, nên model có xu hướng viết dài khi sai. Dr. GRPO chia tổng loss
     cho một hằng số (số completion × max_completion_length), không phụ thuộc độ dài.
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss token được giữ chia cho len(per_token) * max_len (hằng số)."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    # Dùng aggregate_loss để kiểm hình dạng và mask; giá trị DAPO * số token = tổng loss.
    aggregate_loss(per_token, mask, "dapo")
    if not per_token:
        return 0.0
    for row in per_token:
        if len(row) > max_len:
            raise ValueError("Completion dài hơn max_len.")
    total = math.fsum(loss for row, flags in zip(per_token, mask)
                      for loss, flag in zip(row, flags) if flag == 1)
    return total / (len(per_token) * max_len)
