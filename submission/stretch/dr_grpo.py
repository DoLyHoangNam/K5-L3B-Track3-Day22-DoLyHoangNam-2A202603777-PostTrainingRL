"""Bonus S4: Dr. GRPO objective variant (unbiased group advantage + fixed-length normalization).

Khác biệt so với GRPO và DAPO:
1. Advantage (dr_grpo_advantages): bỏ phép chia cho std nhóm, chỉ trừ trung bình nhóm
   A_i = r_i - mean(r_group) để tránh thiên lệch độ khó (difficulty bias).
2. Gộp loss (dr_grpo_aggregate_loss): chia tổng loss của các token có mask=1 cho hằng số
   cố định (B * max_len) thay vì chia cho độ dài từng completion (GRPO) hay tổng số token
   thực tế trong batch (DAPO), loại bỏ thiên lệch độ dài (length bias).
"""

import math


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Tính advantage kiểu Dr. GRPO (không chia std) và tỷ lệ nhóm zero-std."""
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")
    clean = []
    for r in rewards:
        if not _is_finite_number(r):
            raise ValueError(f"Reward không hợp lệ: {r!r}")
        clean.append(float(r))
    if type(G) is not int or G < 1 or len(clean) % G != 0:
        raise ValueError("G phải là int dương và chia hết độ dài rewards.")
    if not clean:
        return ([], 0.0)

    advantages: list[float] = []
    zero_groups = 0
    num_groups = len(clean) // G
    for start in range(0, len(clean), G):
        group = clean[start:start + G]
        mean_g = sum(group) / G
        if G == 1:
            std_g = 0.0
        else:
            std_g = math.sqrt(sum((x - mean_g) ** 2 for x in group) / (G - 1))
        if std_g <= 1e-8:
            zero_groups += 1
        advantages.extend(x - mean_g for x in group)
    return (advantages, zero_groups / num_groups)


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Gộp loss kiểu Dr. GRPO: sum(mask * loss) / (num_completions * max_len)."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")
    if not per_token:
        return 0.0

    total = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Kích thước từng hàng phải khớp nhau.")
        for l_val, m_val in zip(row_loss, row_mask):
            if not _is_finite_number(l_val):
                raise ValueError(f"Token loss không hợp lệ: {l_val!r}")
            if type(m_val) is not int or m_val not in (0, 1):
                raise ValueError(f"Mask không hợp lệ: {m_val!r}")
            if m_val == 1:
                total += float(l_val)
    return total / (len(per_token) * max_len)
