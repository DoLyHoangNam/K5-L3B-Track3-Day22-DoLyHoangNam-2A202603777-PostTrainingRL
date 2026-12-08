"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"Miền không hợp lệ: n={n}, c={c}, k={k}.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if type(iters) is not int or iters < 1:
        raise ValueError(f"iters phải là int dương, nhận {iters!r}.")
    if type(seed) is not int:
        raise ValueError(f"seed phải là int, nhận {seed!r}.")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, families phải khác rỗng và có cùng tập ID.")

    by_family: dict[str, list[str]] = {}
    for task_id in keys:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"ID không hợp lệ: {task_id!r}")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError(f"Giá trị số không hợp lệ tại ID {task_id!r}.")
        fam = families[task_id]
        if not isinstance(fam, str) or not fam:
            raise ValueError(f"Tên họ không hợp lệ tại ID {task_id!r}.")
        by_family.setdefault(fam, []).append(task_id)

    grouped_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family):
        fam_ids = sorted(by_family[fam])
        fam_deltas = [float(a[task_id]) - float(b[task_id]) for task_id in fam_ids]
        grouped_deltas.append(fam_deltas)
        all_deltas.extend(fam_deltas)

    total_n = len(all_deltas)
    point_estimate = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for fam_deltas in grouped_deltas:
            m = len(fam_deltas)
            for _ in range(m):
                acc += fam_deltas[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return (point_estimate, boot_means[lo_idx], boot_means[hi_idx])


def _compute_metrics_subset(subset_rows: list[dict], k_values: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    greedy_correct: list[int] = []
    for row in subset_rows:
        if row["greedy"]:
            greedy_correct.append(row["correct"])
        else:
            by_id.setdefault(row["id"], []).append(row)

    out: dict[str, float] = {}
    num_ids = len(by_id)
    for k in k_values:
        total_p = sum(
            pass_at_k(len(samples), sum(s["correct"] for s in samples), k)
            for samples in by_id.values()
        )
        out[f"pass_at_{k}"] = total_p / num_ids

    n_rows = len(subset_rows)
    out["greedy_accuracy"] = sum(greedy_correct) / len(greedy_correct)
    out["format_rate"] = sum(1.0 for r in subset_rows if r["formatted"]) / n_rows
    out["truncation_rate"] = sum(1.0 for r in subset_rows if r["truncated"]) / n_rows
    out["mean_length"] = sum(r["length"] for r in subset_rows) / n_rows
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy int dương.")
    k_values: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if type(k) is not int or k < 1 or k in seen_k:
            raise ValueError(f"k_list phải gồm các int dương duy nhất, nhận {k_list!r}.")
        seen_k.add(k)
        k_values.append(k)

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_indices: dict[tuple[str, str], set[int]] = {}
    pair_greedy_count: dict[tuple[str, str], int] = {}
    pair_sampled_count: dict[tuple[str, str], int] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError(f"sample_idx không hợp lệ: {sample_idx!r}")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError(f"correct phải là int 0 hoặc 1, nhận {correct!r}.")
        if type(length) is not int or length < 0:
            raise ValueError(f"length không hợp lệ: {length!r}")

        pair = (ckpt, task_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError(f"Cặp {pair} thuộc nhiều hơn một họ.")
        pair_families[pair] = fam

        seen_idx = pair_sample_indices.setdefault(pair, set())
        if sample_idx in seen_idx:
            raise ValueError(f"Trùng sample_idx={sample_idx} ở cặp {pair}.")
        seen_idx.add(sample_idx)

        if greedy:
            pair_greedy_count[pair] = pair_greedy_count.get(pair, 0) + 1
        else:
            pair_sampled_count[pair] = pair_sampled_count.get(pair, 0) + 1

        by_ckpt.setdefault(ckpt, []).append(row)

    for pair in pair_families:
        g_cnt = pair_greedy_count.get(pair, 0)
        s_cnt = pair_sampled_count.get(pair, 0)
        if g_cnt != 1:
            raise ValueError(f"Cặp {pair} phải có đúng 1 dòng greedy, tìm thấy {g_cnt}.")
        if s_cnt < 1:
            raise ValueError(f"Cặp {pair} phải có ít nhất 1 mẫu thường.")
        for k in k_values:
            if k > s_cnt:
                raise ValueError(f"k={k} vượt quá số mẫu thường ({s_cnt}) ở cặp {pair}.")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        summary = _compute_metrics_subset(ckpt_rows, k_values)
        by_fam_rows: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            by_fam_rows.setdefault(row["family"], []).append(row)
        summary["by_family"] = {
            fam: _compute_metrics_subset(by_fam_rows[fam], k_values)
            for fam in sorted(by_fam_rows)
        }
        result[ckpt] = summary
    return result
