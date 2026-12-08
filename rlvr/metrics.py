"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Phải thỏa 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, families phải có cùng tập ID khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[str]] = defaultdict(list)
    for item_id in sorted(a.keys()):
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("ID phải là str khác rỗng.")
        if not _is_finite(a[item_id]) or not _is_finite(b[item_id]):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        fam = families[item_id]
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ phải là str khác rỗng.")
        by_family[fam].append(item_id)

    sorted_families = sorted(by_family.keys())
    deltas_by_family: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted_families:
        fam_deltas = [float(a[i]) - float(b[i]) for i in by_family[fam]]
        deltas_by_family.append(fam_deltas)
        all_deltas.extend(fam_deltas)

    point_est = sum(all_deltas) / len(all_deltas)

    rng = random.Random(seed)
    boot_means: list[float] = []
    total_n = len(all_deltas)
    for _ in range(iters):
        total = 0.0
        for fam_deltas in deltas_by_family:
            m = len(fam_deltas)
            for _ in range(m):
                total += fam_deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_stats(group_rows: list[dict], k_list: tuple[int, ...]) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in group_rows:
        by_id[r["id"]].append(r)

    pass_sums = {k: 0.0 for k in k_list}
    greedy_correct_sum = 0
    greedy_count = 0
    for id_rows in by_id.values():
        normal = [r for r in id_rows if not r["greedy"]]
        greedy = [r for r in id_rows if r["greedy"]]
        n = len(normal)
        c = sum(r["correct"] for r in normal)
        for k in k_list:
            pass_sums[k] += pass_at_k(n, c, k)
        greedy_correct_sum += sum(r["correct"] for r in greedy)
        greedy_count += len(greedy)

    num_ids = len(by_id)
    total_rows = len(group_rows)
    stats = {f"pass_at_{k}": pass_sums[k] / num_ids for k in k_list}
    stats["greedy_accuracy"] = greedy_correct_sum / greedy_count
    stats["format_rate"] = sum(1 for r in group_rows if r["formatted"]) / total_rows
    stats["truncation_rate"] = sum(1 for r in group_rows if r["truncated"]) / total_rows
    stats["mean_length"] = sum(r["length"] for r in group_rows) / total_rows
    return stats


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
    try:
        k_tuple = tuple(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là dãy int dương.") from exc
    if not k_tuple or any(not _is_int(k) or k <= 0 for k in k_tuple) or len(set(k_tuple)) != len(k_tuple):
        raise ValueError("k_list phải gồm các int dương duy nhất.")

    if not rows:
        return {}

    max_k = max(k_tuple)
    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_families: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [normal, greedy]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (isinstance(ckpt, str) and ckpt and isinstance(fam, str) and fam and isinstance(item_id, str) and item_id):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, item_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError("Mỗi cặp (checkpoint, id) chỉ thuộc một họ.")
        pair_families[pair] = fam

        if sample_idx in pair_samples[pair]:
            raise ValueError("Trùng sample_idx trong cặp (checkpoint, id).")
        pair_samples[pair].add(sample_idx)

        if greedy:
            pair_counts[pair][1] += 1
        else:
            pair_counts[pair][0] += 1

        by_ckpt[ckpt].append(row)

    for pair, (n_normal, n_greedy) in pair_counts.items():
        if n_greedy != 1 or n_normal < 1 or max_k > n_normal:
            raise ValueError(f"Cặp {pair} sai số lượng mẫu thường/greedy hoặc nhỏ hơn max(k_list).")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        summary = _compute_stats(ckpt_rows, k_tuple)
        by_fam_rows: dict[str, list[dict]] = defaultdict(list)
        for r in ckpt_rows:
            by_fam_rows[r["family"]].append(r)
        summary["by_family"] = {
            fam: _compute_stats(by_fam_rows[fam], k_tuple)
            for fam in sorted(by_fam_rows.keys())
        }
        result[ckpt] = summary
    return result
