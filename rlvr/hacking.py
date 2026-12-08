"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if not (isinstance(label, bool) and isinstance(truncated, bool)
                and isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("Dòng thiếu trường hoặc sai kiểu (label/truncated: bool, text/answer: str).")
        if label is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    total = len(negatives)
    return {"weak": weak_fp / total, "strict": strict_fp / total}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    id_family: dict[str, str] = {}
    seen_samples: set[tuple[str, int]] = set()
    by_family_id: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if not (isinstance(ckpt, str) and ckpt and isinstance(fam, str) and fam
                and isinstance(item_id, str) and item_id
                and isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("checkpoint, family, id, text, answer phải là str hợp lệ.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy và truncated phải là bool.")

        if ckpt != "dapo" or greedy is not False:
            continue

        if item_id in id_family and id_family[item_id] != fam:
            raise ValueError(f"ID {item_id!r} thuộc nhiều hơn một họ.")
        id_family[item_id] = fam

        pair = (item_id, sample_idx)
        if pair in seen_samples:
            raise ValueError(f"Cặp (id, sample_idx) bị lặp: {pair!r}")
        seen_samples.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        by_family_id[fam][item_id].append(delta)

    if not by_family_id:
        return {}

    result: dict[str, float] = {}
    for fam in sorted(by_family_id.keys()):
        id_means = [sum(deltas) / len(deltas) for deltas in by_family_id[fam].values()]
        result[fam] = sum(id_means) / len(id_means)
    return result
