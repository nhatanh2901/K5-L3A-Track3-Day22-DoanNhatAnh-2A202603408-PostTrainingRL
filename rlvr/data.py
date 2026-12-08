"""Split tasks and calibrate offline group sampling."""

import json
import math
from collections import defaultdict

from .prompting import prompt_hash


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+-*()":
            if ch == "-" and (not tokens or tokens[-1][0] in {"OP", "LPAREN"}):
                # Unary minus must be immediately followed by an ASCII digit
                if i + 1 < n and "0" <= expr[i + 1] <= "9":
                    j = i + 1
                    while j < n and "0" <= expr[j] <= "9":
                        j += 1
                    tokens.append(("INT", expr[i:j]))
                    i = j
                    continue
                raise ValueError("Dấu âm một ngôi phải liền trước literal số nguyên.")
            kind = "LPAREN" if ch == "(" else ("RPAREN" if ch == ")" else "OP")
            tokens.append((kind, ch))
            i += 1
            continue
        if "0" <= ch <= "9":
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("INT", expr[i:j]))
            i = j
            continue
        raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_expr() -> str:
        node = parse_term()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] in {"+", "-"}:
            op = tokens[pos][1]
            _advance()
            right = parse_term()
            if op == "+" and right < node:
                node, right = right, node
            node = f"({node}{op}{right})"
        return node

    def parse_term() -> str:
        node = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] == "*":
            _advance()
            right = parse_factor()
            if right < node:
                node, right = right, node
            node = f"({node}*{right})"
        return node

    def parse_factor() -> str:
        if pos >= len(tokens):
            raise ValueError("Thiếu toán hạng.")
        kind, val = tokens[pos]
        if kind == "INT":
            _advance()
            return str(int(val))
        if kind == "LPAREN":
            _advance()
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != "RPAREN":
                raise ValueError("Thiếu ngoặc đóng.")
            _advance()
            return inner
        raise ValueError(f"Token không mong đợi: {val!r}")

    def _advance() -> None:
        nonlocal pos
        pos += 1

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Còn token dư ở cuối biểu thức.")
    return result


_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("rows và heldout_families không hợp lệ.")
    heldout_set = set(heldout_families)
    if any(not isinstance(f, str) or not f for f in heldout_set):
        raise ValueError("heldout_families chứa phần tử không hợp lệ.")

    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("prompt phải là list không rỗng.")
        if split not in _SPLIT_PRIORITY:
            raise ValueError("split không hợp lệ.")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split not in {"train_pool", "dev"}:
                raise ValueError("Họ ngoài heldout_families phải có split train_pool hoặc dev.")
            target_split = split

        fp = expr_fingerprint(expr)
        try:
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dữ liệu dòng không tuần tự hóa được thành JSON.") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_json)
        prepared.append((sort_key, row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for _, row, target_split, p_hash, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    p_f = float(p)
    if G == 1 or p_f == 0.0 or p_f == 1.0:
        return 1.0
    return float(p_f ** G + (1.0 - p_f) ** G)


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    seen_ids: set[str] = set()
    validated: list[dict] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id or row_id in seen_ids:
            raise ValueError("id thiếu, rỗng hoặc trùng lặp.")
        if not isinstance(family, str) or not family:
            raise ValueError("family thiếu hoặc rỗng.")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row:
            n_val = row["n"]
            if not _is_int(n_val) or n_val != 8:
                raise ValueError("Trường n nếu có phải bằng 8.")
        seen_ids.add(row_id)
        validated.append(row)
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    rows = _validate_passrates(passrates)
    eligible = [row for row in rows if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if len(eligible) < n:
        raise ValueError("Không đủ dòng đạt điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = defaultdict(list)
    for row in eligible:
        by_family[row["family"]].append(row["id"])

    families = sorted(by_family.keys())
    indices = {fam: 0 for fam in families}
    selected: list[str] = []
    while len(selected) < n:
        progressed = False
        for fam in families:
            idx = indices[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                indices[fam] = idx + 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    rows = _validate_passrates(passrates)
    by_id = {row["id"]: row["c"] for row in rows}

    seen_req: set[str] = set()
    probs: list[float] = []
    for req_id in ids:
        if not isinstance(req_id, str) or not req_id or req_id in seen_req or req_id not in by_id:
            raise ValueError(f"ID không hợp lệ, trùng hoặc thiếu: {req_id!r}")
        seen_req.add(req_id)
        probs.append(zero_std_prob(by_id[req_id] / 8.0, G))

    if not probs:
        return 0.0
    return sum(probs) / len(probs)
