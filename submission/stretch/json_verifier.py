"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (sau khi bỏ whitespace hai đầu) là đúng một object JSON,
có đúng một khóa "net_quantity" với giá trị kiểu int (không nhận bool, float, chuỗi,
NaN/Infinity), không có khóa trùng, và giá trị bằng đáp án chuẩn C0.
"""

import json
import re

_CANONICAL_INT = re.compile(r"(?:0|-?[1-9][0-9]*)")


class DuplicateKeyError(ValueError):
    pass


def _reject_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise DuplicateKeyError(f"Khóa trùng: {keys}")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng số JSON không hợp lệ: {name}")


def parse_net_quantity(text: str) -> int | None:
    """Trả net_quantity (int) nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant)
    except ValueError:  # gồm JSONDecodeError và DuplicateKeyError
        return None
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if type(value) is not int:  # loại bool (True là int con), float, str, None
        return None
    return value


def verify_json(text: str, answer: str) -> float:
    """1.0 khi JSON đúng hợp đồng và net_quantity bằng answer chuẩn C0, ngược lại 0.0."""
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
