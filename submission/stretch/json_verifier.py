"""Bonus S3: Strict JSON verifier for `net_quantity` output.

Chặn:
- Khóa trùng (duplicate keys) bằng `object_pairs_hook`.
- Giá trị kiểu `bool` (`true`/`false`), `float`, `str`, `null`, mảng/object.
- Khóa thừa hoặc thiếu khóa `net_quantity`.
- Completion bị cắt (`truncated=True`) hoặc sai giá trị đáp án.
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_net_quantity_json(text: str) -> int | None:
    """Parse chuỗi JSON chuẩn có đúng một khóa `net_quantity` kiểu int (không phải bool)."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Trả 1.0 nếu JSON hợp lệ, không bị cắt và `net_quantity` khớp `answer` chuẩn C0."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or not _CANONICAL_INT_RE.match(answer):
        return 0.0
    value = parse_net_quantity_json(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
