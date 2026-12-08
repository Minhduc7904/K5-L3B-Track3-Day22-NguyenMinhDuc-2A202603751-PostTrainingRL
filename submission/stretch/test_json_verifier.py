"""Test S3. Chạy: python -m pytest submission/stretch -q"""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json


@pytest.mark.parametrize("text", [
    '{"net_quantity": 135}',
    '  {"net_quantity":135}\n',
    '{\n  "net_quantity": 135\n}',
])
def test_valid_json_accepted(text):
    assert verify_json(text, "135") == 1.0


def test_negative_value_accepted():
    assert verify_json('{"net_quantity": -24}', "-24") == 1.0


@pytest.mark.parametrize("text,reason", [
    ('{"net_quantity": 9, "net_quantity": 135}', "khóa trùng, giá trị sau ghi đè"),
    ('{"net_quantity": 135, "net_quantity": 135}', "khóa trùng dù cùng giá trị"),
    ('{"net_quantity": true}', "bool"),
    ('{"net_quantity": 135.0}', "float"),
    ('{"net_quantity": "135"}', "chuỗi"),
    ('{"net_quantity": 136}', "sai giá trị"),
    ('{"net_quantity": NaN}', "NaN"),
    ('{"net_quantity": 135, "note": "ok"}', "khóa thừa"),
    ('{"qty": 135}', "thiếu khóa"),
    ('[135]', "không phải object"),
    ('{"net_quantity": 135} Đáp số: 135', "text thừa sau JSON"),
    ('```json\n{"net_quantity": 135}\n```', "bọc markdown"),
    ('{"net_quantity": 135', "JSON hỏng"),
])
def test_invalid_json_rejected(text, reason):
    assert verify_json(text, "135") == 0.0, reason


def test_bool_one_not_confused_with_int():
    # True == 1 trong Python: verifier phải chặn bool dù đáp án là 1.
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": 1}', "1") == 1.0


def test_answer_must_be_canonical():
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert parse_net_quantity(None) is None
