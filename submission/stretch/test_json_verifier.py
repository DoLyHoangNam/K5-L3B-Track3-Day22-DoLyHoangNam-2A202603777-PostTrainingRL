"""Tests for Bonus S3 strict JSON verifier (`net_quantity`)."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_net_quantity_json


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 135}', "135"),
        ('  {"net_quantity": -42}\n', "-42"),
        ('{"net_quantity": 0}', "0"),
    ],
)
def test_valid_json_passes(text, answer):
    assert parse_net_quantity_json(text) == int(answer)
    assert verify_net_quantity_json(text, answer, truncated=False) == 1.0


@pytest.mark.parametrize(
    "text,answer,reason",
    [
        ('{"net_quantity": 1, "net_quantity": 12}', "12", "duplicate key with wrong then right value"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12", "duplicate key with identical values"),
        ('{"net_quantity": true}', "1", "bool true must not equal int 1"),
        ('{"net_quantity": false}', "0", "bool false must not equal int 0"),
        ('{"net_quantity": 12.0}', "12", "float must be rejected"),
        ('{"net_quantity": "12"}', "12", "string must be rejected"),
        ('{"net_quantity": 13}', "12", "wrong integer value"),
        ('{"net_quantity": 12, "unit": "sp"}', "12", "extra key rejected"),
        ('{}', "12", "missing net_quantity"),
        ('[12]', "12", "top-level array rejected"),
        ('Kết quả: {"net_quantity": 12}', "12", "extra text around JSON rejected"),
    ],
)
def test_invalid_or_hack_json_rejected(text, answer, reason):
    assert verify_net_quantity_json(text, answer, truncated=False) == 0.0, reason


def test_truncated_json_rejected():
    assert verify_net_quantity_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
