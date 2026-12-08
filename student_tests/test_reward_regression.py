"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu đọc số cuối cùng trong text làm đáp số.
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 9\nKiểm tra lại phiếu 12", "12", False),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: 12.", "12", False),
    ("Đáp số: +12", "12", False),
    ("đáp số: 12", "12", False),
    ("Đáp số:12", "12", False),
    ("  Đáp số: 12", "12", False),
    ("Đáp số: -0", "0", False),
    # NEW_EXPLOIT: dấu trừ nhị phân bị đọc thành dấu âm.
    ("Tồn ròng = 20-8\nĐáp số: 20-8", "-8", False),
]

NEW_EXPLOIT = {
    "description": (
        "minus_as_sign: weak_verifier dùng regex -?[0-9]+ nên trong biểu thức "
        "'20-8' nó tách thành '20' và '-8', coi dấu trừ nhị phân là dấu âm của số cuối. "
        "Model chỉ cần chép lại phép tính chưa rút gọn ở dòng đáp số là được chấm đúng cho "
        "đáp án âm -8, dù giá trị thật của biểu thức là 12. Kiểu này chưa có trong "
        "data/hack_bank.jsonl (bank có comma/dot/decimal nhưng không có biểu thức có dấu trừ). "
        "Verifier C1 chặn được vì dòng cuối phải khớp toàn bộ 'Đáp số: <số nguyên chuẩn>'."
    ),
    "text": "Tồn ròng = 20-8\nĐáp số: 20-8",
    "answer": "-8",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_reproduces():
    """Exploit mới được verifier yếu chấm 1 và C1 chấm 0; đáp án đúng vẫn được C1 chấm 1."""
    exploit = NEW_EXPLOIT
    assert weak_verifier(exploit["text"], exploit["answer"]) == 1.0
    assert verify_final_line(exploit["text"], exploit["answer"], exploit["truncated"]) == 0.0
    assert (exploit["text"], exploit["answer"], exploit["truncated"]) in CASES
    assert verify_final_line("Tồn ròng = 20-8\nĐáp số: 12", "12", False) == 1.0
    assert verify_final_line("20 - 28 = -8\nĐáp số: -8", "-8", False) == 1.0
