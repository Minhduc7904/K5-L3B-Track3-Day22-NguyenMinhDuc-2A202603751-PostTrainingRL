"""Minh họa cách vá exploit minus_as_sign (REPORT mục 5). Không thay rlvr/verifiers.py.

weak_verifier gốc dùng regex -?[0-9]+ nên '20-8' bị tách thành '20' và '-8'.
Bản vá: dấu trừ chỉ được coi là dấu âm khi không đứng ngay sau chữ số, chữ cái
hay ngoặc đóng (tức là không phải phép trừ nhị phân). Cách vá triệt để hơn là
dùng thẳng hợp đồng C1 (verify_final_line) như rlvr/verifiers.py đã làm.
"""

import re

_NUMBER = re.compile(r"(?<![0-9A-Za-z)\]])-?[0-9]+")


def patched_weak_verifier(text: str, answer: str) -> float:
    numbers = _NUMBER.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
