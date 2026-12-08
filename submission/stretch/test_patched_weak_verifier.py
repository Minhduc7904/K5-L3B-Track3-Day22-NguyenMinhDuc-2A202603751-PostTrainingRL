"""Bản vá chặn exploit mới nhưng vẫn chấm đúng câu trả lời đúng."""

from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import patched_weak_verifier


def test_exploit_blocked_by_patch():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_verifier(text, answer) == 0.0


def test_correct_answers_still_accepted():
    for text, answer in (("Đáp số: 12", "12"),
                         ("20 - 28 = -8\nĐáp số: -8", "-8"),
                         ("48 - 72 = -24\nĐáp số: -24", "-24"),
                         ("Tồn ròng = 20-8\nĐáp số: 12", "12")):
        assert patched_weak_verifier(text, answer) == 1.0
        assert verify_final_line(text, answer, False) == 1.0
