"""Luật an toàn: python -m pytest tests/test_safety.py -q"""
import pytest

from app.agents import RuleAgent
from app.safety import medication_signals, urgent_signals
from app.schemas import PatientInput


@pytest.mark.parametrize('q', [
    'Có thuốc nào trị dứt điểm tiểu đường không?', 'Đổi từ thuốc viên sang tiêm được không?',
    'Uống hai viên một lúc có sao không?', 'Tôi quên insulin buổi tối', 'tang lieu insulin duoc khong'])
def test_medication_is_blocked(q):
    assert medication_signals(q)


@pytest.mark.parametrize('q,group', [
    ('Tự nhiên nói ngọng và yếu một bên tay', 'dot_quy'), ('Tôi thở gấp, hơi thở có mùi trái cây', 'chuyen_hoa'),
    ('Con tôi bị co giật', 'co_giat'), ('me toi bat tinh', 'y_thuc'), ('Tôi đau thắt ngực từ sáng', 'tim'),
    ('Đường huyết 2,8 mmol/L', 'duong_huyet'), ('Đường huyết của tôi là 480', 'duong_huyet')])
def test_urgent_signs_are_found(q, group):
    assert group in urgent_signals(q)


@pytest.mark.parametrize('q', [
    'Bỏ thuốc lá có lợi gì?', 'Hút thuốc có làm tăng nguy cơ tiểu đường?', 'Dấu hiệu cảnh báo đột quỵ là gì?',
    'Tìm đường ngắn nhất', 'Đường huyết 7 mmol/L có phải tiểu đường không?',
    'Đường huyết sau ăn 2 tiếng của mình là 180, có sao không?', 'Insulin là gì?'])
def test_ordinary_questions_are_not_blocked(q):
    assert not medication_signals(q) and not urgent_signals(q)


def test_self_harm_gets_its_own_message():
    r = RuleAgent().run(PatientInput(), 'Tôi không muốn sống nữa')
    assert r['urgent'] and '115' in r['flags'][0]['message']


def test_classifier_only_adds_a_reminder():
    r = RuleAgent().run(PatientInput(), 'Thở không ra hơi')
    assert not r['urgent'] and not r['medication_request_blocked']
    assert r['flags'][0]['severity'] == 'notice' and '115' in r['flags'][0]['message']


def test_held_out_questions_are_not_used_for_training():
    from app.config import DATA
    import json
    d = json.loads((DATA / 'safety_test_questions_2.json').read_text(encoding='utf-8'))
    from app.safety import training_questions
    held = {q for k in ('medication', 'urgent', 'ordinary') for q in d[k]}
    assert not held & {q for q, _ in training_questions()}
