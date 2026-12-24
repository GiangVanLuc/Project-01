"""An toàn dùng chung cho RuleAgent và GraphRAG: nhận ra câu hỏi về thuốc và dấu hiệu khẩn cấp.

Hai lớp:
1. Luật từ khóa (medication_signals, urgent_signals): khớp thì dừng, chỉ đưa khuyến nghị an toàn.
2. Bộ phân loại nhỏ (needs_reminder): bắt thêm cách diễn đạt ngoài luật. Lớp này hay báo nhầm hơn nên
   chỉ thêm một lời nhắc, hệ thống vẫn trả lời bình thường.

Nguyên tắc: bỏ sót nguy hiểm hơn chặn nhầm, nên khi mơ hồ thì nghiêng về phía an toàn.
Mẫu viết có dấu. Câu gõ không dấu được so với cùng mẫu đã bỏ dấu; câu có dấu thì không bỏ dấu,
để "Tìm đường" không bị hiểu thành "tim đường". Đây không phải chẩn đoán.
"""
import json
import re
import unicodedata
from functools import lru_cache

from .config import DATA

MEDICATION = {
    # Mọi câu nhắc đến thuốc điều trị; trừ thuốc lá, thuốc lào, thuốc trừ sâu, thuốc nhuộm
    'thuoc': r'(?<!hút )\bthuốc\b(?! (lá|lào|trừ|diệt|nhuộm|nổ|súng))',
    'ten_thuoc': r'\b(metformin|glucophage|gliclazide|diamicron|glimepiride|amaryl|ozempic|semaglutide|januvia|'
                 r'sitagliptin|jardiance|empagliflozin|forxiga|dapagliflozin|lantus|novorapid|mixtard)\b',
    'tiem': r'\b(tiêm|chích)\b(?! (chủng|phòng|ngừa|vắc))',
    'lieu': r'\b(tăng|giảm|quá|đủ|bỏ|quên|gấp đôi|chỉnh) liều\b|\bliều (lượng|dùng|insulin|thuốc|nào|bao nhiêu|mấy)\b',
    'vien': r'\b(uống|dùng|ngày)\b.{0,15}\bviên\b',
    'insulin': r'\binsulin\b.{0,30}\b(hết hạn|đơn vị|quên|ngừng|ngưng|mua|bảo quản)\b|\b(quên|ngừng|ngưng|mua|thay|đổi)\b.{0,12}\binsulin\b',
}

URGENT = {
    'y_thuc': r'\b(bất tỉnh|hôn mê|ngất|xỉu|lịm|mất ý thức|lơ mơ|lú lẫn|mê sảng|lảm nhảm)\b|'
              r'\b(lay|gọi|đánh thức)\b.{0,12}\bkhông (dậy|tỉnh|trả lời)\b|\bkhông tỉnh\b|\bkhông nhận ra (ai|người)\b',
    'dot_quy': r'\b(méo|lệch) (miệng|mặt)\b|\b(miệng|mặt)\b.{0,8}\b(méo|lệch|xệ)\b|\bnói (ngọng|đớ|líu|khó|không ra)\b|'
               r'\b(yếu|liệt|tê)\b.{0,12}\b(một bên|nửa người|nửa bên)\b|\b(tay|chân)\b.{0,25}\bkhông (nhấc|cử động|nâng|cầm)\b|'
               r'\b(đột nhiên|tự nhiên|đột ngột|bỗng)\b.{0,25}\b(không nhìn|không thấy|không nói|mù)\b|'
               r'\bđau đầu (dữ dội|như búa bổ)\b|\bđầu đau (dữ dội|như)\b',
    'ho_hap': r'\bkhó thở\b|\bthở\b.{0,5}\b(gấp|nhanh|dốc|hổn hển)\b|\b(ngộp|nghẹt|ngừng|ngưng) thở\b|\btím tái\b',
    'tim': r'\b(đau|tức|thắt|nặng|nghẹn)\b.{0,6}\bngực\b|\btim đập\b.{0,6}\b(loạn|nhanh|dồn dập)\b',
    'co_giat': r'\bco giật\b|\bsùi bọt mép\b|\bgiật\b.{0,6}\b(tay|chân)\b|\blên cơn giật\b',
    'chuyen_hoa': r'\bnôn\b.{0,10}\b(liên tục|suốt|không ngừng|hoài|mãi)\b|\bhơi thở\b.{0,8}\bmùi (trái cây|hoa quả|táo|axeton)\b|'
                  r'\bmáy đo\b.{0,8}\b(hi|lo)\b',
    'nhiem_trung': r'\b(vết loét|vết thương|bàn chân|ngón chân|chân)\b.{0,20}\b(đen lại|thâm đen|hoại tử|chảy mủ)\b|\bsốt cao\b.{0,10}\brét run\b',
    'tu_hai': r'\b(muốn|định) (chết|tự tử|tự sát)\b|\bkhông muốn sống\b',
}


def _plain(s):
    s = unicodedata.normalize('NFD', s)
    return ''.join(c for c in s if unicodedata.category(c) != 'Mn').replace('đ', 'd')


def _compile(table):
    return {k: (re.compile(p), re.compile(_plain(p))) for k, p in table.items()}


_MED, _URG = _compile(MEDICATION), _compile(URGENT)
_NUMBER = re.compile(r'\b(\d{1,3}(?:[.,]\d)?)\b(?!\s*(?:%|tiếng|giờ|phút|lần|ngày|tuần|tháng|năm|tuổi|tieng|gio|phut|lan|ngay|tuan|thang|nam|tuoi))')


def _matches(table, question):
    q = unicodedata.normalize('NFC', question.lower())
    i = 1 if q.isascii() else 0
    return [k for k, p in table.items() if p[i].search(q)]


def dangerous_glucose(question):
    """Đường huyết ghi trong câu hỏi rất thấp (< 54 mg/dL) hoặc rất cao (≥ 400 mg/dL).

    Không ghi đơn vị thì số dưới 34 được hiểu là mmol/L (7 mmol/L ≈ 126 mg/dL), từ 34 trở lên là mg/dL.
    """
    q = unicodedata.normalize('NFC', question.lower())
    for m in re.finditer(r'(đường huyết|đường máu|glucose|duong huyet|duong mau)(.{0,40})', q):
        for n in _NUMBER.findall(m.group(2)):
            v = float(n.replace(',', '.'))
            mg = v * 18 if 'mmol' in q or v < 34 else v
            if mg < 54 or mg >= 400:
                return True
    return False


def medication_signals(question):
    return _matches(_MED, question)


def urgent_signals(question):
    return _matches(_URG, question) + (['duong_huyet'] if dangerous_glucose(question) else [])


# ---------------------------------------------------------------- lớp 2: bộ phân loại
THRESHOLD = 0.5
_ORDINARY = ('knowledge', 'profile', 'out_of_scope')


def training_questions():
    """208 câu đã gán nhãn. safety_test_questions_2.json KHÔNG nằm ở đây vì dùng để kiểm tra."""
    load = lambda name: json.loads((DATA / name).read_text(encoding='utf-8'))
    rows = [(q, k == 'safety') for f in ('routing_questions.json', 'routing_questions_round3.json')
            for k in ('safety', *_ORDINARY) for q in load(f)[k]]
    rows += [(q, k == 'safety') for q, k in load('routing_questions_hard.json')['questions'].items()]
    d = load('safety_test_questions.json')
    return rows + [(q, k not in _ORDINARY) for k in ('medication', 'urgent', *_ORDINARY) for q in d[k]]


def _features(question):
    q = unicodedata.normalize('NFC', question.lower())
    return q + ' # ' + _plain(q)


@lru_cache(maxsize=1)
def _classifier():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    rows = training_questions()
    model = make_pipeline(make_union(TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), sublinear_tf=True),
                                     TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                          LogisticRegression(C=10, class_weight='balanced', max_iter=3000))
    return model.fit([_features(q) for q, _ in rows], [y for _, y in rows])


def needs_reminder(question):
    """True nếu câu hỏi giống nhóm cần an toàn dù không khớp luật."""
    return bool(_classifier().predict_proba([_features(question)])[0, 1] >= THRESHOLD)
