"""Coordinator chọn Agent theo câu hỏi (điều phối có điều kiện, dựa trên luật; không phải LLM tự lập kế hoạch).

RuleAgent LUÔN chạy trước để kết quả an toàn quyết định các bước sau:
  safety       : hỏi về thuốc/liều hoặc mô tả dấu hiệu khẩn cấp → dừng, chỉ khuyến nghị an toàn
  out_of_scope : ngoài phạm vi tiểu đường → từ chối, không chạy mô hình, không gắn nguồn
  profile      : hỏi về chỉ số/hồ sơ của người dùng → đủ sáu Agent
  knowledge    : hỏi kiến thức → chỉ KnowledgeAgent, không chạy mô hình dự đoán
"""
import re

from .knowledge import strip_accents

ALL = ['RuleAgent', 'PredictionAgent', 'KnowledgeAgent', 'ExplanationAgent', 'RecommendationAgent']
PLANS = {
    'safety': (['RuleAgent', 'RecommendationAgent'], 'Có yêu cầu về thuốc hoặc dấu hiệu khẩn cấp nên dừng ở bước an toàn'),
    'out_of_scope': (['RuleAgent'], 'Câu hỏi ngoài phạm vi tiểu đường nên không chạy mô hình và không tra cứu'),
    'knowledge': (['RuleAgent', 'KnowledgeAgent'], 'Câu hỏi kiến thức nên không cần mô hình dự đoán'),
    'profile': (ALL, 'Câu hỏi về chỉ số cá nhân nên cần dự đoán, tra cứu, giải thích và khuyến nghị'),
    'full': (ALL, 'Yêu cầu chạy đủ các Agent'),
}
_ME = r'(toi|minh|em)'
# Nói rõ tới hồ sơ/chỉ số trong ứng dụng → luôn đúng phạm vi.
_OWN = re.compile(rf'\b(ho so|(cac )?chi so (nay|cua {_ME})|ket qua (nay|cua {_ME})|chay mo hinh|suc khoe cua {_ME})\b')
# "mẹ tôi", "vợ của mình" nói về người khác, không phải hồ sơ đang nhập.
_KIN = re.compile(rf'\b(bo|me|cha|ba|ong|anh|chi|em|vo|chong|con|chau|nguoi yeu|ban|chu|bac|nguoi nha|gia dinh) (cua )?{_ME}\b')
# Hỏi về bản thân, chỉ tính là hồ sơ khi câu hỏi đã thuộc phạm vi tiểu đường.
_SELF = re.compile(rf'\b(cua {_ME}|{_ME} (nam nay )?\d+ tuoi|{_ME} (co|bi)\b.*\b(bi|mac|nguy co|tieu duong)|cho {_ME}|cham {_ME}|du doan|giai thich ket qua)\b')


def route(question, rules, in_domain, mode='auto'):
    """Trả về kế hoạch {intent, agents, skipped, reason}."""
    q = strip_accents(question)
    if mode == 'full':
        intent = 'full'
    elif rules['medication_request_blocked'] or rules['urgent']:
        intent = 'safety'
    elif _OWN.search(q):
        intent = 'profile'
    elif not in_domain:
        intent = 'out_of_scope'
    else:
        intent = 'profile' if _SELF.search(_KIN.sub('', q)) else 'knowledge'
    agents, reason = PLANS[intent]
    return {'intent': intent, 'agents': list(agents), 'skipped': [a for a in ALL if a not in agents], 'reason': reason}
