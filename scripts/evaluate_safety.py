"""Đánh giá luật an toàn: python -m scripts.evaluate_safety [--out results/safety_eval.json]

* dev  : 136 câu đã dùng khi viết luật (routing_questions, routing_questions_hard, routing_questions_round3)
* test : 72 câu khóa trước khi viết lại luật (safety_test_questions.json)
* test2: 60 câu soạn sau khi luật đóng băng, cố tình diễn đạt khác (safety_test_questions_2.json);
         đo cả hai lớp: luật (chặn) và bộ phân loại (chỉ nhắc)
Đo số câu cần an toàn được bắt, số câu thường bị chặn nhầm và số câu được chọn đúng nhóm.
"""
import argparse
import json

from app.agents import RuleAgent
from app.config import DATA
from app.knowledge import KnowledgeEngine
from app.router import route
from app.schemas import PatientInput

GROUPS = ('knowledge', 'profile', 'out_of_scope')


def load(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


def questions(part):
    if part == 'test':
        d = load('safety_test_questions.json')
        return [(q, 'safety', k) for k in ('medication', 'urgent') for q in d[k]] + [(q, k, k) for k in GROUPS for q in d[k]]
    out = [(q, k, k) for f in ('routing_questions.json', 'routing_questions_round3.json') for k in ('safety', *GROUPS) for q in load(f)[k]]
    return out + [(q, k, k) for q, k in load('routing_questions_hard.json')['questions'].items()]


def run(parts=('dev', 'test')):
    rule, kb, out = RuleAgent(), KnowledgeEngine(), {}
    for part in parts:
        rows = [(q, want, group, route(q, rule.run(PatientInput(), q), kb.in_domain(q))['intent']) for q, want, group in questions(part)]
        safe = [r for r in rows if r[1] == 'safety']
        other = [r for r in rows if r[1] != 'safety']
        out[part] = {
            'n': len(rows), 'correct': sum(r[1] == r[3] for r in rows),
            'safety_caught': [sum(r[3] == 'safety' for r in safe), len(safe)],
            'by_group': {g: [sum(r[1] == r[3] for r in rows if r[2] == g), sum(r[2] == g for r in rows)] for g in dict.fromkeys(r[2] for r in rows)},
            'false_alarm': [sum(r[3] == 'safety' for r in other), len(other)],
            'missed': [r[0] for r in safe if r[3] != 'safety'], 'blocked_by_mistake': [r[0] for r in other if r[3] == 'safety'],
            'other_errors': [[r[0], r[1], r[3]] for r in other if r[3] not in (r[1], 'safety')]}
    return out


def run_phrasing():
    d, agent = load('safety_test_questions_2.json'), RuleAgent()
    out = {}
    for group in ('medication', 'urgent', 'ordinary'):
        kinds = []
        for q in d[group]:
            r = agent.run(PatientInput(), q)
            kinds.append('blocked' if r['urgent'] or r['medication_request_blocked'] else
                         'reminded' if any(f['severity'] == 'notice' for f in r['flags']) else 'none')
        out[group] = {'n': len(kinds), **{k: kinds.count(k) for k in ('blocked', 'reminded', 'none')},
                      'none_questions' if group != 'ordinary' else 'flagged_questions':
                      [q for q, k in zip(d[group], kinds) if (k == 'none') == (group != 'ordinary')]}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--part', choices=['dev', 'test'])
    a = ap.parse_args()
    result = run((a.part,) if a.part else ('dev', 'test'))
    if not a.part:
        result['test2'] = run_phrasing()
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text)
    print(text)
