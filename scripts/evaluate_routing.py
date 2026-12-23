"""Đánh giá việc chọn Agent và thời gian xử lý: python -m scripts.evaluate_routing → results/routing_eval.json"""
import json
import statistics as st
import time

from app.agents import CoordinatorAgent
from app.config import DATA, RESULTS
from app.schemas import AssistantRequest, CDCInput, PatientInput


def run(repeat=5):
    data = json.loads((DATA / 'routing_questions.json').read_text(encoding='utf-8'))
    bot = CoordinatorAgent()
    ask = lambda q, mode: bot.run(AssistantRequest(patient=PatientInput(), cdc=CDCInput(), question=q, routing=mode, response_style='detailed'))
    ask('HbA1c là gì?', 'full')  # làm nóng
    out = {'note': data['note'], 'graph_backend': ask('Triệu chứng tiểu đường?', 'full')['knowledge']['graphrag']['backend'], 'classes': {}}
    for intent in ('knowledge', 'profile', 'safety', 'out_of_scope'):
        wrong, steps, t = [], [], {'auto': [], 'full': []}
        for q in data[intent]:
            r = ask(q, 'auto'); steps.append(len(r['trace']))
            if r['route']['intent'] != intent:
                wrong.append([q, r['route']['intent']])
            for mode in t:
                for _ in range(repeat):
                    t0 = time.perf_counter(); ask(q, mode); t[mode].append((time.perf_counter() - t0) * 1000)
        out['classes'][intent] = {'n': len(data[intent]), 'correct': len(data[intent]) - len(wrong), 'wrong': wrong, 'steps': sorted(set(steps)),
                                  'median_ms_auto': round(st.median(t['auto']), 1), 'median_ms_full': round(st.median(t['full']), 1)}
    out['total'] = {'n': sum(c['n'] for c in out['classes'].values()), 'correct': sum(c['correct'] for c in out['classes'].values())}
    hard = json.loads((DATA / 'routing_questions_hard.json').read_text(encoding='utf-8'))
    wrong = [q for q, e in hard['questions'].items() if ask(q, 'auto')['route']['intent'] != e]
    out['hard'] = {'first_run': hard['first_run'], 'now_correct': len(hard['questions']) - len(wrong), 'n': len(hard['questions']), 'wrong': wrong}
    (RESULTS / 'routing_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    run()
