"""Đánh giá bộ lọc phạm vi câu hỏi: python -m scripts.evaluate_domain → results/domain_eval.json"""
import json

from app.agents import KnowledgeAgent
from app.config import RESULTS
from app.knowledge import KnowledgeEngine
from scripts.evaluate import RETRIEVAL_SET


def run():
    agent = KnowledgeAgent(KnowledgeEngine())
    data = json.loads((RESULTS.parent / 'data/domain_questions.json').read_text(encoding='utf-8'))
    out = {'note': data['note']}
    for part in ('dev', 'test'):
        out[part] = {}
        for kind in ('in', 'out'):
            res = [(q, agent.run(q)) for q in data[part][kind]]
            answered = [q for q, r in res if r['sources'] or r['graphrag']['sources']]
            wrong = [q for q, _ in res if (q in answered) != (kind == 'in')]
            out[part][kind] = {'n': len(res), 'with_sources': len(answered), 'wrong': wrong}
    hits = sum(bool({r['id'] for r in agent.engine.retrieve(q, 3)} & exp) for q, exp in RETRIEVAL_SET)
    out['hit_at_3'] = {'hits': hits, 'n': len(RETRIEVAL_SET)}
    (RESULTS / 'domain_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    run()
