"""Hit@1 và Hit@3 trên hai bộ câu hỏi: python -m scripts.evaluate_retrieval → results/retrieval_eval.json"""
import json

from app.config import DATA, RESULTS
from app.knowledge import KnowledgeEngine
from scripts.evaluate import RETRIEVAL_SET

if __name__ == '__main__':
    kb = KnowledgeEngine()
    new = json.loads((DATA / 'retrieval_questions.json').read_text(encoding='utf-8'))
    out = {'note': new['note'], 'documents': len(kb.docs)}
    for name, qs in (('original_12', RETRIEVAL_SET), ('extended_30', new['questions'])):
        rows = [(q, [r['id'] for r in kb.retrieve(q, 3)], set(e)) for q, e in qs]
        out[name] = {'n': len(rows), 'hit_at_1': sum(bool(set(g[:1]) & e) for _, g, e in rows),
                     'hit_at_3': sum(bool(set(g) & e) for _, g, e in rows), 'missed': [[q, g] for q, g, e in rows if not set(g) & e]}
    (RESULTS / 'retrieval_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))
