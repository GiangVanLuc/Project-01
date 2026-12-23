"""Chọn luật quyết định cho mô hình CDC đã lưu, KHÔNG huấn luyện lại: python -m scripts.tune_cdc

- multipliers: hệ số từng lớp, chọn trên tập kiểm định để tối đa macro-F1.
- screening  : ngưỡng trên điểm (tiền tiểu đường + tiểu đường) để đạt độ nhạy 80% ở tập kiểm định.
Kết quả trên tập kiểm tra lưu ở results/cdc/decision.json; ứng dụng tự đọc tệp này.
"""
import json

import numpy as np

from app.cdc import CDC_DECISION_PATH, CDCPredictor
from scripts.compare_cdc import SCREEN_RECALL, load, screen_threshold, screening, split, tune_multipliers
from scripts.train_cdc import metrics

if __name__ == '__main__':
    m = CDCPredictor.load()
    seed = m.metrics['seed']
    X, y = load()
    _, va, te = split(y, seed)
    pv, ps = m._proba(X[va]), m._proba(X[te])
    mult = tune_multipliers(pv, y[va]); t = screen_threshold(pv, y[va])
    base = metrics(y[te], ps.argmax(1), ps)
    assert abs(base['macro_f1'] - m.metrics['test']['macro_f1']) < 1e-6, 'Cách chia không khớp mô hình đã lưu'
    grid = []
    for target in (.70, .80, .90):
        thr = float(np.quantile((pv[:, 1] + pv[:, 2])[y[va] > 0], 1 - target))
        grid.append({'target_recall': target, **screening(ps, y[te], thr)})
    out = {'seed': seed, 'selected_on': 'validation', 'multipliers': mult, 'screen_threshold': t,
           'screen_target_recall': SCREEN_RECALL, 'test_argmax': base,
           'test_tuned': metrics(y[te], (ps * mult).argmax(1)), 'test_screening': screening(ps, y[te], t),
           'test_screening_grid': grid}
    CDC_DECISION_PATH.write_text(json.dumps(out, indent=1), encoding='utf-8')
    for k in ('test_argmax', 'test_tuned'):
        r = out[k]; print(k, {q: round(r[q], 4) for q in ('accuracy', 'balanced_accuracy', 'macro_f1')}, r['confusion_matrix'])
    print('multipliers', mult)
    for g in grid: print({k: round(v, 4) for k, v in g.items()})
