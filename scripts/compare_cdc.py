"""So sánh các mô hình trên dữ liệu thật CDC BRFSS 2015 (3 lớp).

Mỗi seed chia lại dữ liệu 70/15/15 (phân tầng) và huấn luyện 4 mô hình với CÙNG trọng số lớp (căn bậc hai).
Mỗi mô hình được chấm theo hai luật quyết định:
  - argmax : lớp có điểm cao nhất
  - tuned  : argmax_k (m_k * p_k); hệ số m chọn trên tập KIỂM ĐỊNH để tối đa macro-F1
Ngưỡng sàng lọc nhị phân (lớp 1 + lớp 2) cũng chọn trên tập kiểm định. Tập kiểm tra chỉ dùng để báo cáo.

  python -m scripts.compare_cdc --seed 2026            # một seed
  python -m scripts.compare_cdc --seed 2026 --dedup    # bỏ dòng trùng lặp trước khi chia
  python -m scripts.compare_cdc --summary              # gộp thành results/cdc_compare/summary.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from app.cdc import CDC_FEATURES, CDCMLP
from scripts.train_cdc import ROOT, TARGET, metrics

OUT = ROOT / 'results/cdc_compare'
CSV = ROOT / 'data/cdc/diabetes_012_health_indicators_BRFSS2015.csv'
SCREEN_RECALL = .80


def load(dedup=False):
    df = pd.read_csv(CSV)[[TARGET] + CDC_FEATURES]
    if dedup:
        df = df.drop_duplicates()
    return df[CDC_FEATURES].to_numpy('float32'), df[TARGET].to_numpy('int64')


def split(y, seed):
    tr, hold = train_test_split(np.arange(len(y)), test_size=.30, random_state=seed, stratify=y)
    va, te = train_test_split(hold, test_size=.50, random_state=seed, stratify=y[hold])
    return tr, va, te


def sqrt_weights(y):
    n = np.bincount(y, minlength=3).astype(float)
    w = np.sqrt(n.sum() / (3 * n))
    return w / w.mean()


def fit_mlp(xt, yt, xv, yv, w, seed):
    """Cùng quy trình với scripts/train_cdc.py."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    m = CDCMLP(xt.shape[1])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(m.parameters(), lr=.001, weight_decay=1e-4)
    X, Y, V = torch.tensor(xt), torch.tensor(yt), torch.tensor(xv)
    best, state, wait = 0., None, 0
    for _ in range(35):
        m.train()
        for ids in torch.randperm(len(X)).split(512):
            opt.zero_grad(set_to_none=True)
            crit(m(X[ids]), Y[ids]).backward(); opt.step()
        m.eval()
        with torch.inference_mode():
            f = f1_score(yv, m(V).argmax(1).numpy(), average='macro', zero_division=0)
        if f > best + .0002:
            best, wait = f, 0; state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 8:
                break
    m.load_state_dict(state); m.eval()

    def proba(x):
        with torch.inference_mode():
            return torch.softmax(m(torch.tensor(x)), -1).numpy()
    return proba


def macro_f1_fast(y, pred):
    c = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    return float(np.mean(2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1)))


def tune_multipliers(p, y):
    """Lưới logarit cho (m1, m2), m0 = 1; tối đa macro-F1 trên tập kiểm định."""
    best = (macro_f1_fast(y, p.argmax(1)), 1., 1.)
    for m1 in np.geomspace(.5, 8, 33):
        for m2 in np.geomspace(.5, 3, 25):
            f = macro_f1_fast(y, (p * [1, m1, m2]).argmax(1))
            if f > best[0]:
                best = (f, float(m1), float(m2))
    return [1., best[1], best[2]]


def screen_threshold(p, y):
    """Ngưỡng cao nhất trên điểm p1+p2 vẫn đạt độ nhạy ≥ 80% ở tập kiểm định."""
    return float(np.quantile((p[:, 1] + p[:, 2])[y > 0], 1 - SCREEN_RECALL))


def screening(p, y, t):
    s, pos = p[:, 1] + p[:, 2], y > 0
    hit = s >= t
    return {'threshold': t, 'recall': float(hit[pos].mean()), 'specificity': float((~hit)[~pos].mean()),
            'precision': float(pos[hit].mean()), 'recall_prediabetes': float(hit[y == 1].mean()),
            'recall_diabetes': float(hit[y == 2].mean()), 'roc_auc': float(roc_auc_score(pos, s)),
            'avg_precision': float(average_precision_score(pos, s)), 'prevalence': float(pos.mean())}


def run(seed, dedup, threads):
    torch.set_num_threads(threads)
    X, y = load(dedup)
    tr, va, te = split(y, seed)
    sc = StandardScaler().fit(X[tr])
    xt, xv, xs = (sc.transform(X[i]).astype('float32') for i in (tr, va, te))
    yt, yv, ys = y[tr], y[va], y[te]
    w = sqrt_weights(yt); sw = w[yt]
    fits = {
        'logreg': lambda: LogisticRegression(max_iter=1000).fit(xt, yt, sample_weight=sw).predict_proba,
        'random_forest': lambda: RandomForestClassifier(300, min_samples_leaf=20, n_jobs=threads, random_state=seed)
        .fit(xt, yt, sample_weight=sw).predict_proba,
        'hist_gb': lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=.05, early_stopping=True,
                                                          random_state=seed).fit(xt, yt, sample_weight=sw).predict_proba,
        'mlp': lambda: fit_mlp(xt, yt, xv, yv, w, seed),
    }
    res = {'seed': seed, 'dedup': dedup, 'n': len(y), 'counts': np.bincount(y).tolist(), 'models': {}}
    for name, fit in fits.items():
        t0 = time.time(); proba = fit(); pv, ps = proba(xv), proba(xs)
        mult = tune_multipliers(pv, yv); auc1 = float(roc_auc_score(ys == 1, ps[:, 1]))
        res['models'][name] = {
            'argmax': metrics(ys, ps.argmax(1), ps), 'tuned': metrics(ys, (ps * mult).argmax(1)),
            'multipliers': mult, 'auc_prediabetes': auc1,
            'screening': screening(ps, ys, screen_threshold(pv, yv)),
            'val_macro_f1': {'argmax': macro_f1_fast(yv, pv.argmax(1)), 'tuned': macro_f1_fast(yv, (pv * mult).argmax(1))},
            'seconds': round(time.time() - t0, 1)}
        r = res['models'][name]
        print(seed, dedup, name, f"{r['seconds']}s argmax F1 {r['argmax']['macro_f1']:.4f} | tuned F1 {r['tuned']['macro_f1']:.4f} "
              f"acc {r['tuned']['accuracy']:.4f} R1 {r['tuned']['per_class']['1']['recall']:.3f} | AUC {r['argmax']['roc_auc_ovr_macro']:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"seed{seed}{'_dedup' if dedup else ''}.json").write_text(json.dumps(res, indent=1), encoding='utf-8')


def summary():
    out = {}
    for tag, pat in (('all_rows', 'seed????.json'), ('dedup', 'seed????_dedup.json')):
        runs = [json.loads(f.read_text(encoding='utf-8')) for f in sorted(OUT.glob(pat))]
        if not runs:
            continue
        ms = lambda v: {'mean': float(np.mean(v)), 'std': float(np.std(v, ddof=1)) if len(v) > 1 else None}
        out[tag] = {'seeds': [r['seed'] for r in runs], 'n': runs[0]['n'], 'counts': runs[0]['counts'], 'models': {}}
        for m in runs[0]['models']:
            R = [r['models'][m] for r in runs]; d = {}
            for rule in ('argmax', 'tuned'):
                d[rule] = {k: ms([x[rule][k] for x in R]) for k in ('accuracy', 'balanced_accuracy', 'macro_f1')}
                for c in '012':
                    for k in ('precision', 'recall'):
                        d[rule][f'{k}_{c}'] = ms([x[rule]['per_class'][c][k] for x in R])
            d['roc_auc_ovr_macro'] = ms([x['argmax']['roc_auc_ovr_macro'] for x in R])
            d['auc_prediabetes'] = ms([x['auc_prediabetes'] for x in R])
            d['screening'] = {k: ms([x['screening'][k] for x in R]) for k in R[0]['screening']}
            d['seconds'] = ms([x['seconds'] for x in R])
            out[tag]['models'][m] = d
    (OUT / 'summary.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    for tag, o in out.items():
        print(tag, o['seeds'], o['n'])
        for m, d in o['models'].items():
            f = lambda q: f"{q['mean']:.4f}±{q['std'] or 0:.4f}"
            for r in ('argmax', 'tuned'):
                print(f"  {m:14}{r:7} F1 {f(d[r]['macro_f1'])} acc {f(d[r]['accuracy'])} BA {f(d[r]['balanced_accuracy'])} R1 {f(d[r]['recall_1'])} P1 {f(d[r]['precision_1'])} R2 {f(d[r]['recall_2'])}")
            s = d['screening']
            print(f"  {'':14}AUC {f(d['roc_auc_ovr_macro'])} AUC1 {f(d['auc_prediabetes'])} | sàng lọc R {f(s['recall'])} Sp {f(s['specificity'])} P {f(s['precision'])} R1 {f(s['recall_prediabetes'])} AUC {f(s['roc_auc'])} | {d['seconds']['mean']:.0f}s")


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--seed', type=int, default=2026); a.add_argument('--dedup', action='store_true')
    a.add_argument('--threads', type=int, default=3); a.add_argument('--summary', action='store_true')
    a = a.parse_args()
    summary() if a.summary else run(a.seed, a.dedup, a.threads)
