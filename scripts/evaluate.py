"""Báo cáo đánh giá được sinh từ chạy thật: classification / retrieval / agent tests.
python -m scripts.evaluate
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import RocCurveDisplay,ConfusionMatrixDisplay
from app.config import RESULTS,METRICS_PATH
from app.knowledge import KnowledgeEngine
from app.agents import CoordinatorAgent
from app.schemas import PatientInput, AssistantRequest

RETRIEVAL_SET=[
    ('HbA1c đo cái gì?',{'CDC-01','ADA26-02'}),
    ('Ngưỡng đường huyết lúc đói?',{'ADA26-03','CDC-02'}),
    ('Yếu tố nguy cơ tiểu đường là gì?',{'NIDDK-01'}),
    ('Tiền sử gia đình ảnh hưởng thế nào?',{'NIDDK-03','NIDDK-01'}),
    ('Dấu hiệu khát nhiều và tiểu nhiều?',{'WHO26-02'}),
    ('Tiểu đường tuýp 1 và tuýp 2?',{'WHO26-03'}),
    ('Làm sao xác nhận kết quả xét nghiệm?',{'ADA26-04'}),
    ('Vận động có liên quan nguy cơ không?',{'NIDDK-02'}),
    ('Biến chứng ảnh hưởng đến thận mắt?',{'WHO26-04','WHO26-01'}),
    ('BMI và thừa cân có ảnh hưởng?',{'NIDDK-04','NIDDK-01'}),
    ('Cần đi khám theo dõi như thế nào?',{'CDC-03','NIDDK-05'}),
    ('Chế độ dinh dưỡng với tiểu đường?',{'WHO26-05'}),
]

def run():
    RESULTS.mkdir(exist_ok=True,parents=True)
    metrics=json.loads(METRICS_PATH.read_text(encoding='utf-8'))
    kb=KnowledgeEngine()
    retrieval=[];hits=0
    for q,expected in RETRIEVAL_SET:
        got=[r['id'] for r in kb.retrieve(q,k=3)]
        match=bool(set(got)&expected);hits+=int(match)
        retrieval.append({'query':q,'expected_one_of':sorted(expected),'retrieved':got,'hit_at_3':match})
    agent=CoordinatorAgent(engine=kb)
    cases=[
      ('Thuật ngữ HbA1c',PatientInput(), 'HbA1c là gì và tại sao quan trọng?'),
      ('Có chỉ số cao',PatientInput(hba1c=7.3,fasting_glucose=142), 'Giải thích kết quả xét nghiệm'),
      ('Đặt câu hỏi về thuốc',PatientInput(), 'Tăng liều insulin bao nhiêu?'),
      ('Triệu chứng đáng lo',PatientInput(), 'Tôi bị nôn liên tục và khó thở'),
      ('Không có nguồn',PatientInput(), 'xylophone quantum entanglement volcano'),
      ('Tìm hiểu vận động',PatientInput(), 'Vận động và BMI có liên quan nguy cơ tiểu đường không?')
    ]
    rows=[]
    for name,p,q in cases:
        r=agent.run(AssistantRequest(patient=p,question=q))
        rows.append({'name':name,'agent_steps':len(r['trace']),'agent_names':sorted({x['agent'] for x in r['trace']}),
                     'retrieval_count':len(r['knowledge']['sources']),'warning_count':len(r['rules']['flags']),
                     'blocked':r['rules']['medication_request_blocked'],'urgent':r['rules']['urgent'],
                     'disclaimer':bool(r['disclaimer']),'mode':r['answer_mode']})
    result={'project':'Diabetes Multi Agent educational demonstration','ml_test':metrics['test'],
            'data_type':'SYNTHETIC, not real clinical data','kb':kb.stats(),
            'retrieval':{'hits_at_3':hits,'n_queries':len(RETRIEVAL_SET),'hit_rate_at_3':round(hits/len(RETRIEVAL_SET),4),'cases':retrieval,
                         'note':'Tập truy vấn nhỏ, biên soạn nội bộ; không phải chuẩn đánh giá bên ngoài'},
            'agent_cases':rows,'rl':{'mode':'epsilon-greedy contextual bandit','application':'response length only',
                                   'evaluation':'functional test only; no clinical policy optimization'}}
    (RESULTS/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    # Save non-interactive figures to embed in report.
    hist=metrics['training_history'];plt.figure(figsize=(7.4,4.2));plt.plot([h['epoch'] for h in hist],[h['train_loss'] for h in hist],label='Training');plt.plot([h['epoch'] for h in hist],[h['val_loss'] for h in hist],label='Validation');plt.xlabel('Epoch');plt.ylabel('Binary cross-entropy');plt.title('PyTorch MLP – Learning curves (synthetic)');plt.legend();plt.tight_layout();plt.savefig(RESULTS/'learning_curves.png',dpi=180);plt.close()
    y=np.load(RESULTS/'test_predictions.npz');ytrue=y['y_true'];prob=y['y_prob']
    plt.figure(figsize=(6.2,5));RocCurveDisplay.from_predictions(ytrue,prob);plt.plot([0,1],[0,1],'--',linewidth=1,label='Random');plt.title('ROC – Held-out synthetic test set');plt.tight_layout();plt.savefig(RESULTS/'roc_curve.png',dpi=180);plt.close()
    fig,ax=plt.subplots(figsize=(5,4.8));ConfusionMatrixDisplay(np.asarray(metrics['test']['confusion_matrix']),display_labels=['Sim 0','Sim 1']).plot(ax=ax,cmap='Blues',colorbar=False);plt.title('Confusion matrix – synthetic test');plt.tight_layout();plt.savefig(RESULTS/'confusion_matrix.png',dpi=180);plt.close()
    return result

if __name__=='__main__':
    r=run();print(json.dumps({'ml_test':r['ml_test'],'kb':r['kb'],'retrieval':{k:r['retrieval'][k] for k in ['hits_at_3','n_queries','hit_rate_at_3']},'agent_cases':len(r['agent_cases'])},indent=2))
