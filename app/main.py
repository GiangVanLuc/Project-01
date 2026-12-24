"""FastAPI server và giao diện demo: http://127.0.0.1:8000"""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .config import ROOT, DISCLAIMER
from .schemas import AssistantRequest,FeedbackRequest,CDCInput
from .db import init_db, db_summary, get_demo_patient, save_feedback
from .agents import CoordinatorAgent
from .knowledge import KnowledgeEngine
from .rl import ResponseBandit
from .safety import needs_reminder
from .graphrag.api import router as graphrag_router

app=FastAPI(title='Diabetes Multi-Agent Educational Demo',version='1.0.0',
            description='Hệ đa Agent bệnh tiểu đường - dữ liệu mô phỏng, không phải công cụ y tế')
app.include_router(graphrag_router)   # /graphrag (demo KB_diabet) + /api/graphrag/*
app.mount('/static',StaticFiles(directory=str(ROOT/'app'/'web')),name='static')
_workflow=None
_feedback_map={}

def workflow():
    global _workflow
    if _workflow is None:
        init_db()
        _workflow=CoordinatorAgent()
    return _workflow

@app.on_event('startup')
def _warmup():
    """Nạp sẵn mô hình, KB và GraphRAG (Neo4j) để lần bấm đầu tiên khi demo không phải chờ."""
    import threading
    def run():
        try:
            w=workflow()
            w.knowledge._kg('Tiểu đường tuýp 2 có triệu chứng gì?')
            needs_reminder('')  # học sẵn bộ phân loại an toàn
        except Exception:  # noqa: BLE001 — thiếu model thì /api/health sẽ báo lỗi
            pass
    threading.Thread(target=run,daemon=True).start()

@app.get('/',include_in_schema=False)
def homepage():return FileResponse(str(ROOT/'app'/'web'/'index.html'),headers={'Cache-Control':'no-cache'})

@app.get('/api/health')
def health():
    try:
        w=workflow()
        return {'status':'ok','system':'diabetes-multiagent','demo_only':True,
                'model':'PyTorch MLP','knowledge':w.knowledge.engine.stats(),
                'database':db_summary(),'llm_enabled':w.llm.enabled,
                'cdc_model':(w.predict.cdc.summary_metrics() if w.predict.cdc else None),'disclaimer':DISCLAIMER}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503,detail=str(exc))

@app.get('/api/demo-patient/{patient_id}')
def sample_patient(patient_id:int):
    row=get_demo_patient(patient_id)
    if row is None:raise HTTPException(404,detail='Không tìm thấy bệnh nhân mô phỏng')
    return {key:row[key] for key in ['age','bmi','fasting_glucose','hba1c','systolic_bp','family_history','activity_minutes']}

@app.get('/api/knowledge')
def inspect_knowledge(query:str='HbA1c',k:int=3):
    if not 1<=k<=8:raise HTTPException(422,detail='k phải từ 1 đến 8')
    kb=workflow().knowledge.engine
    return {'query':query,'sources':kb.retrieve(query,k),'facts':kb.graph_facts(query),'stats':kb.stats()}

@app.get('/api/cdc/metrics')
def cdc_metrics():
    """Kết quả đo trên tập test CDC BRFSS 2015 (dữ liệu thật) của mô hình đang dùng."""
    c=workflow().predict.cdc
    if c is None:raise HTTPException(503,detail=workflow().predict.cdc_error)
    m=c.metrics
    return {'summary':c.summary_metrics(),'class_counts':m.get('class_counts'),'split':m.get('split'),
            'confusion_matrix_test':m.get('test',{}).get('confusion_matrix'),'method':m.get('method'),
            'weighting':m.get('weighting','sqrt'),'interpretation':m.get('interpretation')}

@app.post('/api/cdc/predict')
def cdc_predict(record:CDCInput):
    c=workflow().predict.cdc
    if c is None:raise HTTPException(503,detail=workflow().predict.cdc_error)
    return c.predict(record)

@app.post('/api/assist')
def assistant(request:AssistantRequest):
    result=workflow().run(request)
    if len(_feedback_map)>2000:_feedback_map.clear()
    _feedback_map[result['trace_id']]={'style':result['response_style'],'context':result['rl_context']}
    return result

@app.post('/api/feedback')
def feedback(request:FeedbackRequest):
    info=_feedback_map.pop(request.trace_id,None)
    if info is None:raise HTTPException(404,detail='ID phiên không tồn tại hoặc đã gửi đánh giá')
    q=workflow().bandit.update(info['context'],info['style'],int(request.helpful))
    save_feedback(request.trace_id,info['style'],request.helpful)
    return {'status':'recorded','reward':int(request.helpful),'style':info['style'],
            'bandit_state':q,'note':'Phản hồi chỉ cập nhật CÁCH TRÌNH BÀY câu trả lời.'}
