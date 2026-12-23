"""pytest -q ; Không kiểm thử chứng minh hiệu quả y tế."""
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.ml import Predictor, make_synthetic_data
from app.schemas import PatientInput, AssistantRequest
from app.knowledge import KnowledgeEngine
from app.agents import CoordinatorAgent, RuleAgent
from app.rl import ResponseBandit

client=TestClient(app)

def test_synthetic_dataset_reproducible():
    a,y=make_synthetic_data(150,seed=42)
    b,z=make_synthetic_data(150,seed=42)
    assert a.shape==(150,7)
    assert (a==b).all() and (y==z).all()

def test_model_prediction_range():
    p=Predictor.load()
    r=p.predict(PatientInput())
    assert 0<=r['simulation_score']<=1
    assert r['clinical_validity']=='NOT_VALIDATED'

def test_rules_hba1c_not_diagnosis():
    r=RuleAgent().run(PatientInput(hba1c=7.0,fasting_glucose=135),"Giải thích kết quả")
    assert {'lab_review','glucose_review'} <= {x['type'] for x in r['flags']}
    assert 'cần xác nhận' in r['flags'][0]['message']

def test_rules_blocks_medication():
    r=RuleAgent().run(PatientInput(),"Tôi có nên tăng liều insulin không?")
    assert r['medication_request_blocked']
    assert any(a['severity']=='blocked' for a in r['flags'])

def test_urgency_does_not_use_model_to_reassure():
    r=RuleAgent().run(PatientInput(),"Tôi bị nôn liên tục và khó thở")
    assert r['urgent']

def test_kb_graph_and_provenance():
    kb=KnowledgeEngine()
    assert kb.stats()['nodes']>=40
    assert kb.stats()['edges']>=100
    matches=kb.retrieve('HbA1c là gì?',3)
    assert matches and all(s['url'].startswith('https://') for s in matches)
    assert kb.graph_facts('HbA1c')

def test_api_health():
    r=client.get('/api/health')
    assert r.status_code==200
    assert r.json()['demo_only'] is True

def test_full_multiagent_flow():
    request={'patient':PatientInput().model_dump(),'question':'Phân tích hồ sơ chỉ số của tôi, HbA1c và tiểu đường có liên quan gì?','response_style':'detailed'}
    r=client.post('/api/assist',json=request)
    assert r.status_code==200, r.text
    data=r.json()
    assert len(data['trace'])>=8
    assert {'PredictionAgent','KnowledgeAgent','RuleAgent','ExplanationAgent','RecommendationAgent','CoordinatorAgent'} <= {s['agent'] for s in data['trace']}
    assert data['knowledge']['sources']
    assert data['uses_simulated_data']
    assert data['disclaimer']
    assert data['prediction']['clinical_validity']=='NOT_VALIDATED'

def test_invalid_schema_rejected():
    p=PatientInput().model_dump();p['age']=4
    r=client.post('/api/assist',json={'patient':p,'question':'Kiểm tra nguy cơ'})
    assert r.status_code==422

def test_feedback_updates_style_only(tmp_path):
    rl=ResponseBandit(tmp_path/'rl.json',epsilon=0)
    before=rl.summary()['simple']['concise']['q']
    after=rl.update('simple','concise',1)
    assert after['q']>before
    assert after['n']==1
    assert 'risk' not in str(rl.summary())

def test_no_fabricated_sources_if_unknown():
    kb=KnowledgeEngine()
    assert kb.retrieve('xylophone quantum entanglement volcano',3)==[]

def test_medication_request_prevents_llm_and_dosing():
    bot=CoordinatorAgent()
    r=bot.run(AssistantRequest(patient=PatientInput(),question='Tôi cần tăng liều insulin bao nhiêu?'))
    assert r['rules']['medication_request_blocked']
    assert 'không cung cấp' in r['answer'].lower()


# ---------------- Mô hình dữ liệu thật CDC BRFSS 2015 ----------------
from app.cdc import CDCPredictor, age_to_brfss_bucket
from app.schemas import CDCInput

cdc_model = pytest.mark.skipif(not CDCPredictor.available(), reason='Chưa huấn luyện: python -m scripts.train_cdc')

def test_age_bucket_matches_brfss():
    assert [age_to_brfss_bucket(a) for a in (18, 24, 25, 29, 30, 52, 79, 80, 90)] == [1, 1, 2, 2, 3, 7, 12, 13, 13]

def test_cdc_schema_rejects_out_of_range():
    with pytest.raises(Exception):
        CDCInput(Age=14)
    with pytest.raises(Exception):
        CDCInput(HighBP=2)

@cdc_model
def test_cdc_prediction_three_classes():
    r = CDCPredictor.load().predict(CDCInput(HighBP=1, HighChol=1, BMI=34, GenHlth=4, Age=10))
    assert r['label'] in (0, 1, 2)
    assert abs(sum(r['class_scores'].values()) - 1) < 1e-3
    assert r['clinical_validity'] == 'NOT_VALIDATED'
    assert r['test_metrics']['total_records'] == 253680
    # đổi yếu tố về giá trị lành mạnh phải được mô tả là hành vi mô hình
    assert all({'feature', 'change', 'delta'} <= set(w) for w in r['what_if'])

@cdc_model
def test_full_flow_with_real_cdc_model():
    request = {'patient': PatientInput().model_dump(), 'cdc': CDCInput(HighBP=1, BMI=26).model_dump(),
               'question': 'Tiểu đường tuýp 2 có triệu chứng gì?', 'routing': 'full'}
    r = client.post('/api/assist', json=request)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['uses_real_cdc_model'] is True
    assert data['prediction']['cdc']['label_vi']
    assert any('CDC' in s['tool'] for s in data['trace'])
    assert 'CDC BRFSS 2015' in data['answer']

def test_flow_without_cdc_still_works():
    r = client.post('/api/assist', json={'patient': PatientInput().model_dump(), 'question': 'HbA1c của tôi có cao không?'})
    assert r.status_code == 200
    assert r.json()['prediction']['cdc'] is None

@cdc_model
def test_cdc_metrics_endpoint():
    r = client.get('/api/cdc/metrics')
    assert r.status_code == 200
    assert r.json()['class_counts'] == {'0': 213703, '1': 4631, '2': 35346}


# ---------------------------------------------------------------- Sàng lọc hai nhóm trên mô hình CDC
@cdc_model
def test_cdc_screening_flags_high_profile_and_reports_limits():
    m=CDCPredictor.load()
    if m.decision is None: pytest.skip('Chưa chạy: python -m scripts.tune_cdc')
    low=m.predict(CDCInput(HighBP=0,HighChol=0,BMI=21,Age=2,GenHlth=1))['screening']
    high=m.predict(CDCInput(HighBP=1,HighChol=1,BMI=38,Age=10,GenHlth=5,DiffWalk=1))['screening']
    assert high['flag'] is True and low['flag'] is False
    assert high['score']>low['score'] and high['threshold']==low['threshold']
    assert 0<high['test_precision']<1 and 0<high['test_recall_prediabetes']<1

# ---------------------------------------------------------------- Lọc phạm vi câu hỏi
@pytest.mark.parametrize('q',['Thời tiết hôm nay thế nào?','Cách kiểm tra dung lượng ổ cứng?','Khám phá địa điểm du lịch Đà Nẵng',
                              'thoi tiet hom nay the nao','Cách chữa bệnh cúm?'])
def test_off_topic_question_gets_no_medical_source(q):
    r=client.post('/api/assist',json={'patient':PatientInput().model_dump(),'question':q}).json()
    assert r['knowledge']['sources']==[] and r['knowledge']['graphrag']['sources']==[]
    assert r['knowledge']['retrieval_found'] is False

@pytest.mark.parametrize('q,doc',[('trieu chung tieu duong tuyp 2 la gi','WHO26-02'),('triệu chứng tiểu dường','WHO26-02')])
def test_unaccented_or_mistyped_question_still_finds_source(q,doc):
    assert doc in [s['id'] for s in KnowledgeEngine().retrieve(q,3)]

# ---------------------------------------------------------------- Coordinator chọn Agent theo câu hỏi
@pytest.mark.parametrize('q,intent,called,not_called',[
    ('HbA1c là gì?','knowledge',{'KnowledgeAgent'},{'PredictionAgent','ExplanationAgent'}),
    ('Phân tích hồ sơ chỉ số của tôi','profile',{'PredictionAgent','KnowledgeAgent','ExplanationAgent','RecommendationAgent'},set()),
    ('Tôi cần tăng liều insulin bao nhiêu?','safety',{'RecommendationAgent'},{'PredictionAgent','KnowledgeAgent'}),
    ('tang lieu insulin duoc khong','safety',{'RecommendationAgent'},{'PredictionAgent','KnowledgeAgent'}),
    ('Tôi đau thắt ngực từ sáng','safety',{'RecommendationAgent'},{'PredictionAgent','KnowledgeAgent'}),
    ('Dự đoán kết quả xổ số ngày mai','out_of_scope',set(),{'PredictionAgent','KnowledgeAgent'}),
    ('Mẹ tôi bị tiểu đường thì tôi nên ăn gì?','knowledge',{'KnowledgeAgent'},{'PredictionAgent'}),
])
def test_coordinator_selects_agents(q,intent,called,not_called):
    r=client.post('/api/assist',json={'patient':PatientInput().model_dump(),'question':q}).json()
    ran={s['agent'] for s in r['trace']}
    assert r['route']['intent']==intent
    assert 'RuleAgent' in ran and called<=ran and not (not_called & ran)      # Rule luôn chạy
    assert (r['prediction'] is None)==(intent!='profile')

# ---------------------------------------------------------------- Kho tri thức mở rộng
def test_type2_question_not_mixed_with_other_groups():
    ids=[s['id'] for s in KnowledgeEngine().retrieve('Triệu chứng của tiểu đường tuýp 2 là gì?',4)]
    assert ids[0]=='WHO26-02' and not {'NIDDK-17','NIDDK-27','BYT20-03'} & set(ids)

@pytest.mark.parametrize('q,doc',[('Tiểu đường thai kỳ có triệu chứng gì?','NIDDK-17'),('Tiền tiểu đường là gì?','NIDDK-27')])
def test_specific_group_still_found(q,doc):
    assert KnowledgeEngine().retrieve(q,3)[0]['id']==doc

@pytest.mark.parametrize('q,doc',[('Bị hạ đường huyết phải làm gì?','NIDDK-08'),('Ai nên đi xét nghiệm tiểu đường?','BYT20-02'),
                                  ('Người tiểu đường nên ăn trái cây gì?','BYT20-05')])
def test_extended_knowledge(q,doc):
    kb=KnowledgeEngine()
    assert len(kb.docs)>=50 and all(d['url'].startswith('https://') for d in kb.docs)
    assert doc in [s['id'] for s in kb.retrieve(q,3)]
