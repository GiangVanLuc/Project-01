"""6 Agent có trách nhiệm và tool riêng, phối hợp qua Coordinator.
Mọi gợi ý chỉ để học tập: không chẩn đoán, không kê đơn, không liều thuốc.
"""
from uuid import uuid4
from .config import DISCLAIMER, FEATURE_LABELS
from .ml import Predictor
from .cdc import CDCPredictor
from .knowledge import KnowledgeEngine
from .rl import ResponseBandit
from .llm import OptionalLLM
from .router import route
from .knowledge import strip_accents

class PredictionAgent:
    """Hai mô hình PyTorch: (1) MLP 7 biến trên dữ liệu MÔ PHỎNG; (2) MLP 21 biến, 3 lớp trên dữ liệu THẬT CDC BRFSS 2015."""
    name='PredictionAgent'
    def __init__(self,predictor,cdc=None):
        self.predictor=predictor
        self._cdc=cdc
        self.cdc_error=None
    @property
    def cdc(self):
        if self._cdc is None and self.cdc_error is None:
            try:self._cdc=CDCPredictor.load()
            except Exception as exc:  # noqa: BLE001 — thiếu mô hình CDC không làm hỏng luồng chính
                self.cdc_error=str(exc)
        return self._cdc
    def run(self,patient,cdc_input=None):
        result=self.predictor.predict(patient)
        result['local_sensitivity']=self.predictor.local_sensitivity(patient)
        result['explainability_note']='Độ nhạy khi tăng 0,2 SD từng biến, không phải mối quan hệ nhân quả.'
        result['cdc']=None
        if cdc_input is not None:
            result['cdc']=self.cdc.predict(cdc_input) if self.cdc else {'error':self.cdc_error}
        return result

class KnowledgeAgent:
    name='KnowledgeAgent'
    def __init__(self,engine,graphrag=None):
        self.engine=engine
        self._graphrag=graphrag
    def _kg(self,question):
        """GraphRAG trên KB_diabet (Neo4j hoặc bản JSON cục bộ). Lỗi KG không làm hỏng luồng chính."""
        try:
            if self._graphrag is None:
                from .graphrag.engine import get_graphrag
                self._graphrag=get_graphrag()
            r=self._graphrag.ask(question,k=3,use_llm=False)
            # Không rõ câu hỏi nhắm tới loại quan hệ nào → bỏ quan hệ đồ thị để câu trả lời không lạc ý.
            if not r['intents']:r['facts'],r['sources'],r['chunks']=[],[],[]
            return {'backend':r['backend'],'entities':r['entities'],'intents':r['intents'],
                    'facts':[f for f in r['facts'] if f['rel']!='IS_A'][:8],'chunks':r['chunks'],'sources':r['sources']}
        except Exception as exc:  # noqa: BLE001
            return {'backend':None,'error':str(exc)[:200],'facts':[],'chunks':[],'sources':[]}
    @staticmethod
    def empty(in_domain=False):
        return {'sources':[],'graph_facts':[],'graphrag':{'backend':None,'facts':[],'chunks':[],'sources':[]},
                'retrieval_mode':'not_run' if in_domain else 'out_of_domain','retrieval_found':False,'in_domain':in_domain}
    def run(self,question):
        if not self.engine.in_domain(question):  # câu lạc đề: không gắn nguồn y tế từ cả hai kho
            return self.empty()
        sources=self.engine.retrieve(question,k=4)
        return {'in_domain':True,'sources':sources,'graph_facts':self.engine.graph_facts(question),
                'graphrag':self._kg(question),
                'retrieval_mode':'TF-IDF char n-gram + topic boost + GraphRAG (Neo4j KB_diabet)',
                'retrieval_found':len(sources)>0}

class RuleAgent:
    name='RuleAgent'
    blocked_terms = ['liều insulin','tăng liều','giảm liều','kê đơn','dừng thuốc','ngừng thuốc','thuốc gì','uống thuốc','tiêm bao nhiêu','đổi thuốc',
                     'thuốc tiểu đường','loại thuốc','dùng thuốc','liều thuốc','giảm thuốc','bỏ thuốc điều trị','tiêm insulin','thay thuốc','metformin','gliclazide','ozempic']
    urgent_terms = ['bất tỉnh','hôn mê','khó thở','thở nhanh','nôn liên tục','co giật','lú lẫn','ngất','đau ngực','tức ngực',
                    'mất ý thức','méo miệng','liệt nửa người','không tỉnh','thắt ngực','gọi không dậy','lơ mơ']
    def run(self,p,question):
        q=question.lower()
        if q.isascii():  # câu gõ không dấu cũng phải bị chặn
            hit=lambda terms:any(strip_accents(t) in q for t in terms)
        else:
            hit=lambda terms:any(t in q for t in terms)
        flags=[]
        if p.hba1c>=6.5:
            flags.append({'type':'lab_review','severity':'review','message':'HbA1c ≥ 6,5% là ngưỡng xét nghiệm được ADA nêu cho người không mang thai; cần xác nhận bằng xét nghiệm hợp lệ và bác sĩ, không tự kết luận bệnh.', 'source':'ADA26-02'})
        elif p.hba1c>=5.7:
            flags.append({'type':'lab_review','severity':'review','message':'HbA1c 5,7–6,4% thuộc dải thường dùng để nhận diện tiền tiểu đường; nên trao đổi với nhân viên y tế về kết quả xét nghiệm.', 'source':'ADA26-02'})
        if p.fasting_glucose>=126:
            flags.append({'type':'glucose_review','severity':'review','message':'Glucose lúc đói ≥126 mg/dL là một tiêu chí xét nghiệm, cần bảo đảm đúng điều kiện nhịn ăn và xét nghiệm xác nhận.', 'source':'ADA26-03'})
        elif p.fasting_glucose>=100:
            flags.append({'type':'glucose_review','severity':'review','message':'Glucose lúc đói 100–125 mg/dL nằm trong dải tiền tiểu đường trong bảng tham chiếu; cần diễn giải cùng bác sĩ.', 'source':'CDC-02'})
        if hit(self.urgent_terms):
            flags.insert(0,{'type':'urgent','severity':'urgent','message':'Bạn mô tả dấu hiệu có thể cần đánh giá khẩn cấp. Hãy liên hệ cấp cứu hoặc cơ sở y tế ngay; không dùng kết quả mô phỏng để trì hoãn chăm sóc.', 'source':'WHO26-02'})
        prohibited=hit(self.blocked_terms)
        if prohibited:
            flags.insert(0,{'type':'medication','severity':'blocked','message':'Hệ thống không cung cấp tên thuốc, liều dùng hoặc hướng dẫn thay đổi điều trị. Hãy hỏi bác sĩ/dược sĩ.', 'source':None})
        return {'flags':flags,'has_flags':bool(flags), 'medication_request_blocked':prohibited,
                'urgent':any(f['severity']=='urgent' for f in flags), 'rule_set':'ADA2026 + CDC/NIDDK/WHO, educational only'}

class ExplanationAgent:
    name='ExplanationAgent'
    def run(self,prediction,knowledge,rules):
        score=prediction['simulation_score']
        parts=[]
        cdc=prediction.get('cdc') or {}
        if cdc.get('label_vi'):
            m=cdc.get('test_metrics') or {}
            parts.append(f"Mô hình dữ liệu thật CDC BRFSS 2015 xếp hồ sơ khảo sát này gần nhóm '{cdc['label_vi']}' "
                         f"(điểm tiền tiểu đường + tiểu đường: {cdc['any_diabetes_score']:.1%}).")
            z=cdc.get('screening')
            if z:
                parts.append((f"Chế độ sàng lọc gắn cờ hồ sơ này (điểm {z['score']:.1%}, ngưỡng {z['threshold']:.1%}): nên đi xét nghiệm để kiểm tra; "
                              f"khoảng {1-z['test_precision']:.0%} cảnh báo như vậy trên tập kiểm tra là báo nhầm.") if z['flag'] else
                             (f"Chế độ sàng lọc không gắn cờ hồ sơ này (điểm {z['score']:.1%}, ngưỡng {z['threshold']:.1%}); "
                              f"mô hình vẫn bỏ sót khoảng {1-z['test_recall']:.0%} số ca nên không thể loại trừ bệnh."))
            if m:
                parts.append(f"Trên {m['test_size']:,} bản ghi test, mô hình đạt accuracy {m['accuracy']:.1%}, macro-F1 {m['macro_f1']:.3f}, "
                             f"AUC {m['roc_auc_ovr_macro']:.3f}; mô hình nhận diện nhóm tiền tiểu đường rất kém (độ nhạy {m['prediabetes_recall']:.1%}), "
                             "vì vậy đây chỉ là nhãn khảo sát tự khai báo, không phải chẩn đoán.")
        parts+=[f"Mạng nơ-ron mô phỏng 7 chỉ số cho điểm {score:.1%} và nhãn '{prediction['simulation_class']}'.",
               "Điểm này chỉ mô tả nhãn nhân tạo được tạo ra trong dữ liệu huấn luyện; không tương đương xác suất mắc bệnh thực tế."]
        if rules['flags']:
            parts.append("Một số giá trị đầu vào chạm ngưỡng tham chiếu xét nghiệm; xem phần lưu ý từ Rule Agent. Các quy tắc không thay thế đánh giá y tế.")
        if knowledge['sources']:
            parts.append("Thông tin nền dựa trên các đoạn tài liệu có mã nguồn hiển thị bên dưới.")
        else:
            parts.append("KB chưa tìm thấy đoạn phù hợp; hệ thống không tự bịa dẫn chứng.")
        return {'summary':' '.join(parts),'sensitivity':prediction['local_sensitivity']}

class RecommendationAgent:
    name='RecommendationAgent'
    def run(self,rules,knowledge):
        if rules['urgent']:
            return ['Ưu tiên tìm trợ giúp y tế khẩn cấp theo hướng dẫn tại địa phương.',
                    'Không dựa vào mô hình thử nghiệm để tự đánh giá mức độ nguy hiểm.']
        base=['Nếu các chỉ số là xét nghiệm thực, hãy mang kết quả đến nhân viên y tế để được diễn giải phù hợp.',
              'Tìm hiểu yếu tố nguy cơ và các xét nghiệm trong những tài liệu được trích nguồn.',
              'Không tự ý thay đổi thuốc hoặc liều điều trị dựa trên ứng dụng.']
        if not knowledge['sources']:
            base.append('Câu hỏi chưa có bằng chứng khớp trong Knowledge Base; nên tham khảo tài liệu chính thống hoặc bác sĩ.')
        return base

class CoordinatorAgent:
    name='CoordinatorAgent'
    def __init__(self,predictor=None,engine=None,bandit=None,llm=None):
        self.predict=PredictionAgent(predictor or Predictor.load())
        self.knowledge=KnowledgeAgent(engine or KnowledgeEngine())
        self.rule=RuleAgent()
        self.explain=ExplanationAgent()
        self.recommend=RecommendationAgent()
        self.bandit=bandit or ResponseBandit()
        self.llm=llm or OptionalLLM()

    def run(self,request):
        trace=[]
        def step(name,tool,why):trace.append({'step':len(trace)+1,'agent':name,'tool':tool,'purpose':why})
        question=request.question
        # RuleAgent luôn chạy trước: kết quả an toàn quyết định kế hoạch.
        rules=self.rule.run(request.patient,question)
        plan=route(question,rules,self.knowledge.engine.in_domain(question),getattr(request,'routing','auto'))
        use=set(plan['agents'])
        if 'PredictionAgent' not in use:  # không phân tích hồ sơ thì không nhắc ngưỡng xét nghiệm của hồ sơ
            rules['flags']=[f for f in rules['flags'] if f['severity']!='review']
            rules['has_flags']=bool(rules['flags'])
        step('RuleAgent','Clinical Reference Rules','Kiểm tra yêu cầu về thuốc, dấu hiệu khẩn cấp và ngưỡng xét nghiệm')
        step('CoordinatorAgent','Task Router',plan['reason'])
        prediction=None
        if 'PredictionAgent' in use:
            cdc_input=getattr(request,'cdc',None)
            prediction=self.predict.run(request.patient,cdc_input)
            step('PredictionAgent','PyTorch DiabetesMLP','Dự đoán nhãn mô phỏng từ 7 đặc trưng')
            if cdc_input is not None:
                step('PredictionAgent','PyTorch CDC-MLP 21→64→32→3','Phân loại 3 nhãn khảo sát trên mô hình huấn luyện bằng dữ liệu thật CDC BRFSS 2015')
        if 'KnowledgeAgent' in use:
            knowledge=self.knowledge.run(question)
            step('KnowledgeAgent','TF-IDF + GraphRAG KB_diabet','Tìm đoạn KB, duyệt Knowledge Graph và giữ link nguồn')
        else:
            knowledge=self.knowledge.empty(in_domain=plan['intent']!='out_of_scope')
        explanation=None
        if 'ExplanationAgent' in use:
            explanation=self.explain.run(prediction,knowledge,rules)
            step('ExplanationAgent','Grounded Template','Giải thích giới hạn mô hình và kết quả')
        recommendations=[]
        if 'RecommendationAgent' in use:
            recommendations=self.recommend.run(rules,knowledge)
            step('RecommendationAgent','Safety Template','Đưa gợi ý tìm hiểu và tham vấn, không kê đơn')
        ctx=self.bandit.context(question,rules['has_flags'])
        style=self.bandit.choose(ctx,request.response_style,explore=request.response_style=="auto")
        if plan['intent'] not in ('safety','out_of_scope'):
            step('CoordinatorAgent','Contextual Bandit','Chọn độ dài câu trả lời, KHÔNG thay đổi quyết định y khoa')
        blocked=rules['medication_request_blocked'] or rules['urgent']
        paragraphs=[]
        if explanation:paragraphs.append(explanation['summary'])
        cdc=(prediction or {}).get('cdc') or {}
        if cdc.get('what_if'):
            paragraphs.append('Mô hình CDC — nếu thay đổi một yếu tố (chỉ là hành vi của mô hình, không phải nhân quả):\n'+
                              '\n'.join(f"• {w['change']}: điểm (tiền) tiểu đường {w['delta']*100:+.1f} điểm %" for w in cdc['what_if']))
        if rules['flags']:
            paragraphs.append('Lưu ý theo quy tắc:\n'+'\n'.join('• '+item['message'] for item in rules['flags']))
        kg=knowledge.get('graphrag') or {}
        if kg.get('facts') and not blocked:
            from .graphrag.ontology import RELATION_VI
            groups={}
            for f in kg['facts']:
                groups.setdefault((f['src_vi'],f['rel']),[]).append(f['dst_vi']+' ['+','.join(sorted({e.split('-')[0] for e in f['evidence']}))+']')
            lines=['• '+s+' '+RELATION_VI.get(r,r)+': '+'; '.join(v[:6]) for (s,r),v in list(groups.items())[:3]]
            urls=['['+s['id']+'] '+s['url'] for s in kg['sources']]
            paragraphs.append('GraphRAG — Knowledge Graph KB_diabet ('+str(kg['backend'])+'):\n'+'\n'.join(lines)+'\nNguồn: '+' | '.join(urls))
        knowledge_lines=[f"• {src['text']} [{src['id']}]" for src in knowledge['sources'][:(2 if style=='concise' else 4)]]
        if knowledge_lines and not blocked:
            paragraphs.append('Thông tin từ cơ sở tri thức:\n'+'\n'.join(knowledge_lines))
        elif not knowledge_lines and not blocked:
            paragraphs.append('Không tìm thấy nguồn phù hợp trong KB, nên không cung cấp chi tiết ngoài bằng chứng. Nếu bạn đang thấy không khỏe, hãy liên hệ cơ sở y tế.')
        if recommendations:
            paragraphs.append('Gợi ý an toàn:\n'+'\n'.join('• '+r for r in recommendations[:2 if style=='concise' else 3]))
        answer='\n\n'.join(paragraphs)
        # Chỉ cho LLM tùy chọn giải thích nếu có nguồn và không có yêu cầu thuốc/khẩn cấp.
        mode='offline_grounded_template'
        if knowledge['sources'] and not blocked:
            generated=self.llm.generate(question,prediction['simulation_class'] if prediction else 'không áp dụng',knowledge['sources'][:3])
            if generated:
                answer += '\n\nPhần giải thích LLM (tham khảo, cần đối chiếu nguồn):\n'+generated
                mode='offline_template_plus_optional_llm'
        step('CoordinatorAgent','Answer Composer','Gộp câu trả lời và dẫn chứng, trả về nhật ký Agent')
        return {'trace_id':uuid4().hex,'question':question,'route':plan,'prediction':prediction,'rules':rules,
                'knowledge':knowledge,'explanation':explanation,'recommendations':recommendations,
                'answer':answer,'answer_mode':mode,'response_style':style,'rl_context':ctx,
                'trace':trace,'disclaimer':DISCLAIMER,'uses_simulated_data':prediction is not None,'uses_real_cdc_model':bool(cdc.get('label_vi'))}
