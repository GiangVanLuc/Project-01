"""Knowledge Base có provenance, TF-IDF truy xuất ngữ nghĩa ký tự, Knowledge Graph.
Không crawl web tự động. KB là các đoạn được biên tập, ghi nguồn và kiểm soát.
"""
import json
import re
import unicodedata
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .config import KNOWLEDGE_PATH

TOPIC_SYNONYMS = {
    "hba1c":["hba1c","a1c","đường huyết trung bình","hemoglobin"],
    "duong_huyet":["đường huyết", "glucose", "đường máu", "lúc đói", "nhịn ăn"],
    "chan_doan":["chẩn đoán","mắc bệnh", "xác nhận", "nghi ngờ"],
    "xet_nghiem":["xét nghiệm", "kiểm tra", "đo", "sàng lọc"],
    "nguy_co":["nguy cơ", "khả năng", "phân loại", "dự đoán"],
    "bmi":["bmi", "cân nặng", "béo phì", "thừa cân"],
    "van_dong":["vận động", "thể dục", "hoạt động", "tập luyện"],
    "gia_dinh":["gia đình", "di truyền", "người thân"],
    "trieu_chung":["triệu chứng", "khát nhiều", "tiểu nhiều", "mệt mỏi", "nhìn mờ"],
    "loai_benh":["tuýp 1", "tuýp 2", "loại bệnh", "thai kỳ"],
    "bien_chung":["biến chứng", "thận", "mắt", "tim", "thần kinh", "đột quỵ", "răng", "nướu", "nhiễm toan"],
    "du_phong":["phòng ngừa", "phòng tránh", "lối sống", "dự phòng"],
    "dinh_duong":["ăn uống", "dinh dưỡng", "thực đơn", "ăn gì", "trái cây", "hoa quả", "nước ngọt", "đồ ngọt", "rượu", "bia", "muối", "chế độ ăn"],
    "theo_doi":["theo dõi", "khám", "bác sĩ", "lịch khám"],
    "ha_duong_huyet":["hạ đường huyết", "đường huyết thấp", "tụt đường", "hạ đường"],
    "xu_tri":["làm gì", "xử trí", "xử lý", "sơ cứu", "cấp cứu", "phải làm sao"],
    "tam_soat":["ai nên", "tầm soát", "sàng lọc", "nên đi xét nghiệm", "nên xét nghiệm"],
    "ban_chan":["bàn chân", "chăm sóc chân", "loét chân", "vết thương ở chân", "móng chân"],
    "thai_ky":["thai kỳ", "mang thai", "mang bầu", "bà bầu", "sau sinh"],
    "tien_tieu_duong":["tiền tiểu đường", "tiền đái tháo đường"],
    "hut_thuoc":["hút thuốc", "thuốc lá", "bỏ thuốc lá"],
    "tuoi":["tuổi", "lớn tuổi", "người già"],
    "tinh_than":["căng thẳng", "stress", "trầm cảm", "lo âu", "tinh thần"],
    "giac_ngu":["giấc ngủ", "mất ngủ", "ngủ"],
    "thong_ke":["việt nam", "tỷ lệ mắc", "bao nhiêu người"],
    "tong_quan":["tiểu đường là gì", "đái tháo đường", "tiểu đường"]
}

# Từ khóa cho biết câu hỏi thuộc phạm vi tiểu đường / sức khỏe liên quan. Từ chung chung như
# "kiểm tra", "khả năng", "theo dõi", "gia đình", "hoạt động" KHÔNG đủ để coi là đúng phạm vi.
DOMAIN_TERMS = [
    "tiểu đường", "đái tháo đường", "đường huyết", "đường máu", "glucose", "insulin", "hba1c", "a1c", "bmi",
    "thừa cân", "béo phì", "cân nặng", "xét nghiệm", "triệu chứng", "biến chứng", "khát nước", "khát nhiều",
    "tiểu nhiều", "nhìn mờ", "mờ mắt", "tê bì", "mệt mỏi", "sụt cân", "nguy cơ", "tiền sử gia đình", "di truyền",
    "người bệnh", "loại bệnh", "sụt ký", "giảm cân", "đi tiểu", "tiểu đêm", "nước ngọt", "đồ ngọt", "ăn nhiều đường", "bác sĩ", "đi khám", "khám bệnh", "chẩn đoán", "sức khỏe", "vận động", "thể dục", "tập luyện",
    "ăn uống", "dinh dưỡng", "thực đơn", "huyết áp", "cholesterol", "tuýp 1", "tuýp 2", "thai kỳ", "tuyến tụy",
    "thận", "thần kinh", "võng mạc", "đột quỵ", "bàn chân", "răng nướu", "bệnh nướu", "nhiễm toan", "trái cây", "tụt đường", "hút thuốc", "đi bộ", "run tay", "tay run", "vã mồ hôi", "choáng", "chóng mặt", "chia đĩa", "bữa ăn", "nên ăn", "có thể ăn", "ăn được", "ăn kiêng", "kiêng ăn", "được uống", "được ăn", "khẩu phần", "vết thương", "tim mạch", "hồ sơ chỉ số", "chỉ số của tôi",
]


SPECIFIC_GROUPS={"thai_ky","tien_tieu_duong"}

def strip_accents(text):
    text=unicodedata.normalize("NFD",text.lower().replace("đ","d"))
    return "".join(c for c in text if unicodedata.category(c)!="Mn")


def _has_term(terms,text):
    """So khớp nguyên từ: 'tim' không khớp trong 'tìm', 'đo' không khớp trong 'đoán'."""
    return any(re.search(r"(?<!\w)"+re.escape(t)+r"(?!\w)",text) for t in terms)


class KnowledgeEngine:
    def __init__(self, path=KNOWLEDGE_PATH):
        self.docs=json.loads(path.read_text(encoding="utf-8"))
        if len({d['id'] for d in self.docs})!=len(self.docs):raise ValueError("Trùng ID nguồn KB")
        self.vectorizer=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=True)
        texts=[d['title']+". "+d['text']+". "+" ".join(d['topics']) for d in self.docs]
        self.matrix=self.vectorizer.fit_transform(texts)
        # Chỉ mục thứ hai cho câu hỏi gõ không dấu ("trieu chung tieu duong")
        self.plain_vectorizer=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=True)
        self.plain_matrix=self.plain_vectorizer.fit_transform([strip_accents(t) for t in texts])
        self.graph=nx.MultiDiGraph()
        self._build_graph()

    def _build_graph(self):
        self.graph.add_node("Tiểu đường",kind="disease")
        topic_names={"hba1c":"HbA1c","duong_huyet":"Glucose", "nguy_co":"Yếu tố nguy cơ",
            "xet_nghiem":"Xét nghiệm", "chan_doan":"Chẩn đoán", "trieu_chung":"Triệu chứng",
            "bmi":"BMI", "van_dong":"Vận động", "gia_dinh":"Tiền sử gia đình",
            "loai_benh":"Loại bệnh", "bien_chung":"Biến chứng", "du_phong":"Dự phòng",
            "dinh_duong":"Dinh dưỡng", "theo_doi":"Theo dõi", "ha_duong_huyet":"Hạ đường huyết", "xu_tri":"Xử trí ban đầu", "tam_soat":"Tầm soát",
            "ban_chan":"Chăm sóc bàn chân", "thai_ky":"Thai kỳ", "tien_tieu_duong":"Tiền tiểu đường", "hut_thuoc":"Hút thuốc",
            "tuoi":"Tuổi", "tinh_than":"Sức khỏe tinh thần", "giac_ngu":"Giấc ngủ", "thong_ke":"Số liệu tại Việt Nam", "tong_quan":"Tổng quan"}
        for tag, name in topic_names.items():
            node=f"topic:{tag}"
            self.graph.add_node(node,kind="topic",label=name)
            self.graph.add_edge(node,"Tiểu đường",relation="RELATED_TO")
        for doc in self.docs:
            doc_node="doc:"+doc['id']; src="source:"+doc['source']
            self.graph.add_node(doc_node,kind="document",label=doc['title'])
            self.graph.add_node(src,kind="source",label=doc['source'])
            self.graph.add_edge(doc_node,src,relation="CITED_FROM")
            self.graph.add_edge(src,"Tiểu đường",relation="SUPPORTS_TOPIC")
            for tag in doc['topics']:
                self.graph.add_edge(doc_node,"topic:"+tag,relation="HAS_TOPIC")
                self.graph.add_edge("topic:"+tag,doc_node,relation="DOCUMENTED_BY")
        # Liên kết giữa các chủ đề khi chúng cùng xuất hiện ở một nguồn.
        for d in self.docs:
            tags=d['topics']
            for i,a in enumerate(tags):
                for b in tags[i+1:]:
                    self.graph.add_edge("topic:"+a,"topic:"+b,relation="CO_OCCURS_IN",evidence=d['id'])

    def detect_topics(self, query):
        q=unicodedata.normalize("NFC",query.lower())
        plain=q.isascii()
        # Câu không dấu: bỏ các từ đơn quá ngắn vì dễ trùng nghĩa ("mat", "tim", "do", "kham").
        return [tag for tag, aliases in TOPIC_SYNONYMS.items()
                if _has_term([strip_accents(a) for a in aliases if " " in a or a.isascii() and len(a)>=3 and a!="tim"] if plain else aliases,q)]

    def in_domain(self, query):
        """Câu hỏi có thuộc phạm vi tiểu đường hay không. Ngoài phạm vi thì không gắn nguồn y tế."""
        q=unicodedata.normalize("NFC",query.lower())
        if q.isascii():
            return _has_term([strip_accents(t) for t in DOMAIN_TERMS if " " in t or t.isascii()],q)
        # Tên bệnh gõ sai dấu ("tiểu dường") vẫn được nhận.
        return _has_term(DOMAIN_TERMS,q) or _has_term(["tieu duong","dai thao duong","duong huyet"],strip_accents(q))

    def retrieve(self,query,k=3):
        query=query.strip()
        if not query or not self.in_domain(query):return []
        if query.isascii():scores=cosine_similarity(self.plain_vectorizer.transform([query.lower()]),self.plain_matrix)[0]
        else:scores=cosine_similarity(self.vectorizer.transform([query]),self.matrix)[0]
        topics=set(self.detect_topics(query))
        results=[]
        for i, d in enumerate(self.docs):
            overlap=len(topics.intersection(d['topics']))
            weighted_score=.79*float(scores[i])+.21*min(overlap,2)/2
            # Đoạn chỉ nói về thai kỳ / tiền tiểu đường mà câu hỏi không nhắc tới nhóm đó → giảm nửa điểm
            if (SPECIFIC_GROUPS & set(d['topics'])) - topics:weighted_score*=.5
            if weighted_score < .10:continue
            item={key:d[key] for key in ['id','title','text','source','url','section','topics']}
            item['score']=round(weighted_score,4)
            results.append(item)
        return sorted(results,key=lambda r:(-r['score'],r['id']))[:k]

    def graph_facts(self,query,limit=6):
        topics=set(self.detect_topics(query))
        facts=[]
        for tag in topics:
            node="topic:"+tag
            if node not in self.graph:continue
            label=self.graph.nodes[node].get('label',tag)
            docs=[t for _,t,d in self.graph.out_edges(node,data=True) if d.get('relation')=='DOCUMENTED_BY']
            facts.append({"entity":label,"relation":"DOCUMENTED_BY","document_count":len(set(docs))})
        return facts[:limit]

    def stats(self):
        return {'documents':len(self.docs),'nodes':self.graph.number_of_nodes(),
                'edges':self.graph.number_of_edges(), 'relation_types':sorted({d['relation'] for _,_,d in self.graph.edges(data=True)}),
                'topics':len(TOPIC_SYNONYMS)}
