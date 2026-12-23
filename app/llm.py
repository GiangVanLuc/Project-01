"""LLM tùy chọn, mặc định demo offline dùng bộ tổng hợp dựa trên bằng chứng.
Có thể kết nối server tương thích OpenAI /v1/chat/completions bằng các biến môi trường.
Không gửi dữ liệu bệnh nhân thô cho API. Chỉ chuyển câu hỏi, nguồn và kết quả chung.
"""
import json
import os
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

class OptionalLLM:
    def __init__(self):
        self.endpoint=os.environ.get('DIABETES_LLM_URL','').strip()
        self.key=os.environ.get('DIABETES_LLM_KEY','').strip()
        self.model=os.environ.get('DIABETES_LLM_MODEL','').strip()

    @property
    def enabled(self):return bool(self.endpoint and self.model)

    def generate(self,question,prediction_label,evidence):
        if not self.enabled:return None
        if not self.endpoint.startswith('https://') and not self.endpoint.startswith('http://localhost'):
            raise ValueError('Chỉ cho phép HTTPS hoặc localhost để hạn chế rò rỉ thông tin')
        compact='\n'.join(f"[{d['id']}] {d['text']}" for d in evidence)
        prompt=(f"Câu hỏi: {question}\nNhãn mô phỏng: {prediction_label}\nNguồn được phép sử dụng:\n{compact}\n"
                "Trả lời bằng tiếng Việt ngắn gọn, trích nguồn [ID]. Không thêm kiến thức ngoài nguồn. "
                "Không chẩn đoán hay đề xuất thuốc, liều dùng. Khi thiếu bằng chứng hãy nói rõ.")
        payload={'model':self.model,'temperature':0,'max_tokens':400,
                 'messages':[{'role':'system','content':'Bạn là trợ lý kiến thức giáo dục, không phải bác sĩ. Chống hallucination. Không chẩn đoán hoặc kê đơn.'},
                             {'role':'user','content':prompt}]}
        headers={'Content-Type':'application/json'}
        if self.key:headers['Authorization']='Bearer '+self.key
        req=Request(self.endpoint,data=json.dumps(payload).encode('utf-8'),headers=headers,method='POST')
        try:
            with urlopen(req,timeout=12) as response:
                data=json.loads(response.read(200000).decode('utf-8'))
            return str(data['choices'][0]['message']['content']).strip()
        except (URLError,HTTPError,ValueError,KeyError,IndexError,TimeoutError):
            return None
