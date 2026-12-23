from pydantic import BaseModel, Field, field_validator
from typing import Literal

class PatientInput(BaseModel):
    age: int = Field(45, ge=18, le=90, description="Tuổi - người lớn từ 18 đến 90")
    bmi: float = Field(26, ge=14, le=55, description="Chỉ số BMI")
    fasting_glucose: float = Field(105, ge=55, le=300, description="Đường huyết lúc đói mg/dL")
    hba1c: float = Field(5.9, ge=3.5, le=14, description="HbA1c %")
    systolic_bp: float = Field(125, ge=75, le=230, description="Huyết áp tâm thu mmHg")
    family_history: int = Field(0, ge=0, le=1, description="Gia đình có tiền sử tiểu đường 0/1")
    activity_minutes: int = Field(120, ge=0, le=700, description="Phút vận động mỗi tuần")

B = lambda d: Field(0, ge=0, le=1, description=d)  # noqa: E731 — biến nhị phân BRFSS 0/1

class CDCInput(BaseModel):
    """21 chỉ số của khảo sát CDC BRFSS 2015 (đúng tên cột trong CSV gốc)."""
    HighBP: int = B("Được bác sĩ nói là huyết áp cao")
    HighChol: int = B("Được nói là cholesterol cao")
    CholCheck: int = Field(1, ge=0, le=1, description="Kiểm tra cholesterol trong 5 năm")
    BMI: float = Field(26, ge=12, le=98)
    Smoker: int = B("Từng hút ít nhất 100 điếu thuốc")
    Stroke: int = B("Từng bị đột quỵ")
    HeartDiseaseorAttack: int = B("Bệnh mạch vành hoặc nhồi máu cơ tim")
    PhysActivity: int = Field(1, ge=0, le=1, description="Vận động ngoài công việc trong 30 ngày")
    Fruits: int = Field(1, ge=0, le=1, description="Ăn trái cây ≥1 lần/ngày")
    Veggies: int = Field(1, ge=0, le=1, description="Ăn rau ≥1 lần/ngày")
    HvyAlcoholConsump: int = B("Nam >14, nữ >7 ly/tuần")
    AnyHealthcare: int = Field(1, ge=0, le=1, description="Có bảo hiểm/chương trình y tế")
    NoDocbcCost: int = B("Không đi khám vì chi phí trong 12 tháng")
    GenHlth: int = Field(3, ge=1, le=5, description="1 rất tốt … 5 kém")
    MentHlth: int = Field(0, ge=0, le=30)
    PhysHlth: int = Field(0, ge=0, le=30)
    DiffWalk: int = B("Khó khăn khi đi bộ/leo cầu thang")
    Sex: int = B("0 = nữ, 1 = nam")
    Age: int = Field(6, ge=1, le=13, description="Nhóm tuổi BRFSS: 1=18–24 … 13=80+")
    Education: int = Field(5, ge=1, le=6)
    Income: int = Field(6, ge=1, le=8)

class AssistantRequest(BaseModel):
    patient: PatientInput
    cdc: CDCInput | None = Field(None, description="Tùy chọn: 21 chỉ số BRFSS để chạy mô hình dữ liệu thật CDC")
    question: str = Field("Giải thích kết quả và nên tìm hiểu điều gì?", min_length=3, max_length=600)
    response_style: Literal["auto", "concise", "detailed"] = "auto"
    routing: Literal["auto", "full"] = Field("auto", description="auto: Coordinator chọn Agent theo câu hỏi; full: chạy đủ Agent")

    @field_validator("question")
    @classmethod
    def strip_question(cls, v):
        value = v.strip()
        if len(value) < 3:
            raise ValueError("Câu hỏi không được để trống")
        return value

class FeedbackRequest(BaseModel):
    trace_id: str = Field(min_length=8, max_length=100)
    helpful: bool
