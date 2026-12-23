from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DB_PATH = DATA / "diabetes_demo.db"
MODEL_PATH = MODELS / "diabetes_mlp.pt"
SCALER_PATH = MODELS / "scaler.json"
METRICS_PATH = RESULTS / "ml_metrics.json"
KNOWLEDGE_PATH = DATA / "knowledge.json"
AGENT_LOG_PATH = RESULTS / "agent_demo.json"
SYNTHETIC_SEED = 2026
DISCLAIMER = (
    "ĐÂY LÀ DEMO GIÁO DỤC dùng dữ liệu mô phỏng; kết quả KHÔNG phải chẩn đoán, "
    "KHÔNG được dùng để lựa chọn thuốc, liều insulin hoặc thay thế nhân viên y tế. "
    "Người có triệu chứng bất thường hoặc kết quả xét nghiệm đáng lo ngại "
    "nên liên hệ cơ sở y tế."
)
FEATURES = ["age", "bmi", "fasting_glucose", "hba1c", "systolic_bp", "family_history", "activity_minutes"]
FEATURE_LABELS = {
    "age": "Tuổi", "bmi": "BMI (kg/m²)",
    "fasting_glucose": "Glucose lúc đói (mg/dL)", "hba1c": "HbA1c (%)",
    "systolic_bp": "Huyết áp tâm thu (mmHg)", "family_history": "Tiền sử gia đình",
    "activity_minutes": "Phút vận động/tuần"
}
