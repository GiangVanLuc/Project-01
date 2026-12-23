"""Mô hình 3 lớp huấn luyện trên DỮ LIỆU THẬT CDC BRFSS 2015 (UCI #891, 253.680 bản ghi).

Nhãn là tình trạng TỰ KHAI BÁO trong khảo sát: 0 = không ghi nhận, 1 = tiền tiểu đường, 2 = tiểu đường.
Đây là phân loại nhãn khảo sát, KHÔNG phải chẩn đoán hay điểm nguy cơ cá nhân đã được thẩm định.
Huấn luyện: python -m scripts.train_cdc  →  results/cdc/{cdc_mlp_3class.pt, preprocessor.joblib, cdc_metrics.json}
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .config import RESULTS

CDC_DIR = RESULTS / "cdc"
CDC_MODEL_PATH = CDC_DIR / "cdc_mlp_3class.pt"
CDC_PRE_PATH = CDC_DIR / "preprocessor.joblib"
CDC_METRICS_PATH = CDC_DIR / "cdc_metrics.json"
CDC_DECISION_PATH = CDC_DIR / "decision.json"  # tạo bằng: python -m scripts.tune_cdc

CDC_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age",
    "Education", "Income",
]
CDC_LABELS_VI = {0: "Không ghi nhận tiểu đường", 1: "Tiền tiểu đường", 2: "Tiểu đường"}
CDC_FEATURE_VI = {
    "HighBP": "Huyết áp cao", "HighChol": "Cholesterol cao", "CholCheck": "Kiểm tra cholesterol trong 5 năm",
    "BMI": "BMI", "Smoker": "Từng hút ≥100 điếu thuốc", "Stroke": "Từng đột quỵ",
    "HeartDiseaseorAttack": "Bệnh tim mạch vành / nhồi máu cơ tim", "PhysActivity": "Có vận động trong 30 ngày",
    "Fruits": "Ăn trái cây mỗi ngày", "Veggies": "Ăn rau mỗi ngày", "HvyAlcoholConsump": "Uống nhiều rượu bia",
    "AnyHealthcare": "Có bảo hiểm y tế", "NoDocbcCost": "Không đi khám vì chi phí",
    "GenHlth": "Sức khỏe tổng quát (1 rất tốt – 5 kém)", "MentHlth": "Số ngày tinh thần không tốt / 30",
    "PhysHlth": "Số ngày thể chất không tốt / 30", "DiffWalk": "Khó khăn khi đi bộ / leo cầu thang",
    "Sex": "Giới tính nam", "Age": "Nhóm tuổi BRFSS (1–13)", "Education": "Học vấn (1–6)",
    "Income": "Thu nhập (1–8)",
}
BINARY = {"HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
          "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"}
# Yếu tố người dùng có thể thay đổi được — dùng cho phân tích "nếu ... thì" (không phải nhân quả).
MODIFIABLE = {"HighBP": 0, "HighChol": 0, "Smoker": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
              "HvyAlcoholConsump": 0}


def age_to_brfss_bucket(age: int) -> int:
    """Quy đổi tuổi thật sang 13 nhóm tuổi của BRFSS (_AGEG5YR): 1 = 18–24, 2 = 25–29, …, 13 = 80+."""
    if age < 25:
        return 1
    return min(13, (int(age) - 25) // 5 + 2)


class CDCMLP(nn.Module):
    """21 → 64 → 32 → 3, ReLU, Dropout 0.15. Giữ nguyên tên lớp `net` để nạp state_dict đã lưu."""

    def __init__(self, n_features=21):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(.15),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, x):
        return self.net(x)


@dataclass
class CDCPredictor:
    model: CDCMLP
    pre: object
    metrics: dict
    decision: dict | None = None

    @classmethod
    def available(cls) -> bool:
        return CDC_MODEL_PATH.exists() and CDC_PRE_PATH.exists()

    @classmethod
    def load(cls) -> "CDCPredictor":
        if not cls.available():
            raise FileNotFoundError("Chưa có mô hình CDC. Chạy: python -m scripts.train_cdc")
        import joblib
        model = CDCMLP(len(CDC_FEATURES))
        model.load_state_dict(torch.load(CDC_MODEL_PATH, map_location="cpu", weights_only=True))
        model.eval()
        metrics = json.loads(CDC_METRICS_PATH.read_text(encoding="utf-8")) if CDC_METRICS_PATH.exists() else {}
        decision = json.loads(CDC_DECISION_PATH.read_text(encoding="utf-8")) if CDC_DECISION_PATH.exists() else None
        return cls(model, joblib.load(CDC_PRE_PATH), metrics, decision)

    def _proba(self, rows: np.ndarray) -> np.ndarray:
        x = self.pre.transform(rows).astype("float32")
        with torch.inference_mode():
            return torch.softmax(self.model(torch.tensor(x)), dim=-1).numpy()

    @staticmethod
    def _row(record) -> np.ndarray:
        d = record.model_dump() if hasattr(record, "model_dump") else dict(record)
        return np.array([[float(d[f]) for f in CDC_FEATURES]], dtype=np.float32)

    def predict(self, record) -> dict:
        row = self._row(record)
        p = self._proba(row)[0]
        # Có decision.json thì nhân hệ số lớp (chọn trên tập kiểm định) trước khi lấy lớp cao nhất.
        label = int((p * (self.decision["multipliers"] if self.decision else 1)).argmax())
        return {
            "label": label, "label_vi": CDC_LABELS_VI[label],
            "class_scores": {CDC_LABELS_VI[i]: round(float(p[i]), 4) for i in range(3)},
            "any_diabetes_score": round(float(p[1] + p[2]), 4),
            "screening": self.screening(float(p[1] + p[2])),
            "what_if": self.what_if(row, float(p[1] + p[2])),
            "model": "PyTorch MLP 21→64→32→3 (CDC BRFSS 2015, dữ liệu thật)",
            "test_metrics": self.summary_metrics(),
            "clinical_validity": "NOT_VALIDATED",
            "note": "Nhãn khảo sát tự khai báo; không phải chẩn đoán. Điểm là đầu ra softmax, chưa hiệu chỉnh xác suất.",
        }

    def screening(self, score: float) -> dict | None:
        """Sàng lọc hai nhóm: gộp tiền tiểu đường và tiểu đường. Ưu tiên không bỏ sót nên có nhiều cảnh báo giả."""
        if not self.decision:
            return None
        t, d = self.decision["test_screening"], self.decision["screen_threshold"]
        return {"flag": bool(score >= d), "score": round(score, 4), "threshold": round(d, 4),
                "test_recall": round(t["recall"], 4), "test_precision": round(t["precision"], 4),
                "test_specificity": round(t["specificity"], 4),
                "test_recall_prediabetes": round(t["recall_prediabetes"], 4)}

    def what_if(self, row: np.ndarray, base: float, top_k: int = 4) -> list[dict]:
        """Đổi từng yếu tố thay đổi được sang giá trị 'lành mạnh' và xem điểm (tiền) tiểu đường đổi bao nhiêu.
        Chỉ mô tả hành vi của mô hình trên dữ liệu khảo sát, KHÔNG phải quan hệ nhân quả."""
        out = []
        candidates = []
        for f, healthy in MODIFIABLE.items():
            i = CDC_FEATURES.index(f)
            if row[0, i] != healthy:
                alt = row.copy(); alt[0, i] = healthy
                candidates.append((f, f"{CDC_FEATURE_VI[f]}: {int(row[0, i])} → {healthy}", alt))
        i = CDC_FEATURES.index("BMI")
        if row[0, i] > 25:
            alt = row.copy(); alt[0, i] = max(25.0, row[0, i] - 3)
            candidates.append(("BMI", f"BMI: {row[0, i]:.1f} → {alt[0, i]:.1f}", alt))
        if not candidates:
            return []
        probs = self._proba(np.vstack([c[2] for c in candidates]))
        for (f, text, _), p in zip(candidates, probs):
            out.append({"feature": f, "change": text, "delta": round(float(p[1] + p[2]) - base, 4)})
        return sorted(out, key=lambda r: r["delta"])[:top_k]

    def summary_metrics(self) -> dict | None:
        t = self.metrics.get("test")
        if t and self.decision:  # số liệu của đúng luật quyết định đang dùng; AUC không đổi
            t = {**self.decision["test_tuned"], "roc_auc_ovr_macro": t.get("roc_auc_ovr_macro")}
        if not t:
            return None
        b = self.metrics.get("baseline_test", {})
        return {"accuracy": round(t["accuracy"], 4), "macro_f1": round(t["macro_f1"], 4),
                "balanced_accuracy": round(t["balanced_accuracy"], 4),
                "roc_auc_ovr_macro": round(t["roc_auc_ovr_macro"], 4) if t.get("roc_auc_ovr_macro") else None,
                "baseline_macro_f1": round(b.get("macro_f1", 0), 4),
                "prediabetes_recall": round(t["per_class"]["1"]["recall"], 4),
                "test_size": self.metrics.get("split", {}).get("test"),
                "total_records": self.metrics.get("total")}
