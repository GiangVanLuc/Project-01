"""PyTorch MLP cho nhãn MÔ PHỎNG. Tuyệt đối không coi là mô hình y tế được thẩm định."""
import json
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, brier_score_loss, confusion_matrix, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .config import FEATURES, SYNTHETIC_SEED, MODEL_PATH, SCALER_PATH, METRICS_PATH, RESULTS
from .db import insert_dataset

class DiabetesMLP(nn.Module):
    def __init__(self, n_features=7):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(),
                                    nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def make_synthetic_data(n=3200, seed=SYNTHETIC_SEED):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 86, n)
    bmi = np.clip(rng.normal(26.5 + .05*(age-45), 5.1, n), 16, 48)
    family = rng.binomial(1, .34, n)
    activity = np.clip(rng.gamma(2, 57, n), 0, 600).round()
    # Dữ liệu liên quan có tương quan giả lập. KHÔNG mang ý nghĩa lâm sàng.
    latent = .55*(bmi-27) + .065*(age-47) + 3.5*family - .018*(activity-100)
    glucose = np.clip(103 + latent + rng.normal(0, 17, n), 60, 250)
    hba1c = np.clip(5.7 + .013*(glucose-100) + rng.normal(0, .45, n), 4, 11)
    bp = np.clip(118 + .34*(age-40) + .46*(bmi-27) + rng.normal(0, 13, n), 80, 205)
    # Đây là hàm sinh NHÃN NGUY CƠ ẢO, không phải hàm chẩn đoán.
    score = (-1.4 + .038*(age-45) + .12*(bmi-26)
             + .035*(glucose-105) + 1.12*(hba1c-5.7) + .008*(bp-120)
             + .6*family - .0028*(activity-100)
             + .003*(bmi-26)*(hba1c-5.7))
    prob = 1/(1+np.exp(-np.clip(score, -20, 20)))
    labels = rng.binomial(1, prob).astype(np.int64)
    X = np.column_stack([age,bmi,glucose,hba1c,bp,family,activity]).astype(np.float32)
    return X, labels


def evaluate_numpy(y_true, y_prob, threshold=.5):
    labels=(np.asarray(y_prob)>=threshold).astype(int)
    return {"accuracy":float(accuracy_score(y_true, labels)),
            "precision":float(precision_score(y_true, labels, zero_division=0)),
            "recall":float(recall_score(y_true, labels, zero_division=0)),
            "f1":float(f1_score(y_true, labels, zero_division=0)),
            "roc_auc":float(roc_auc_score(y_true, y_prob)),
            "brier":float(brier_score_loss(y_true, y_prob)),
            "confusion_matrix":confusion_matrix(y_true, labels).tolist(),
            "threshold":threshold}


def _predict_prob(model, tensor):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(tensor)).cpu().numpy()


def train(n=3200, seed=SYNTHETIC_SEED):
    torch.manual_seed(seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    X, y = make_synthetic_data(n, seed)
    idx=np.arange(len(y))
    train_idx, rest_idx=train_test_split(idx, test_size=.30, stratify=y, random_state=seed)
    val_idx, test_idx=train_test_split(rest_idx, test_size=.50, stratify=y[rest_idx], random_state=seed)
    split=np.array(["test"]*len(y), dtype=object)
    split[train_idx]="train"; split[val_idx]="val"
    scaler = StandardScaler().fit(X[train_idx]) # KHÔNG fit test/val.
    xt=torch.tensor(scaler.transform(X[train_idx]), dtype=torch.float32)
    xv=torch.tensor(scaler.transform(X[val_idx]), dtype=torch.float32)
    x_test=torch.tensor(scaler.transform(X[test_idx]), dtype=torch.float32)
    yt=torch.tensor(y[train_idx], dtype=torch.float32)
    yv=torch.tensor(y[val_idx], dtype=torch.float32)
    model = DiabetesMLP()
    optim=torch.optim.Adam(model.parameters(), lr=.003, weight_decay=.0005)
    criterion=nn.BCEWithLogitsLoss()
    history=[]; best=float("inf"); best_state=None; patience=0
    for epoch in range(1, 181):
        model.train()
        for batch in torch.randperm(len(xt)).split(128):
            optim.zero_grad()
            loss=criterion(model(xt[batch]), yt[batch])
            loss.backward(); optim.step()
        model.eval()
        with torch.no_grad():
            train_loss=float(criterion(model(xt),yt))
            val_loss=float(criterion(model(xv),yv))
        history.append({"epoch":epoch,"train_loss":round(train_loss,5),"val_loss":round(val_loss,5)})
        if val_loss < best-0.0005:
            best=val_loss; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}; patience=0
        else:
            patience+=1
            if patience>=17: break
    model.load_state_dict(best_state)
    val_prob=_predict_prob(model,xv)
    test_prob=_predict_prob(model,x_test)
    report = {
       "task":"simulated_binary_risk_classification", "data":"SYNTHETIC, not clinically validated",
       "seed":seed, "total":n, "split":{"train":len(train_idx),"val":len(val_idx),"test":len(test_idx)},
       "train_label_positive_rate":float(np.mean(y[train_idx])),
       "val":evaluate_numpy(y[val_idx],val_prob),"test":evaluate_numpy(y[test_idx],test_prob),
       "epochs_trained":len(history),"training_history":history,
       "important_note":"AUC/F1 là trên nhãn sinh giả lập. KHÔNG thể suy diễn hiệu năng chẩn đoán thực tế."
    }
    RESULTS.mkdir(exist_ok=True,parents=True); MODEL_PATH.parent.mkdir(exist_ok=True,parents=True)
    torch.save(model.state_dict(), MODEL_PATH)
    SCALER_PATH.write_text(json.dumps({"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"features":FEATURES},indent=2),encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    insert_dataset(X,y,split)
    np.savez_compressed(RESULTS/"test_predictions.npz",y_true=y[test_idx], y_prob=test_prob)
    return report

@dataclass
class Predictor:
    model: DiabetesMLP
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def load(cls):
        if not MODEL_PATH.exists() or not SCALER_PATH.exists():
            raise FileNotFoundError("Thiếu mô hình. Chạy python -m scripts.setup_demo trước.")
        m=DiabetesMLP()
        m.load_state_dict(torch.load(MODEL_PATH,map_location="cpu",weights_only=True))
        m.eval()
        info=json.loads(SCALER_PATH.read_text(encoding="utf-8"))
        if info["features"]!=FEATURES:raise ValueError("Thứ tự trường dữ liệu không khớp")
        return cls(m,np.array(info["mean"],dtype=np.float32), np.array(info["scale"],dtype=np.float32))

    def predict(self, input_obj):
        d=input_obj.model_dump() if hasattr(input_obj,"model_dump") else dict(input_obj)
        vec=np.array([[float(d[f]) for f in FEATURES]],dtype=np.float32)
        vec=(vec-self.mean)/self.scale
        tensor=torch.tensor(vec,dtype=torch.float32)
        probability=float(_predict_prob(self.model,tensor)[0])
        return {"simulation_score":round(probability,4),
                "simulation_class":"Cờ nguy cơ mô phỏng cao" if probability>=.5 else "Cờ nguy cơ mô phỏng thấp",
                "model":"PyTorch MLP (7→32→16→1)","clinical_validity":"NOT_VALIDATED"}

    def local_sensitivity(self, input_obj, top_k=4):
        """Độ nhạy đầu ra khi tăng một biến 0,2 độ lệch chuẩn.
        KHÔNG PHẢI giải thích nhân quả, y khoa hay SHAP.
        """
        d=input_obj.model_dump() if hasattr(input_obj,"model_dump") else dict(input_obj)
        vec=np.array([float(d[f]) for f in FEATURES],dtype=np.float32)
        base=(vec-self.mean)/self.scale
        rows=[]
        for i,f in enumerate(FEATURES):
            pert=base.copy();pert[i]+=.2
            x=torch.tensor(pert.reshape(1,-1),dtype=torch.float32)
            pred=float(_predict_prob(self.model,x)[0])
            rows.append({'feature':f,'delta_probability_plus_0_2sd':round(pred-float(_predict_prob(self.model,torch.tensor(base.reshape(1,-1),dtype=torch.float32))[0]),4)})
        return sorted(rows,key=lambda r:abs(r['delta_probability_plus_0_2sd']),reverse=True)[:top_k]
