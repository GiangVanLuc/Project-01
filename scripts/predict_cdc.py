"""Predict survey labels with a trained *CDC* model, never with the synthetic one."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import torch
from scripts.train_cdc import CDCMLP, FEATURES, ROOT

def predict(record:dict,folder:Path):
    needed=[name for name in FEATURES if name not in record]
    if needed:raise ValueError('Thieu 21 chi so: '+', '.join(needed))
    scaler=joblib.load(folder/'preprocessor.joblib')
    model=CDCMLP()
    model.load_state_dict(torch.load(folder/'cdc_mlp_3class.pt',map_location='cpu',weights_only=True))
    model.eval()
    X=scaler.transform(np.array([[float(record[k]) for k in FEATURES]],dtype=np.float32))
    with torch.inference_mode(): p=torch.softmax(model(torch.tensor(X,dtype=torch.float32)),dim=-1).numpy()[0]
    return {'predicted_survey_label':int(p.argmax()),'class_scores':{str(i):round(float(p[i]),6) for i in range(3)},'clinical_validity':'NOT_VALIDATED'}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input-json',required=True,type=Path)
    p.add_argument('--model-dir',type=Path,default=ROOT/'results/cdc')
    a=p.parse_args()
    print(json.dumps(predict(json.loads(a.input_json.read_text(encoding='utf-8')),a.model_dir),ensure_ascii=False,indent=2))
