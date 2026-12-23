"""Train a 3-class PyTorch classifier on the *real* BRFSS 2015 CDC indicators CSV.

Usage: python -m scripts.train_cdc --csv data/cdc/diabetes_012_health_indicators_BRFSS2015.csv

This module NEVER falls back to synthetic clinical data. It fails if the real CSV is absent.
The trained model is separate from the educational synthetic demonstrator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from app.cdc import CDCMLP  # cùng kiến trúc với ứng dụng web (21→64→32→3)

ROOT = Path(__file__).resolve().parent.parent
FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age",
    "Education", "Income",
]
TARGET = "Diabetes_012"
LABELS = {0:"Khong ghi nhan tieu duong", 1:"Tien tieu duong", 2:"Tieu duong"}

def metrics(y, pred, proba=None):
    result={
        'accuracy': float(accuracy_score(y,pred)),
        'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'macro_precision':float(precision_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
        'macro_recall':float(recall_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
        'macro_f1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
        'weighted_f1':float(f1_score(y,pred,labels=[0,1,2],average='weighted',zero_division=0)),
        'confusion_matrix':confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
        'per_class':classification_report(y,pred,labels=[0,1,2],output_dict=True,zero_division=0),
    }
    if proba is not None:
        try:
            result['roc_auc_ovr_macro']=float(roc_auc_score(y,proba,labels=[0,1,2],multi_class='ovr',average='macro'))
        except ValueError:
            result['roc_auc_ovr_macro']=None
    return result


def plot_outputs(out_dir, hist, y_test, pred, counts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True,exist_ok=True)
    fig, ax=plt.subplots(figsize=(7.2,3.8))
    ax.bar(['0 - No diabetes','1 - Pre-diabetes','2 - Diabetes'],[counts[str(i)] for i in [0,1,2]])
    ax.set_title('Class distribution in loaded BRFSS data');ax.set_ylabel('Number of records')
    fig.tight_layout();fig.savefig(out_dir/'cdc_class_distribution.png',dpi=160);plt.close(fig)
    fig, ax=plt.subplots(figsize=(6.3,4.0))
    ax.plot([h['epoch'] for h in hist],[h['train_loss'] for h in hist],label='Training loss')
    ax.plot([h['epoch'] for h in hist],[h['val_loss'] for h in hist],label='Validation loss')
    ax.set(xlabel='Epoch',ylabel='Cross entropy loss',title='PyTorch MLP training curves')
    ax.legend(); fig.tight_layout();fig.savefig(out_dir/'cdc_training_curves.png',dpi=160);plt.close(fig)
    cm=confusion_matrix(y_test,pred,labels=[0,1,2]); fig, ax=plt.subplots(figsize=(5.2,4.4))
    im=ax.imshow(cm,cmap='Blues')
    for r in range(3):
        for c in range(3): ax.text(c,r,str(cm[r,c]),ha='center',va='center')
    ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2]);ax.set_xlabel('Predicted');ax.set_ylabel('Actual')
    ax.set_title('CDC test confusion matrix');fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(out_dir/'cdc_confusion_matrix.png',dpi=160);plt.close(fig)


def train_csv(csv:Path,output:Path,seed=2026,epochs=35,batch_size=512,limit=None,weighting='sqrt'):
    if not csv.is_file():
        raise FileNotFoundError(f'Chua co CSV goc tai {csv}. Tai ban 3 lop tu UCI 891; khong thay bang data mo phong.')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    df=pd.read_csv(csv)
    missing=[f for f in [TARGET]+FEATURES if f not in df.columns]
    if missing:raise ValueError(f'CSV sai schema. Thieu: {missing}. Can file diabetes_012...csv.')
    if set(df[TARGET].dropna().unique())!={0,1,2}:
        raise ValueError('Nhãn phải là 0, 1, 2 trong cột Diabetes_012.')
    df=df[[TARGET]+FEATURES].copy()
    for name in df.columns: df[name]=pd.to_numeric(df[name],errors='coerce')
    df=df.dropna(subset=[TARGET]);df[TARGET]=df[TARGET].astype(int)
    if limit is not None and limit<len(df):
        _,df=train_test_split(df,test_size=limit,random_state=seed,stratify=df[TARGET])
    X=df[FEATURES].to_numpy(dtype=np.float32)
    y=df[TARGET].to_numpy(dtype=np.int64)
    indices=np.arange(len(y))
    idx_train,idx_hold=train_test_split(indices,test_size=.30,random_state=seed,stratify=y)
    idx_val,idx_test=train_test_split(idx_hold,test_size=.50,random_state=seed,stratify=y[idx_hold])
    pre=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    xtr=pre.fit_transform(X[idx_train]).astype('float32')
    xval=pre.transform(X[idx_val]).astype('float32')
    xte=pre.transform(X[idx_test]).astype('float32')
    yt=y[idx_train];yv=y[idx_val];ys=y[idx_test]
    baseline=DummyClassifier(strategy='most_frequent').fit(xtr,yt)
    base_metrics=metrics(ys,baseline.predict(xte))
    m=CDCMLP(len(FEATURES))
    # Moderate class weights reduce minority collapse without claiming clinical calibration.
    frequency=np.bincount(yt,minlength=3).astype('float64')
    # 'sqrt'     : trọng số = sqrt(N / (3·n_lớp))  — nhẹ, giữ accuracy cao, lớp tiền tiểu đường dễ bị bỏ qua
    # 'balanced' : trọng số = N / (3·n_lớp)        — mạnh, tăng recall lớp hiếm, giảm accuracy
    weights=frequency.sum()/(3*frequency)
    if weighting=='sqrt':weights=np.sqrt(weights)
    weights=weights/weights.mean()
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    optimizer=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=1e-4)
    xtrain=torch.tensor(xtr);ytrain=torch.tensor(yt)
    xvalid=torch.tensor(xval);yvalid=torch.tensor(yv)
    hist=[];best=0.;best_state=None;patience=0
    for epoch in range(1,epochs+1):
        m.train()
        for ids in torch.randperm(len(xtrain)).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(m(xtrain[ids]),ytrain[ids]);loss.backward();optimizer.step()
        m.eval()
        with torch.inference_mode():
            ltr=float(criterion(m(xtrain),ytrain));lv=float(criterion(m(xvalid),yvalid))
            pv=m(xvalid).argmax(dim=1).numpy()
        val_f1=float(f1_score(yv,pv,average='macro',zero_division=0))
        hist.append({'epoch':epoch,'train_loss':round(ltr,5),'val_loss':round(lv,5),'val_macro_f1':round(val_f1,5)})
        if val_f1>best+0.0002:
            best=val_f1;best_state={k:v.detach().clone() for k,v in m.state_dict().items()};patience=0
        else:
            patience+=1
            if patience>=8:break
    if best_state is not None:m.load_state_dict(best_state)
    m.eval()
    with torch.inference_mode():
        pval=torch.softmax(m(torch.tensor(xval)),dim=-1).numpy()
        ptest=torch.softmax(m(torch.tensor(xte)),dim=-1).numpy()
    pred_val=pval.argmax(axis=1);pred_test=ptest.argmax(axis=1)
    counts={str(i):int((y==i).sum()) for i in range(3)}
    output.mkdir(parents=True,exist_ok=True)
    import joblib
    joblib.dump(pre,output/'preprocessor.joblib')
    torch.save(m.state_dict(),output/'cdc_mlp_3class.pt')
    filehash=hashlib.sha256(csv.read_bytes()).hexdigest()
    res={
       'status':'measured_on_loaded_csv','data_source':'CDC Diabetes Health Indicators / BRFSS 2015 (UCI #891)',
       'source_url':'https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators',
       'source_file':csv.name,'source_sha256':filehash,'seed':seed,'features':FEATURES,
       'target':TARGET,'label_names':LABELS,'total':len(df),'class_counts':counts,
       'split':{'train':len(idx_train),'validation':len(idx_val),'test':len(idx_test)},
       'method':'stratified 70/15/15; train-only imputation/scaling; weighted 21-64-32-3 MLP',
       'epochs':len(hist),'weighting':weighting,'class_weighting':weights.tolist(),
       'baseline_test':base_metrics,'validation':metrics(yv,pred_val,pval),
       'test':metrics(ys,pred_test,ptest),'training_history':hist,
       'interpretation':'Survey-label classification; not clinical diagnosis or a validated individual risk score.',
    }
    (output/'cdc_metrics.json').write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding='utf-8')
    plot_outputs(output,hist,ys,pred_test,counts)
    print('CDC training completed. Test:',json.dumps({k:res['test'][k] for k in ['accuracy','macro_f1','balanced_accuracy','macro_recall']},indent=2))
    return res

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path,default=ROOT/'data/cdc/diabetes_012_health_indicators_BRFSS2015.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results/cdc')
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--epochs',type=int,default=35)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--weighting',choices=['sqrt','balanced'],default='sqrt')
    parser.add_argument('--limit',type=int,default=None,help='Only for a smoke check; full data required for report')
    args=parser.parse_args()
    train_csv(args.csv,args.output,args.seed,args.epochs,args.batch_size,args.limit,args.weighting)
