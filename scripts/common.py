"""Portable readers and the frozen third-generation PCA projection."""
from pathlib import Path
import csv, json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def project(rows,root=ROOT):
    m=json.loads((root/'metadata/pca_parameters.json').read_text())
    x=np.log1p([[float(r[k]) for k in m['feature_columns']] for r in rows])
    return ((x-np.array(m['log_mean']))/np.array(m['log_sample_sd']))@np.array(m['loadings'])

def save_json(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
