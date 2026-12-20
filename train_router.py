"""Fit a small supervised multiclass logistic classifier; dependencies needed
only for retraining, not inference. Dev tuning does not access test data."""
import json, base64, struct, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
import router, quality

ROOT=Path(__file__).resolve().parent
def read_data():
    rows=[]; label=None; split=0
    for line in (ROOT/'training/topics.txt').read_text(encoding='utf-8').splitlines():
        if line.startswith('['): label=line[1:-1];split=0
        elif line=='--': split+=1
        elif line.strip(): rows.append((label,split,line.strip()))
    assert len({x[2] for x in rows})==len(rows)
    return [[(y,q) for y,s,q in rows if s==i] for i in range(3)]

def matrix(rows):
    vals=[];cols=[];ptr=[0]
    for _,q in rows:
        for i,v in router.features(q).items():cols.append(i);vals.append(v)
        ptr.append(len(vals))
    return csr_matrix((vals,cols,ptr),shape=(len(rows),router.DIM))

def baseline(q):
    return [c['id'] for c in quality.lexical_retrieve(q)] if hasattr(quality,'lexical_retrieve') else [c['id'] for c in quality.retrieve(q)]

def choose_fallback(rank,threshold,margin):
    if not rank or rank[0][0]=='other' or rank[0][1]<threshold or rank[0][1]-rank[1][1]<margin:return []
    return [rank[0][0]]

def score(rows,probs,labels,threshold,margin,hybrid):
    good=0; relevant=0; negative=0; abstain=0; wrong=0; missed=0; out=[]
    for (y,q),p in zip(rows,probs):
        pred=baseline(q)
        if hybrid and not pred:
            pred=choose_fallback(sorted(zip(labels,p),key=lambda x:-x[1]),threshold,margin)
        ok=(not pred if y=='other' else y in pred)
        good+=ok; relevant+=y!='other';negative+=y=='other'
        abstain+=not pred
        wrong+=bool(pred and (y=='other' or y not in pred))
        missed+=bool(not pred and y!='other')
        out.append({'prompt':q,'expected':y,'retrieved':pred,'correct':ok})
    return dict(correct=good,total=len(rows),accuracy=round(good/len(rows),4),wrong_retrievals=wrong,missed_relevant=missed,abstentions=abstain,examples=out)

def main():
    start=time.perf_counter()
    train,dev,test=read_data(); x=matrix(train); y=[k for k,_ in train]
    clf=LogisticRegression(C=18,max_iter=700,random_state=17)
    clf.fit(x,y)
    labels=list(clf.classes_)
    weights=clf.coef_; scale=float(np.max(np.abs(weights))/32760)
    quant=np.rint(weights/scale).astype('<i2')
    def probabilities(rows):
        z=matrix(rows)@(quant.astype(float)*scale).T+clf.intercept_
        z-=z.max(axis=1,keepdims=True)
        e=np.exp(z);return e/e.sum(axis=1,keepdims=True)
    devp=probabilities(dev)
    # Choose only from dev; discourage irrelevant injection more than abstention.
    choices=[]
    for t in (0.06,0.08,0.10,0.12,0.15,0.18,0.22,0.28,0.35):
        for m in (0.015,0.025,0.04,0.06,0.08,0.12):
            r=score(dev,devp,labels,t,m,True)
            choices.append((r['correct']-4*r['wrong_retrievals'], -r['wrong_retrievals'],t,m))
    _,_,t,m=max(choices)
    d=dict(dimension=router.DIM,labels=labels,scale=scale,bias=clf.intercept_.tolist(),weights=base64.b64encode(quant.tobytes()).decode(),threshold=t,margin=m)
    (ROOT/'training/router_weights.json').write_text(json.dumps(d,separators=(',',':')),encoding='utf-8')
    testp=probabilities(test)
    rawpred=[labels[int(np.argmax(p))] for p in testp]
    report=dict(train_rows=len(train),dev_rows=len(dev),test_rows=len(test),classes=len(labels),parameters=int(weights.size+clf.intercept_.size),threshold=t,margin=m,training_seconds=round(time.perf_counter()-start,3),classifier_top1=sum(a==b for a,(b,_) in zip(rawpred,test)),dev_baseline=score(dev,devp,labels,t,m,False),dev_hybrid=score(dev,devp,labels,t,m,True),test_baseline=score(test,testp,labels,t,m,False),test_hybrid=score(test,testp,labels,t,m,True))
    (ROOT/'training/router_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:({i:j for i,j in v.items() if i!='examples'} if isinstance(v,dict) else v) for k,v in report.items()},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
