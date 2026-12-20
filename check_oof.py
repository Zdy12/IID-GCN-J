"""Local private check for the 3001-person study. Output is aggregate only."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from iidgcn.engine import metrics

def read(path):
    rows = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for line in csv.DictReader(f):
            k = int(line['repeat']),line['id']
            if not k[1].strip() or k in rows:
                raise ValueError("Missing ID or duplicated participant within repeat")
            p=float(line['p_mdd'])
            if not 0 <= p <= 1 or int(line['prediction']) != int(p > 0.5):
                raise ValueError("Invalid probability or threshold mismatch")
            rows[k]=(int(line['fold']),int(line['label']),p)
    if len(rows)!=30010:
        raise ValueError("Expected 30,010 out-of-fold rows")
    ids=sorted({i for r,i in rows})
    if len(ids)!=3001:
        raise ValueError("Expected 3,001 unique participants")
    y=np.array([rows[1,i][1] for i in ids])
    if (y==1).sum()!=1660 or (y==0).sum()!=1341:
        raise ValueError('Unexpected class counts')
    result=[]
    for r in range(1,11):
        vals=np.array([rows[r,i] for i in ids])
        if not np.array_equal(vals[:,1],y):
            raise ValueError("Inconsistent labels")
        if not np.all((vals[:,0]>=1)&(vals[:,0]<=5)):
            raise ValueError("Invalid fold number")
        for f in range(1,6):
            mask=vals[:,0]==f
            if mask.sum() not in [600,601] or y[mask].sum()!=332:
                raise ValueError('Unexpected test fold size or class balance')
            result.append(metrics(y[mask],vals[mask,2]))
    names=list(result[0])
    a=np.array([[x[k] for k in names] for x in result])
    print('Metric   mean     sample SD (%)')
    for k,m,s in zip(names,a.mean(0),a.std(0,ddof=1)):
        print(f'{k:5} {m:9.5f} {s:9.5f}')
    return {k:v[:2] for k,v in rows.items()},names,a

def compare(names,d,ratio):
    m=d.mean(0)
    se=np.sqrt(1/len(d)+ratio)*d.std(0,ddof=1)
    if np.any(se==0):
        raise ValueError('Zero-variance paired differences. Check duplicate outputs.')
    p=2*t.sf(abs(m/se),len(d)-1)
    order=p.argsort()
    holm=np.empty_like(p)
    holm[order]=np.minimum(1,np.maximum.accumulate(np.arange(len(p),0,-1)*p[order]))
    width=t.ppf(.975,len(d)-1)*se
    print(f'ratio={ratio:.8f}, df={len(d)-1}, 95% marginal CIs, Holm over 5')
    for i,k in enumerate(names):
        print(f'{k}: {m[i]:+.5f} pp [{m[i]-width[i]:.5f}, {m[i]+width[i]:.5f}] p={p[i]:.7g} Holm={holm[i]:.7g}')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions')
    parser.add_argument('reference',nargs='?')
    arg=parser.parse_args()
    keys,names,a=read(arg.predictions)
    if arg.reference:
        keys2,names2,b=read(arg.reference)
        if keys!=keys2 or names!=names2:
            raise ValueError('Unpaired folds, identities, labels or metrics')
        for ratio in (1/4,1/3):
            compare(names,a-b,ratio)
