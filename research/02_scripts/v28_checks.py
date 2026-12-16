"""Additional sensitivity analyses and independent checks on counts and bootstrap code."""
from itertools import combinations
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from v28_inputs import OUT,CACHE,ROOT,SM,HIST,sha
from v28_rank import SEEDS,ARCHES,ARMS,sampling,small_samples,resamples,audit,sizes
P=ROOT/'03_models_and_outputs/v28/predictions'

def brute(a,b,y,k):
    x,z=(set(sorted(range(len(s)),key=lambda j:-s[j])[:k]) for s in (a,b))
    ny=lambda group:sum(int(y[ix]) for ix in group)
    return [len(x&z),len(x-z),ny(x),ny(z),ny(x-z),ny(z-x)]
def tests():
    rng=np.random.default_rng(643)
    for n in [60,111]:
        a,b=rng.normal(size=(2,n))
        y=rng.integers(0,2,n)
        w=resamples(np.arange(n)//3,count=100)
        arr=sampling(a,b,y,w)
        for rep,row in enumerate(w):
            ids=np.repeat(np.arange(n),row)
            k=sizes(len(ids))[1]
            _,d,p,q,ex,_=brute(a[ids],b[ids],y[ids],k)
            assert np.allclose(arr[rep],[d/k,q/y[ids].sum(),(q-p)/y[ids].sum(),ex/k])
        assert audit(a,3*a-1,y,14)['exits']==0
        assert audit(a,-a,y,14)['exits']==14
        assert audit(a,np.ones(n),y,14)['tie_other']
def eligible():
    meta=pd.read_csv(SM)
    queue=pd.read_csv(ROOT/'04_reports/v20_revision_evidence/near_duplicate_review_queue.csv')
    q=queue[queue.cross_split]
    keys=set(q.left)|set(q.right)
    test=meta[meta.split=='test']
    flagged=('test/'+test.label+'/'+test.destination_name).isin(keys)
    groups=set(test[flagged].patient_id)
    keep=~test.patient_id.isin(groups).to_numpy()
    assert len(queue)==59 and len(q)==40 and len(groups)==18 and keep.sum()==793
    return keep
def mixture(y,npos):
    rng=np.random.default_rng(28003+npos)
    w=np.zeros((1000,len(y)),np.int16)
    for row in w:
        for value,n in [(1,npos),(0,100-npos)]:
            row[rng.choice(np.flatnonzero(y==value),n,replace=False)]=1
    return w
def main():
    tests()
    columns=['overlap','exits','p224','p_other','p_exits','p_entries']
    h=pd.read_csv(OUT/'historical_lists.csv',dtype={'run':str})
    old=pd.read_csv(HIST/'predictions.csv',dtype={'run':str},float_precision='round_trip')
    assert len(h)==200 and not h[['tie224','tie_other']].any().any()
    for (m,r),s in old.groupby(['model','run']):
        mat=s.pivot(index='image_id',columns='pixels',values='probability')
        y=s.groupby('image_id').label.first().to_numpy()
        for _,row in h[(h.model==m)&(h.run==r)].iterrows():
            assert brute(mat[224].to_numpy(),mat[row.pixels].to_numpy(),y,int(row.k))==row[columns].tolist()
    checks=json.loads((OUT/'predictions_sha256.json').read_text())
    assert len(checks)==54
    frame=pd.read_csv(OUT/'lists.csv')
    raw=pd.read_csv(OUT/'fixed_thresholds.csv')
    assert len(frame)==162 and len(raw)==108
    assert not frame[['tie224','tie_other']].any().any()
    retrain,exclude,prevalence=[],[],[]
    for ds in ['Bangladesh','RSNA','internal']:
        y=np.load(CACHE/(ds+'_idx.npz'))['y']
        mixes={n:mixture(y,n) for n in (20,50,80)} if ds=='Bangladesh' else {}
        keep=eligible() if ds=='internal' else None
        for arch in ARCHES:
            for arm in ARMS:
                mats={}
                for seed in SEEDS:
                    key=f'{arch}_{seed}_{arm}'
                    f=P/(ds+'_'+key+'.npy')
                    assert sha(f)==checks[f.name]
                    a,b=mats[seed]=np.load(f)
                    cfg=dict(dataset=ds,arch=arch,seed=seed,arm=arm)
                    def rows(df): return df[(df.dataset==ds)&(df.arch==arch)&(df.arm==arm)&(df.seed==seed)]
                    for _,row in rows(frame).iterrows():
                        assert brute(a,b,y,int(row.k))==row[columns].tolist()
                    for _,row in rows(raw).iterrows():
                        v=a if row.pixels==224 else b
                        pos=v>=row.threshold_logit
                        assert (pos&(y==0)).sum()==row.fp and (~pos&(y==1)).sum()==row.fn
                        ref=(v[y==1,None]-v[None,y==0])
                        assert abs((np.sum(ref>0)+.5*np.sum(ref==0))/ref.size-row.auroc)<1e-8
                    for n,w in mixes.items():
                        z=sampling(a,b,y,w)
                        prevalence.append(dict(**cfg,positive_per_100=n,replaced=z[:,0].mean(),
                            coverage112=z[:,1].mean(),coverage_shift=z[:,2].mean(),positive_exits=z[:,3].mean()*25))
                    if keep is not None:
                        exclude.append(dict(**cfg,n=keep.sum(),**audit(a[keep],b[keep],y[keep],sizes(keep.sum())[1])))
                for s1,s2 in combinations(SEEDS,2):
                    retrain.append(dict(dataset=ds,arch=arch,arm=arm,seed1=s1,seed2=s2,
                                        replaced=audit(mats[s1][0],mats[s2][0],y,sizes(len(y))[1])['replaced']))
    for rows,name in [(retrain,'between_seeds'),(exclude,'internal_exclusions'),(prevalence,'case_mix')]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    print('PASS: 200 historical + 162 new lists, 108 threshold rows and pairwise AUROCs, 54 hashes, 200 independent expanded bootstrap checks.')
if __name__=='__main__': main()
