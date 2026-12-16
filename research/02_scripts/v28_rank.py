"""Workload-matched paired list analysis. Run in Python with asserts enabled."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from v28_inputs import ROOT,OUT,CACHE,HIST,sha

FRACTIONS=(.10,.25,.50)
SEEDS=(42,143,446)
ARCHES=('mobile','resnet','dense')
ARMS=('single','mixed')
NBOOT=2000
def sizes(n):
    return [int(np.floor(n*f+.5)) for f in FRACTIONS]
def order(s):
    # Repeatable label-independent order for equal scores. Boundary ties explicitly marked.
    r=np.random.default_rng(6328).permutation(len(s))
    return r[np.argsort(-s[r],kind='stable')]
def top(s,k):
    ix=order(s)
    z=np.zeros(len(s),bool)
    z[ix[:k]]=True
    return z,bool(s[ix[k-1]]==s[ix[k]])
def audit(a,b,y,k):
    A,ta=top(a,k)
    B,tb=top(b,k)
    d=A&~B
    u=B&~A
    assert d.sum()==u.sum()
    p0=int(y[A].sum())
    p1=int(y[B].sum())
    return dict(k=k,tie224=ta,tie_other=tb,overlap=(A&B).sum(),exits=d.sum(),replaced=d.sum()/k,
        p224=p0,p_other=p1,p_exits=y[d].sum(),p_entries=y[u].sum(),net=p1-p0,
        coverage224=p0/y.sum(),coverage_other=p1/y.sum(),yield_other=p1/k,
        p_exit_fraction=y[d].sum()/p0 if p0 else np.nan)
def fixed(scores,y,t):
    pos=scores>=t
    return dict(auroc=roc_auc_score(y,scores),alerts=pos.sum(),fp=pos[y==0].sum(),
        fn=(~pos[y==1]).sum(),sensitivity=pos[y==1].mean(),specificity=(~pos[y==0]).mean())
def historic():
    assert sha(HIST/'predictions.csv')=='7b2842edc0fec7c9b32c2897f8ed04ea67770521da786faceaa6d32ac8346ebd'
    data=pd.read_csv(HIST/'predictions.csv',dtype={'run':str},float_precision='round_trip')
    assert len(data)==98340 and data.groupby('image_id').label.nunique().max()==1
    y=data.groupby('image_id',sort=True).label.first()
    assert len(y)==1639 and y.sum()==1323
    assert np.array_equal(y.to_numpy(),np.load(CACHE/'Bangladesh_idx.npz')['y'])
    hist=[]
    for (m,r),t in data.groupby(['model','run']):
        mat=t.pivot(index='image_id',columns='pixels',values='probability').loc[y.index]
        assert mat.shape==(1639,6) and np.isfinite(mat).all().all()
        x=mat[224].to_numpy()
        for px in (160,112,64,32,28):
            z=mat[px].to_numpy()
            for k in sizes(len(y))+[406]:
                hist.append(dict(model=m,run=r,pixels=px,**audit(x,z,y.to_numpy(),k)))
    h=pd.DataFrame(hist)
    base=h[(h.model=='MobileNetV3-Small')&(h.run=='baseline')&(h.pixels==112)]
    assert base[base.k==406][['overlap','exits','p224','p_other','p_exits','p_entries']].values.tolist()==[[274,132,381,382,121,122]]
    h.to_csv(OUT/'historical_lists.csv',index=False)
    print(base.to_string(index=False))
    print('Historical ties by grid:',h.groupby('pixels').tie_other.sum().to_dict())
    s=data[(data.model=='MobileNetV3-Small')&(data.run=='baseline')].pivot(index='image_id',columns='pixels',values='probability').loc[y.index]
    a,b=s[224].to_numpy(),s[112].to_numpy()
    assert np.array_equal(top(a,406)[0],a>=.345)
    assert ((a<.345)&(b>=.345)).sum()==1085
    return a,b,y.to_numpy()

def resamples(groups,count=NBOOT):
    rng=np.random.default_rng(28001)
    _,codes=np.unique(groups,return_inverse=True)
    n=codes.max()+1
    return np.array([np.bincount(rng.integers(0,n,n),minlength=n)[codes] for _ in range(count)],dtype=np.int16)
def selected(ordering,w,k):
    # Multiplicity of each item in a resampled top-k. Replicas of a given
    # image have the same stable occurrence order in BOTH rankings.
    u=w[:,ordering]
    take=np.minimum(u,np.maximum(0,k[:,None]-np.cumsum(u,axis=1,dtype=np.int32)+u))
    out=np.empty_like(w)
    out[:,ordering]=take
    return out
def sampling(a,b,y,w,fraction=.25,k0=None):
    i,j=order(a),order(b)
    outputs=[]
    for start in range(0,len(w),128):
        weights=w[start:start+128]
        k=np.floor(weights.sum(1)*fraction+.5).astype(int) if k0 is None else np.full(len(weights),k0)
        v=selected(i,weights,k)
        z=selected(j,weights,k)
        assert (v.sum(1)==k).all() and (z.sum(1)==k).all()
        npos=weights@y
        exits=np.maximum(v-z,0)
        outputs.append(np.stack([exits.sum(1)/k,z@y/npos,(z-v)@y/npos,exits@y/k],axis=-1))
    return np.vstack(outputs)
def small_samples(n):
    rng=np.random.default_rng(28002)
    w=np.zeros((1000,n),np.int16)
    for row in w: row[rng.choice(n,100,replace=False)]=1
    return w
def interval(z):
    return dict(zip(('low','high'),np.quantile(z,[.025,.975])))
def prior_checks():
    a,b,y=historic()
    rows=[]
    for k in sizes(len(y))+[406]:
        d=audit(a,b,y,k)
        z=sampling(a,b,y,resamples(np.arange(len(y))),k0=k)
        rows.append(dict(k=k,replaced=d['replaced'],**interval(z[:,0]),coverage_shift=d['net']/y.sum(),
           shift_low=np.quantile(z[:,2],.025),shift_high=np.quantile(z[:,2],.975)))
    pd.DataFrame(rows).to_csv(OUT/'historical_intervals.csv',index=False)
    z=sampling(a,b,y,small_samples(len(y)))
    print('Historical small batches',z.mean(0),interval(z[:,0]))
    pd.DataFrame(z,columns=['replaced','coverage112','coverage_shift','positive_exits_per_slot']).to_csv(OUT/'historical_batches.csv',index=False)

def current():
    reports,raw,aggregate,batches,checks=[],[],[],[],{}
    for dataset in ('Bangladesh','RSNA','internal'):
        idx=np.load(CACHE/(dataset+'_idx.npz'))
        y,ids=idx['y'],idx['groups']
        w=resamples(ids)
        small=small_samples(len(y))
        for arch in ARCHES:
            sim={arm:[] for arm in ARMS}
            sub={arm:[] for arm in ARMS}
            actual={arm:[] for arm in ARMS}
            key=dict(dataset=dataset,arch=arch)
            for seed in SEEDS:
                for arm in ARMS:
                    name=f'{arch}_{seed}_{arm}'
                    file=ROOT/f'03_models_and_outputs/v28/predictions/{dataset}_{name}.npy'
                    checks[file.name]=sha(file)
                    a,b=np.load(file)
                    meta=json.loads((OUT/'runs'/(name+'.json')).read_text())
                    t=meta['threshold_logit']
                    cfg=dict(**key,seed=seed,arm=arm,n=len(y),p=y.sum())
                    for s,px in [(a,224),(b,112)]:
                        raw.append(dict(**cfg,pixels=px,threshold_logit=t,**fixed(s,y,t)))
                    for f,k in zip(FRACTIONS,sizes(len(y))):
                        d=audit(a,b,y,k)
                        reports.append(dict(**cfg,fraction=f,**d))
                        if f==.25:
                            assert not (d['tie224'] or d['tie_other'])
                            actual[arm].append([d['replaced'],d['coverage_other'],d['net']/y.sum(),d['p_exits']/k])
                    sim[arm].append(sampling(a,b,y,w))
                    sub[arm].append(sampling(a,b,y,small))
            for source,store in [(sim,aggregate),(sub,batches)]:
                x,z=[np.mean(source[arm],axis=0) for arm in ARMS]
                A,B=[np.mean(actual[arm],axis=0) for arm in ARMS] if source is sim else [x.mean(0),z.mean(0)]
                for j,measure in enumerate(['replaced','coverage112','coverage_shift','positive_exits_per_slot']):
                    store.append(dict(**key,measure=measure,single=A[j],mixed=B[j],delta=B[j]-A[j],
                                      **interval(z[:,j]-x[:,j]),single_low=interval(x[:,j])['low'],single_high=interval(x[:,j])['high'],
                                      mixed_low=interval(z[:,j])['low'],mixed_high=interval(z[:,j])['high']))
            print(dataset,arch,flush=True)
    for name,rows in [('lists',reports),('fixed_thresholds',raw),('paired_intervals',aggregate),('small_batches',batches)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    (OUT/'predictions_sha256.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':
    import sys
    prior_checks()
    if '--historical-only' not in sys.argv: current()
