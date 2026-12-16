"""Reconstruct V28 paired selections, seed sensitivity, and common epoch contrasts."""
from itertools import product
from v28_rank import ARCHES,SEEDS,ARMS,HIST,OUT,ROOT,CACHE,sampling,resamples,sizes,fixed,audit
from v28_inputs import sha
import numpy as np
import pandas as pd
import sys,json
R=ROOT/'04_reports/v29_priority'
D=ROOT/'04_reports/deliverables/V29_priority_LOCAL'
P=ROOT/'03_models_and_outputs/v28'
E=ROOT/'03_models_and_outputs/v29_epoch5'
SETS=('Bangladesh','RSNA','internal')
KEY=['dataset','arch','seed','arm']
def quantiles(z):
    return np.quantile(z,[.025,.975])
def run(final):
    source=pd.read_csv(OUT/'lists.csv').set_index(KEY+['fraction'])
    old_cond=pd.read_csv(OUT/'paired_intervals.csv').set_index(['dataset','arch','measure'])
    old_fixed=pd.read_csv(OUT/'fixed_thresholds.csv').set_index(KEY+['pixels'])
    simrows,counts,scores,models=[],[],[],[]
    hashes=json.loads((OUT/'predictions_sha256.json').read_text())
    if final:hashes.update(json.loads((R/'epoch5_score_hashes.json').read_text()))
    combos=np.array(list(product(range(3),repeat=3)))
    for ds in SETS:
        meta=np.load(CACHE/(ds+'_idx.npz'))
        y,g=meta['y'],meta['groups']
        n,p=len(y),int(y.sum())
        assert len(np.unique(g))=={'Bangladesh':1639,'RSNA':491,'internal':461}[ds]
        if not final:w=resamples(g)
        for arch in ARCHES:
            sim={a:[] for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    cfg=dict(dataset=ds,arch=arch,seed=seed,arm=arm)
                    key=(ds,arch,seed,arm)
                    name=f'{arch}_{seed}_{arm}'
                    orig=json.loads((OUT/'runs'/(name+'.json')).read_text())
                    use_new=final and orig['best']!=5
                    details=json.loads((R/'runs'/(name+'.json')).read_text()) if use_new else orig
                    assert sha((E if use_new else P)/(name+'.pth'))==details['sha256']
                    if use_new:
                        assert details['identical_best_state'] and details['epochs']==orig['epochs']
                        assert details['epoch']==5 and details['source']==sha(ROOT/'02_scripts/v29_epoch.py')
                    path=(E if use_new else P/'predictions')/(ds+'_'+name+'.npy')
                    assert sha(path)==hashes[path.name]
                    a,b=np.load(path)
                    assert np.isfinite([a,b]).all() and len(a)==len(b)==n
                    t=details['threshold_logit']
                    if ds==SETS[0]:models.append(dict(arch=arch,seed=seed,arm=arm,original_epoch=orig['best'],replayed=use_new,threshold=t,original_threshold=orig['threshold_logit']))
                    for fraction,k in zip((.1,.25,.5),sizes(n)):
                        d=audit(a,b,y,k)
                        if not final or not use_new:
                            old=source.loc[key+(fraction,)]
                            assert all(np.isclose(v,old[col]) for col,v in d.items())
                        assert not (d['tie224'] or d['tie_other'])
                        assert d['p_other']-d['p224']==d['p_entries']-d['p_exits']
                        rel={}
                        for px,tp in [(224,d['p224']),(112,d['p_other'])]:
                            rel.update({f'precision{px}':tp/k,f'relative{px}':tp/min(k,p),f'lift{px}':tp*n/(k*p),f'shortfall{px}':min(k,p)-tp})
                        counts.append(dict(**cfg,n=n,p=p,fraction=fraction,ceiling=min(k,p)/p,prevalence=p/n,**d,**rel))
                    for px,s in [(224,a),(112,b)]:
                        f=fixed(s,y,t)
                        if not final or not use_new:
                            old=old_fixed.loc[key+(px,)]
                            assert all(np.isclose(v,old[col]) for col,v in f.items())
                        scores.append(dict(**cfg,pixels=px,cutoff=t,**f))
                    if not final:sim[arm].append(sampling(a,b,y,w))
            if not final:
                delta=np.stack(sim['mixed'])-np.stack(sim['single'])
                for j,measure in enumerate(['replaced','coverage112']):
                    obs=old_cond.loc[(ds,arch,measure)]
                    seed_delta=delta[:,:,j]
                    cond=seed_delta.mean(axis=0)
                    joint=seed_delta[combos].mean(axis=1)
                    assert joint.shape==(27,2000)
                    assert np.allclose(joint.mean(0),cond)
                    lo,hi=quantiles(cond)
                    assert np.allclose([lo,hi],[obs.low,obs.high])
                    l,h=quantiles(joint)
                    simrows.append(dict(dataset=ds,arch=arch,measure=measure,difference=obs.delta,
                                     conditional_lower=lo,conditional_upper=hi,crossed_lower=l,crossed_upper=h))
    suffix='epoch5' if final else 'original'
    if not final:pd.DataFrame(simrows).to_csv(R/'paired_seed_sensitivity.csv',index=False)
    z=pd.DataFrame(counts)
    f=pd.DataFrame(scores)
    assert len(z)==162 and len(f)==108
    z.to_csv(R/(suffix+'_workloads.csv'),index=False)
    f.to_csv(R/(suffix+'_thresholds.csv'),index=False)
    pd.DataFrame(models).to_csv(R/(suffix+'_selection.csv'),index=False)
    q=z[z.fraction.eq(.25)].set_index(KEY)
    assert (q.k<q.p).all() and np.allclose(q.precision112,q.relative112)
    vals=q[['replaced','p_exits','p_entries','coverage224','coverage_other','precision112','relative112','lift112']].copy()
    for px in (224,112):
        v=f[f.pixels==px].set_index(KEY)
        for field in ('auroc','fn','fp'): vals[field+str(px)]=v[field]
    pair=vals.xs('mixed',level='arm')-vals.xs('single',level='arm')
    pair.to_csv(R/(suffix+'_seed_deltas.csv'))
    avg=pair.groupby(level=['dataset','arch']).mean()
    avg.to_csv(R/(suffix+'_mean_deltas.csv'))
    if final:
        comp=pd.read_csv(R/'original_mean_deltas.csv').set_index(['dataset','arch'])
        joined=comp.join(avg,lsuffix='_orig',rsuffix='_e5')
        joined.to_csv(R/'epoch5_comparison.csv')
        print(joined[['replaced_orig','replaced_e5','coverage_other_orig','coverage_other_e5','auroc112_orig','auroc112_e5']].round(5).to_string())
    else:
        print(pd.DataFrame(simrows).round(5).to_string(index=False))
        print(q.groupby(['dataset','arch','arm'])[['replaced','precision112','lift112','shortfall112']].mean().round(5).to_string())
if __name__=='__main__':run('--epoch5' in sys.argv)
