"""Validate the 18 paired run records and exact exported numbers without touching checkpoints."""
from v28_inputs import ROOT, OUT, CACHE, sha
import pandas as pd
import numpy as np
import json
from v28_rank import SEEDS,ARCHES,ARMS
def main():
    data=json.loads((OUT/'inputs.json').read_text())
    assert all(x['duplicates']==x['overlap_previous_parts']==0 for x in data.values() if isinstance(x,dict))
    checks=[]
    for arch in ARCHES:
        for seed in SEEDS:
            pair=[]
            for arm in ARMS:
                name=f'{arch}_{seed}_{arm}'
                rec=json.loads((OUT/'runs'/(name+'.json')).read_text())
                assert rec['sha256']==sha(ROOT/f'03_models_and_outputs/v28/{name}.pth')
                assert rec['source']==sha(ROOT/'02_scripts/v28_train.py')
                assert rec['protocol']==sha(OUT/'protocol.md')
                assert (arch,seed,arm)==(rec['arch'],rec['seed'],rec['arm'])
                assert len(rec['epochs'])==5
                assert rec['val_auc']==max(e['auroc'] for e in rec['epochs'])
                assert rec['best']==1+np.argmax([e['auroc'] for e in rec['epochs']])
                pair.append(rec)
            a,b=pair
            assert a['init']==b['init']
            assert [e['draws'] for e in a['epochs']]==[e['draws'] for e in b['epochs']]
            assert sum(e['n112'] for e in a['epochs'])==0
            assert all(0<e['n112']<4077 for e in b['epochs'])
            checks.append(dict(arch=arch,seed=seed,initialization=a['init'],identical_draws=True,
                       epoch_single=a['best'],epoch_mixed=b['best'],n112=sum(e['n112'] for e in b['epochs'])))
    pd.DataFrame(checks).to_csv(OUT/'training_audit.csv',index=False)
    print('PASS nine seed pairs verified')
    results=pd.read_csv(OUT/'lists.csv')
    m=pd.read_csv(OUT/'paired_intervals.csv')
    z=results[results.fraction==.25]
    for _,row in m.iterrows():
        df=z[(z.arch==row.arch)&(z.dataset==row.dataset)].copy()
        if row.measure=='replaced':x=df.exits/df.k
        if row.measure=='coverage112':x=df.p_other/df.p
        if row.measure=='coverage_shift':x=(df.p_entries-df.p_exits)/df.p
        if row.measure=='positive_exits_per_slot':x=df.p_exits/df.k
        assert len(x)==6 and np.isclose(x[df.arm=='single'].mean(),row.single) and np.isclose(x[df.arm=='mixed'].mean(),row.mixed)
        assert np.isclose(row.mixed-row.single,row.delta)
    assert len(m)==36
    print('PASS 36 matched seed-mean contrasts')
    extras=pd.read_csv(OUT/'extra_controls.csv')
    assert len(extras)==72 and extras.query('variant=="identity"').exits.sum()==0
    y=np.load(CACHE/'Bangladesh_idx.npz')['y']
    for (arch,seed,arm),sub in extras.groupby(['arch','seed','arm']):
        path=ROOT/'03_models_and_outputs/v28'
        key=f'{arch}_{seed}_{arm}'
        scores=np.load(path/('extra_'+key+'.npy'))
        assert np.array_equal(scores[0],np.load(path/'predictions'/('Bangladesh_'+key+'.npy'))[0])
        A=set(np.argsort(-scores[0])[:410])
        for i,var in enumerate(('identity','bilinear160','lanczos224','jpeg75')):
            B=set(np.argsort(-scores[i])[:410])
            r=sub[sub.variant==var].iloc[0]
            assert len(A-B)==r.exits and y[list(B)].sum()==r.p_other
    print('PASS 72 alternative preprocessing rows')
    print('All checks completed.')
if __name__=='__main__':main()
