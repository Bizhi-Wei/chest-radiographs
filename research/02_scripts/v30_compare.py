"""Validate the three checkpoint rules against the same source and test data."""
import hashlib
import json
from itertools import product
import numpy as np
import pandas as pd
from v28_inputs import ROOT,CACHE,OUT,sha
from v28_rank import audit, fixed, sizes, ARCHES, ARMS, SEEDS
from v29_analysis import R as PREV, SETS, KEY
R=ROOT/'04_reports/v30_priority'
P=ROOT/'03_models_and_outputs'
RULES=('original','epoch5','epoch112')

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def validate_selection():
    from v28_train import model,torch,arrays,predict,configure,roc_auc_score
    configure()
    x,y=arrays('val')
    y=y.cpu().numpy()
    p=int(y.sum())
    n=len(y)-p
    rows,checks,history=[],[],[]
    for arch,seed,arm in product(ARCHES,SEEDS,ARMS):
        name=f'{arch}_{seed}_{arm}'
        orig=load(OUT/'runs'/(name+'.json'))
        new=load(R/'runs'/(name+'.json'))
        final=orig if orig['best']==5 else load(PREV/'runs'/(name+'.json'))
        assert new['identical_best_state'] and new['init']==orig['init']
        assert new['source']==sha(ROOT/'02_scripts/v30_epoch.py') and new['protocol']==sha(R/'plan.md')
        assert len(new['epochs'])==5
        for step,ref in zip(new['epochs'],orig['epochs']):
            assert all(step[k]==v for k,v in ref.items())
            history.append(dict(arch=arch,seed=seed,arm=arm,**step))
        e224=1+int(np.argmax([a['auroc'] for a in new['epochs']]))
        e112=1+int(np.argmax([a['auroc112'] for a in new['epochs']]))
        assert orig['best']==e224 and new['epoch']==e112
        rec=dict(arch=arch,seed=seed,arm=arm,epoch_V224=e224,epoch_V112=e112,changed=e224!=e112)
        saved={}
        for rule,folder,epoch,info in zip(RULES,('v28','v28' if e224==5 else 'v29_epoch5','v30_epoch112'),
                                           (e224,5,e112),(orig,final,new)):
            path=P/folder/(name+'.pth')
            assert sha(path)==info['sha256']
            if epoch not in saved:
                net=model(arch,False)
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                margin=predict(net,x[:,0])
                small=predict(net,x[:,1])
                del net
                a224,a112=roc_auc_score(y,margin),roc_auc_score(y,small)
                assert a224==new['epochs'][epoch-1]['auroc'] and a112==new['epochs'][epoch-1]['auroc112']
                # Independent exhaustive check on observed margins. BA maximization
                # is equivalent to maximizing TP*N_negative - FP*N_positive.
                thresholds=np.unique(margin)
                selected=margin[None,:]>=thresholds[:,None]
                tp=selected[:,y==1].sum(1)
                fp=selected[:,y==0].sum(1)
                target=tp*n-fp*p
                winners=np.flatnonzero(target==target.max())
                j=winners[-1]
                saved[epoch]=dict(val224=a224,val112=a112,threshold=thresholds[j],
                                  ba=(tp[j]/p+1-fp[j]/n)/2,n_max=len(winners))
            check=saved[epoch]
            assert check['threshold']==info['threshold_logit']
            checks.append(dict(arch=arch,seed=seed,arm=arm,rule=rule,epoch=epoch,**check))
            for k in ('val224','val112','threshold'):rec[rule+'_'+k]=check[k]
        rows.append(rec)
    pd.DataFrame(rows).to_csv(R/'epoch112_selection.csv',index=False)
    pd.DataFrame(checks).to_csv(R/'threshold_audit.csv',index=False)
    pd.DataFrame(history).to_csv(R/'paired_history.csv',index=False)
    print('Validation checked',len(rows),sum(t['changed'] for t in rows),'switches',flush=True)
    return rows

def compare(rows):
    hashes=load(R/'epoch112_score_hashes.json')
    assert len(hashes)==54
    lists,errors=[],[]
    repeated=0
    for ds in SETS:
        z=np.load(CACHE/(ds+'_idx.npz'))
        y,g=z['y'],z['groups']
        assert hashlib.sha256(y.tobytes()+g.tobytes()).hexdigest()==load(OUT/'inputs.json')[ds]['labels_groups']
        n,p=len(y),int(y.sum())
        for run in rows:
            key={k:run[k] for k in KEY[1:]}
            stem='{arch}_{seed}_{arm}'.format(**key)
            file=f'{ds}_{stem}.npy'
            path=P/'v30_epoch112'/file
            assert sha(path)==hashes[file]
            a,b=np.load(path)
            assert len(a)==len(b)==n and np.isfinite([a,b]).all()
            if not run['changed'] or run['epoch_V112']==5:
                folder='v28/predictions' if not run['changed'] else 'v29_epoch5'
                assert np.array_equal(np.load(P/folder/file),[a,b])
                repeated+=1
            for fraction,k in zip((.1,.25,.5),sizes(n)):
                d=audit(a,b,y,k)
                assert not d['tie224'] and not d['tie_other']
                # Set-based verification independent of the ranking function.
                left,right=(set(np.argpartition(-s,k-1)[:k]) for s in (a,b))
                assert len(left-right)==d['exits'] and d['p_exits']==sum(y[i] for i in left-right)
                assert d['p_entries']==sum(y[i] for i in right-left)
                assert d['p_entries']-d['p_exits']==d['net']
                extra={}
                for px,tp in [(224,d['p224']),(112,d['p_other'])]:
                    extra.update({f'precision{px}':tp/k,f'relative{px}':tp/min(k,p),f'lift{px}':tp*n/(k*p),
                                  f'shortfall{px}':min(k,p)-tp})
                lists.append(dict(dataset=ds,**key,n=n,p=p,fraction=fraction,ceiling=min(k,p)/p,prevalence=p/n,**d,**extra))
            t=run['epoch112_threshold']
            for px,s in [(224,a),(112,b)]:
                f=fixed(s,y,t)
                assert f['alerts']==p-f['fn']+f['fp']
                errors.append(dict(dataset=ds,**key,pixels=px,cutoff=t,**f))
    assert len(lists)==162 and len(errors)==108
    pd.DataFrame(lists).to_csv(R/'epoch112_workloads.csv',index=False)
    pd.DataFrame(errors).to_csv(R/'epoch112_thresholds.csv',index=False)
    print('Score arrays identical across shared checkpoints',repeated)
    merged=[]
    for rule in RULES:
        root=R if rule=='epoch112' else PREV
        q=pd.read_csv(root/(rule+'_workloads.csv')).query('fraction == 0.25').set_index(KEY)
        f=pd.read_csv(root/(rule+'_thresholds.csv'),float_precision='round_trip')
        vals=q[['replaced','p_exits','p_entries','coverage224','coverage_other','precision112','relative112','lift112']].copy()
        assert len(q)==54 and len(f)==108
        for px in (224,112):
            h=f.query('pixels == @px').set_index(KEY)
            for field in ('auroc','fn','fp'): vals[field+str(px)]=h[field]
        cross=pd.read_csv(R/'threshold_audit.csv',float_precision='round_trip').query('rule==@rule')
        check=f.merge(cross,on=KEY[1:],validate='many_to_one')
        assert len(check)==108 and (check['threshold']==check.cutoff).all()
        pair=vals.xs('mixed',level='arm')-vals.xs('single',level='arm')
        avg=pair.groupby(level=['dataset','arch']).mean()
        if rule=='epoch112':
            pair.to_csv(R/'epoch112_seed_deltas.csv')
            avg.to_csv(R/'epoch112_mean_deltas.csv')
        else:
            for unit,frame in [('seed',pair),('mean',avg)]:
                old=pd.read_csv(PREV/f'{rule}_{unit}_deltas.csv').set_index(frame.index.names)
                assert np.allclose(frame,old.loc[frame.index,frame.columns])
        merged.append(avg.assign(rule=rule).reset_index())
    allrules=pd.concat(merged,ignore_index=True)
    allrules.to_csv(R/'rule_comparison.csv',index=False)
    print(allrules[['dataset','arch','rule','replaced','coverage_other','auroc112','fn112','fp112']].round(5).to_string(index=False))

if __name__=='__main__':
    compare(validate_selection())
