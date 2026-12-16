"""Recompute paired summaries from aggregate rows. Python standard library only."""
import csv
import hashlib
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean
import sys

HOME = Path(__file__).resolve().parent
DATA = HOME / 'aggregate'
ARCH = ('mobile', 'resnet', 'dense')
SEED = (42, 143, 446)
ARM = ('single', 'mixed')
DS = ('Bangladesh', 'RSNA', 'internal')
RULES = ('original', 'epoch5', 'epoch112')
METRICS = ('replaced', 'p_exits', 'p_entries', 'coverage224', 'coverage_other',
           'precision112', 'relative112', 'lift112', 'auroc224', 'fn224', 'fp224',
           'auroc112', 'fn112', 'fp112')

def check(ok, context):
    if not ok:
        raise ValueError(context)

def table(name):
    with (DATA / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def same(x,y):
    return isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12)

def output(folder,name,rows):
    with (folder / (name + '.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def verify_files():
    files=json.loads((HOME/'manifest.json').read_text(encoding='utf-8'))
    for file,digest in files.items():
        check(hashlib.sha256((HOME/file).read_bytes()).hexdigest()==digest,file)
    print('Verified',len(files),'files')

def key(row):
    return row['dataset'],row['arch'],int(row['seed']),row['arm']

def rebuild(rule,thresholds):
    scores={(key(r),int(r['pixels'])):r for r in table(rule+'_thresholds')}
    data={}
    check(len(scores)==108,rule+' thresholds')
    for row in table(rule+'_workloads'):
        k,n,p=[int(row[c]) for c in ('k','n','p')]
        check(int(n*float(row['fraction'])+.5)==k,'capacity')
        check(int(row['p_other'])-int(row['p224'])==int(row['p_entries'])-int(row['p_exits']),'label flow')
        check(k-int(row['overlap'])==int(row['exits']),'exits')
        if float(row['fraction'])!=.25:
            continue
        idx=key(row)
        t=int(row['p_other'])
        vals=dict(replaced=int(row['exits'])/k,p_exits=int(row['p_exits']),p_entries=int(row['p_entries']),
                  coverage224=int(row['p224'])/p,coverage_other=t/p,precision112=t/k,
                  relative112=t/min(k,p),lift112=t*n/(k*p))
        check(all(same(v,row[c]) for c,v in vals.items()),idx)
        for px in (224,112):
            s=scores[idx,px]
            check(float(s['cutoff'])==thresholds[rule,idx[1],idx[2],idx[3]],('cutoff',idx))
            check(int(s['alerts'])==p-int(s['fn'])+int(s['fp']),('alerts',idx))
            for c in ['auroc','fn','fp']:
                vals[c+str(px)]=float(s[c])
        data[idx]=vals
    check(len(data)==54,rule)
    return data

def main():
    verify_files()
    folder=HOME/'rebuilt'
    folder.mkdir(exist_ok=True)
    hist=table('paired_history')
    checks=table('threshold_audit')
    check(len(hist)==90 and len(checks)==54,'fit count')
    thresholds={}
    switches=0
    for arch,seed,arm in product(ARCH,SEED,ARM):
        rows=[r for r in hist if (r['arch'],int(r['seed']),r['arm'])==(arch,seed,arm)]
        check([int(r['epoch']) for r in rows]==[1,2,3,4,5],'training history')
        choices=[int(max(rows,key=lambda r:float(r[m]))['epoch']) for m in ('auroc','auroc112')]
        switches+=int(choices[0]!=choices[1])
        for rule,epoch in zip(RULES,[choices[0],5,choices[1]]):
            row,=[r for r in checks if (r['arch'],int(r['seed']),r['arm'],r['rule'])==(arch,seed,arm,rule)]
            check(int(row['epoch'])==epoch,('selection',arch,seed,arm,rule))
            thresholds[rule,arch,seed,arm]=float(row['threshold'])
    contrasts=[]
    means=[]
    detail=[]
    for rule in RULES:
        data=rebuild(rule,thresholds)
        for ds,arch in product(DS,ARCH):
            cfg=dict(rule=rule,dataset=ds,arch=arch)
            paired=[]
            for seed in SEED:
                a,b=[data[ds,arch,seed,arm] for arm in ARM]
                delta={m:b[m]-a[m] for m in METRICS}
                detail.append(dict(**cfg,seed=seed,**delta))
                paired.append(delta)
            means.append(dict(**cfg,**{m:mean(r[m] for r in paired) for m in METRICS}))
            for arm in ARM:
                vals=[data[ds,arch,seed,arm] for seed in SEED]
                contrasts.append(dict(**cfg,arm=arm,**{m:mean(r[m] for r in vals) for m in METRICS},
                    fn112_min=min(v['fn112'] for v in vals),fn112_max=max(v['fn112'] for v in vals),
                    fp112_min=min(v['fp112'] for v in vals),fp112_max=max(v['fp112'] for v in vals)))
    check(len(table('rule_comparison'))==len(means)==27,'rule count')
    for r in table('rule_comparison'):
        row,=[s for s in means if all(s[m]==r[m] for m in ('dataset','arch','rule'))]
        check(all(same(r[m],row[m]) for m in METRICS),r)
    for r in table('paired_seed_sensitivity'):
        row,=[s for s in means if s['rule']=='original' and s['dataset']==r['dataset'] and s['arch']==r['arch']]
        check(same(row['replaced' if r['measure']=='replaced' else 'coverage_other'],r['difference']),r)
    output(folder,'arm_means',contrasts)
    output(folder,'seed_differences',detail)
    output(folder,'mean_differences',means)
    print('Verified 27 paired means and 18 plot centers. Changed epochs',switches,'of 18.')
    for s in means:
        if s['dataset']=='Bangladesh':
            print(f"{s['rule']:10} {s['arch']:8}  replacement {100*s['replaced']:+.2f} pp  mean FN {s['fn112']:+.1f}  mean FP {s['fp112']:+.1f}")

if __name__=='__main__':
    main()
