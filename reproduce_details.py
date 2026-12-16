"""Derive the primary cutoffs and descriptive paired summaries with no image data."""
import csv
from itertools import product
from statistics import mean
from pathlib import Path

ARCH=('mobile','resnet','dense')
ARMS=('single','mixed')
SEEDS=(42,143,446)
DS=('Bangladesh','RSNA','internal')

def read(src,stem):
    with (src/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(out,stem,rows):
    with (out/(stem+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def key(r):
    return (r['dataset'],r['arch'],int(r['seed']),r['arm'])

def require(cond,message):
    if not cond:raise ValueError(message)

def derive(src,out):
    out.mkdir(parents=True,exist_ok=True)
    # Use each primary fit once. The same cutoff is repeated at both grids in each cohort.
    audit=[r for r in read(src,'threshold_audit') if r['rule']=='original']
    values={(r['arch'],int(r['seed']),r['arm']):float(r['threshold']) for r in audit}
    require(len(values)==len(audit)==18,'primary fit count')
    errs=read(src,'original_thresholds')
    require(len({(key(r),int(r['pixels'])) for r in errs})==len(errs)==108,'error rows')
    require(all(values[key(r)[1:]]==float(r['cutoff']) for r in errs),'inconsistent cutoff')
    fn={key(r):int(r['fn']) for r in errs if r['pixels']=='112'}
    cuts=[]
    for a,arm in product(ARCH,ARMS):
        v=[values[a,s,arm] for s in SEEDS]
        cuts.append(dict(arch=a,arm=arm,n=len(v),mean=mean(v),min=min(v),max=max(v)))
    write(out,'primary_cutoffs_by_arm',cuts)
    for a in ARCH:
        d=[fn['Bangladesh',a,s,'mixed']-fn['Bangladesh',a,s,'single'] for s in SEEDS]
        print('Primary BDCXR FN differences at 112',a,d)
    q=[r for r in read(src,'epoch112_workloads') if float(r['fraction'])==.25]
    counts={key(r):(int(r['k']),int(r['exits'])) for r in q}
    require(len(counts)==len(q)==54,'top quarter count')
    contrasts=[]
    summary=[]
    for ds,a in product(DS,ARCH):
        pair=[]
        for seed in SEEDS:
            (k,x),(k2,y)=[counts[ds,a,seed,arm] for arm in ARMS]
            require(k==k2 and 0<=min(x,y)<=max(x,y)<=k,'slot count')
            diff=100*(y-x)/k
            pair.append(diff)
            contrasts.append(dict(dataset=ds,arch=a,seed=seed,slots=k,single_exits=x,mixed_exits=y,
                                  mixed_minus_single_pp=diff))
        summary.append(dict(dataset=ds,arch=a,mean_pp=mean(pair),lower=sum(x<0 for x in pair),
                            same=sum(x==0 for x in pair),higher=sum(x>0 for x in pair)))
    reference={(r['dataset'],r['arch']):100*float(r['replaced']) for r in read(src,'rule_comparison')
               if r['rule']=='epoch112'}
    require(len(reference)==9 and all(abs(r['mean_pp']-reference[r['dataset'],r['arch']])<1e-10
                                      for r in summary),'mean differences')
    write(out,'v112_replacement_pairs',contrasts)
    write(out,'v112_replacement_means',summary)
    print('Decreasing means',sum(r['mean_pp']<0 for r in summary),'of',len(summary))
    print('Seed comparisons', {k:sum(r[k] for r in summary) for k in ('lower','same','higher')})
    return cuts,contrasts,summary

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    derive(here/'aggregate',here/'rebuilt')
