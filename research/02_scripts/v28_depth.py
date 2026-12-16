"""Post hoc depth of rank drops among films leaving the top quarter."""
from v28_inputs import OUT,ROOT,HIST,CACHE
from v28_rank import sizes,order,ARCHES,SEEDS,ARMS
import pandas as pd
import numpy as np
P=ROOT/'03_models_and_outputs/v28/predictions'
def metrics(a,b,y):
    k=sizes(len(a))[1]
    i,j=(np.argsort(order(s))+1 for s in [a,b])
    gone=(i<=k)&(j>k)
    bottom=gone&(j>sizes(len(y))[2])
    return dict(k=k,exits=int(gone.sum()),bottom=int(bottom.sum()),positive_bottom=int(y[bottom].sum()),
                exits_pct_bottom=bottom.sum()/gone.sum() if gone.any() else np.nan,
                median_drop_points=100*np.median((j-i)[gone])/len(y) if gone.any() else np.nan)
def main():
    data=pd.read_csv(HIST/'predictions.csv',float_precision='round_trip')
    sel=data[(data.model=='MobileNetV3-Small')&(data.run=='baseline')]
    mat=sel.pivot(index='image_id',columns='pixels',values='probability')
    old=metrics(mat[224].values,mat[112].values,sel.groupby('image_id').label.first().values)
    rows=[dict(dataset='Bangladesh',arch='mobile',arm='historical',seed=0,**old)]
    for ds in ['Bangladesh','internal','RSNA']:
        y=np.load(CACHE/(ds+'_idx.npz'))['y']
        for m in ARCHES:
            for r in ARMS:
                for s in SEEDS:
                    a,b=np.load(P/f'{ds}_{m}_{s}_{r}.npy')
                    rows.append(dict(dataset=ds,arch=m,arm=r,seed=s,**metrics(a,b,y)))
    frame=pd.DataFrame(rows)
    test=pd.read_csv(OUT/'lists.csv').query('fraction==0.25')
    assert len(test.merge(frame,on=['dataset','arch','seed','arm','exits','k']))==54
    frame.to_csv(OUT/'depth.csv',index=False)
    print(old)
    print(frame.groupby(['dataset','arch','arm'])[['exits','bottom','positive_bottom','median_drop_points']].mean().round(2).to_string())
if __name__=='__main__':main()
