"""Collect margin scores without fitting on any evaluation data."""
import itertools,json
import numpy as np
import torch
from v28_train import OUT,WEIGHTS,SEEDS,ARMS,ARCHES,EPOCHS,configure,model,arrays,sha,predict
from v28_inputs import ROOT
from sklearn.metrics import roc_auc_score
def main():
    configure()
    result=ROOT/'03_models_and_outputs/v28/predictions'
    result.mkdir(exist_ok=True)
    for dataset in ['internal','Bangladesh','RSNA']:
        x,y=arrays(dataset)
        for arch in ARCHES:
            for seed in SEEDS:
                records=[]
                for arm in ARMS:
                    key=f'{arch}_{seed}_{arm}'
                    path=WEIGHTS/(key+'.pth')
                    meta=json.loads((OUT/'runs'/(key+'.json')).read_text())
                    assert sha(path)==meta['sha256'] and meta['protocol']==sha(OUT/'protocol.md')
                    assert meta['source']==sha(ROOT/'02_scripts/v28_train.py')
                    assert len(meta['epochs'])==EPOCHS and meta['best']==1+np.argmax([e['auroc'] for e in meta['epochs']])
                    records.append((meta['init'],[e['draws'] for e in meta['epochs']]))
                    net=model(arch,False)
                    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
                    margins=np.stack([predict(net,x[:,p]) for p in [0,1]])
                    assert np.isfinite(margins).all()
                    np.save(result/(dataset+'_'+key+'.npy'),margins)
                    print(dataset,key,*(round(roc_auc_score(y.cpu().numpy(),p),4) for p in margins),flush=True)
                    del net
                assert records[0]==records[1]
        del x
if __name__=='__main__': main()
