"""Matched single/mixed training. Access only source train and validation arrays."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import time, json, hashlib, argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import models
from sklearn.metrics import roc_auc_score,roc_curve
from v28_inputs import ROOT,CACHE,OUT,sha
WEIGHTS=ROOT/'03_models_and_outputs/v28'
ARCHES=('mobile','resnet','dense')
SEEDS=(42,143,446)
ARMS=('single','mixed')
EPOCHS=5
BS=64
def configure():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
def model(arch,pretrained=True):
    weights="DEFAULT" if pretrained else None
    if arch=='mobile':
        m=models.mobilenet_v3_small(weights=weights)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,2)
    elif arch=='resnet':
        m=models.resnet18(weights=weights)
        m.fc=nn.Linear(m.fc.in_features,2)
    elif arch=='dense':
        m=models.densenet121(weights=weights)
        m.classifier=nn.Linear(m.classifier.in_features,2)
    else: raise ValueError(arch)
    return m.to(device='cuda',memory_format=torch.channels_last)

def arrays(name):
    a=np.load(CACHE/(name+'_idx.npz'))
    x=CACHE/(name+'.npy')
    meta=json.loads((OUT/'inputs.json').read_text())[name]
    assert sha(x)==meta['inputs']
    assert hashlib.sha256(a['y'].tobytes()+a['groups'].tobytes()).hexdigest()==meta['labels_groups']
    return torch.from_numpy(np.load(x,mmap_mode='c')).cuda(), torch.tensor(a['y'],device='cuda',dtype=torch.long)
def norm(x):
    if not hasattr(norm,'mean'):
        norm.mean=torch.tensor([.485,.456,.406],device='cuda').reshape(1,1,1,3)
        norm.std=torch.tensor([.229,.224,.225],device='cuda').reshape(1,1,1,3)
    return ((x.unsqueeze(-1).float()/255-norm.mean)/norm.std).permute(0,3,1,2)
@torch.inference_mode()
def predict(net,x):
    net.eval()
    z=torch.cat([net(norm(b)) for b in x.split(BS)])
    return (z[:,1]-z[:,0]).double().cpu().numpy()
def state_hash(net):
    h=hashlib.sha256()
    for v in net.state_dict().values(): h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()
def fit(arch,seed,arm,train,val):
    start=time.time()
    root=WEIGHTS/f'{arch}_{seed}_{arm}.pth'
    record=OUT/'runs'/f'{root.stem}.json'
    if record.exists():
        assert json.loads(record.read_text())['sha256']==sha(root)
        return
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    net=model(arch)
    info=dict(arch=arch,seed=seed,arm=arm,init=state_hash(net),epochs=[],torch=torch.__version__,
              torchvision=torchvision.__version__,gpu=torch.cuda.get_device_name(),protocol=sha(OUT/'protocol.md'),source=sha(__file__))
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    x,y=train
    v,vy=val
    vy=vy.cpu().numpy()
    best=-1
    for ep in range(1,EPOCHS+1):
        net.train()
        order=rng.permutation(len(x))
        mask=rng.integers(0,2,size=len(x))
        flip=rng.random(len(x))<.5
        fingerprint=hashlib.sha256(order.tobytes()+flip.tobytes()+mask.tobytes()).hexdigest()
        ids=torch.as_tensor(order,device='cuda')
        res=torch.as_tensor(mask*(arm=='mixed'),device='cuda')
        flips=torch.as_tensor(flip,device='cuda')[:,None,None]
        loss_sum=torch.zeros((),device='cuda')
        for ix,r,f in zip(ids.split(BS),res.split(BS),flips.split(BS)):
            inp=x[ix,r]
            inp=norm(torch.where(f,inp.flip(2),inp))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                loss=nn.functional.cross_entropy(net(inp),y[ix])
            loss.backward()
            opt.step()
            loss_sum+=loss.detach()*len(ix)
        sched.step()
        scores=predict(net,v[:,0])
        auc=float(roc_auc_score(vy,scores))
        loss_avg=float(loss_sum.item()/len(x))
        assert np.isfinite(loss_avg)
        info['epochs'].append(dict(epoch=ep,train_loss=loss_avg,auroc=auc,draws=fingerprint,
                                   n112=int(res.sum())))
        if auc>best:
            best=auc
            fpr,tpr,thr=roc_curve(vy,scores,drop_intermediate=False)
            ix=np.argmax(np.rint(tpr*vy.sum())*(len(vy)-vy.sum())-np.rint(fpr*(len(vy)-vy.sum()))*vy.sum())
            assert np.isfinite(thr[ix])
            info.update(best=ep,val_auc=best,threshold_logit=float(thr[ix]))
            torch.save(net.state_dict(),root)
        print(root.stem,ep,round(auc,5),round(time.time()-start,1),flush=True)
    info['sha256']=sha(root)
    record.write_text(json.dumps(info,indent=2))
def main():
    configure()
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    (OUT/'runs').mkdir(exist_ok=True)
    train,val=arrays('train'),arrays('val')
    for arch in ARCHES:
        for seed in SEEDS:
            for arm in ARMS: fit(arch,seed,arm,train,val)
if __name__=='__main__': main()
