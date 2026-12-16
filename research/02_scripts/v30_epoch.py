"""Post-hoc sensitivity: replay all 18 runs, selecting on source 112 validation AUROC."""
import hashlib
from v28_train import (configure, arrays, model, state_hash, predict, norm, EPOCHS, BS, SEEDS, ARMS, ARCHES,
                       ROOT, OUT, WEIGHTS, sha, np, torch, nn, torchvision, roc_curve, roc_auc_score, json, time)
NEW=ROOT/'03_models_and_outputs/v30_epoch112'
REPORT=ROOT/'04_reports/v30_priority'
def fit(arch,seed,arm,train,val):
    start=time.time()
    name=f'{arch}_{seed}_{arm}'
    original=WEIGHTS/(name+'.pth')
    old=json.loads((OUT/'runs'/(name+'.json')).read_text())
    assert old['sha256']==sha(original)
    assert old['source']==sha(ROOT/'02_scripts/v28_train.py')
    root=NEW/(name+'.pth')
    record=REPORT/'runs'/(name+'.json')
    if record.exists():
        rec=json.loads(record.read_text())
        assert rec['sha256']==sha(root) and rec['protocol']==sha(REPORT/'plan.md') and rec['source']==sha(__file__)
        return
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    net=model(arch)
    info=dict(arch=arch,seed=seed,arm=arm,init=state_hash(net),epochs=[],torch=torch.__version__,
              torchvision=torchvision.__version__,gpu=torch.cuda.get_device_name(),protocol=sha(REPORT/'plan.md'),source=sha(__file__))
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
        assert info['init']==old['init']
        h=old['epochs'][ep-1]
        assert fingerprint==h['draws'] and auc==h['auroc'] and loss_avg==h['train_loss'], (name,ep,auc,h,loss_avg)
        if ep==old['best']:
            saved=torch.load(original,map_location='cpu',weights_only=True)
            assert all(torch.equal(t.cpu(),saved[k]) for k,t in net.state_dict().items())
            info['identical_best_state']=True
        auc112=float(roc_auc_score(vy,predict(net,v[:,1])))
        info['epochs'][-1]['auroc112']=auc112
        if auc112>best:
            best=auc112
            fpr,tpr,thr=roc_curve(vy,scores,drop_intermediate=False)
            ix=np.argmax(np.rint(tpr*vy.sum())*(len(vy)-vy.sum())-np.rint(fpr*(len(vy)-vy.sum()))*vy.sum())
            assert np.isfinite(thr[ix])
            info.update(epoch=ep,val_auc112=best,val_auc224=auc,threshold_logit=float(thr[ix]))
            torch.save(net.state_dict(),root)
        print(root.stem,ep,round(auc,5),round(auc112,5),round(time.time()-start,1),flush=True)
    info['sha256']=sha(root)
    record.write_text(json.dumps(info,indent=2))

def main():
    configure()
    NEW.mkdir(parents=True,exist_ok=True)
    (REPORT/'runs').mkdir(exist_ok=True)
    train,val=arrays('train'),arrays('val')
    changed=[]
    for arch in ARCHES:
        for seed in SEEDS:
            for arm in ARMS:
                name=f'{arch}_{seed}_{arm}'
                fit(arch,seed,arm,train,val)
                changed.append((arch,name))
    assert len(changed)==18
    del train,val
    checks={}
    for ds in ['Bangladesh','RSNA','internal']:
        x,y=arrays(ds)
        for arch,name in changed:
            net=model(arch,False)
            net.load_state_dict(torch.load(NEW/(name+'.pth'),map_location='cpu',weights_only=True))
            scores=np.stack([predict(net,x[:,i]) for i in range(2)])
            assert np.isfinite(scores).all()
            path=NEW/(ds+'_'+name+'.npy')
            np.save(path,scores)
            checks[path.name]=sha(path)
            print(ds,name,flush=True)
            del net
        del x
    (REPORT/'epoch112_score_hashes.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':main()
