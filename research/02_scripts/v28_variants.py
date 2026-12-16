"""Additional exploratory controls on BDCXR, separated from the original plan."""
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import sys,json
from PIL import Image
import numpy as np
import pandas as pd
import torch
from v28_inputs import BD,CACHE,OUT,ROOT,sha
from v28_train import ARCHES,ARMS,SEEDS,WEIGHTS,configure,predict,model,arrays
from v28_rank import audit, fixed

def variants(path):
    with Image.open(path) as im:
        gray=im.convert('L')
    def bil(im,side):return im.resize((side,side),Image.Resampling.BILINEAR)
    standard=bil(gray,224)
    buf=BytesIO()
    standard.save(buf,'JPEG',quality=75,optimize=False)
    buf.seek(0)
    with Image.open(buf) as dec: compressed=dec.convert('L')
    return np.stack([standard,bil(bil(gray,160),224),gray.resize((224,224),Image.Resampling.LANCZOS),compressed])
def cache():
    data=pd.read_csv(BD/'manifest.csv')
    paths=[BD/'images'/f'{i}.jpg' for i in data.image_id]
    cache=np.lib.format.open_memmap(CACHE/'extra.npy',mode='w+',dtype=np.uint8,shape=(len(paths),4,224,224))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,p in enumerate(pool.map(variants,paths)):cache[i]=p
    cache.flush()
    assert np.array_equal(cache[:,0],np.load(CACHE/'Bangladesh.npy',mmap_mode='r')[:,0])

def main():
    configure()
    variants_file=CACHE/'extra.npy'
    imgs=torch.from_numpy(np.load(variants_file,mmap_mode='c')).cuda()
    y=np.load(CACHE/'Bangladesh_idx.npz')['y']
    records=[]
    for arch in ARCHES:
        for arm in ARMS:
            for seed in SEEDS:
                name=f'{arch}_{seed}_{arm}'
                meta=json.loads((OUT/'runs'/(name+'.json')).read_text())
                f=WEIGHTS/(name+'.pth')
                assert sha(f)==meta['sha256']
                net=model(arch,False)
                net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
                before=np.load(WEIGHTS/'predictions'/('Bangladesh_'+name+'.npy'))[0]
                scores=np.stack([predict(net,imgs[:,i]) for i in range(4)])
                assert np.array_equal(before,scores[0])
                np.save(WEIGHTS/('extra_'+name+'.npy'),scores)
                for tag,after in zip(['identity','bilinear160','lanczos224','jpeg75'],scores):
                    a=audit(before,after,y,410)
                    assert not a['tie_other']
                    records.append(dict(arch=arch,arm=arm,seed=seed,variant=tag,**a,**fixed(after,y,meta['threshold_logit'])))
                del net
                print(name,flush=True)
    df=pd.DataFrame(records)
    assert df[df.variant=='identity'].exits.sum()==0
    df.to_csv(OUT/'extra_controls.csv',index=False)
if __name__=='__main__':
    if '--cache-only' in sys.argv:cache()
    else:main()
