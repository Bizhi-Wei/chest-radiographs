"""Cache locked paired inputs locally. No shared images or identifiers in deliverables."""
from pathlib import Path
import hashlib, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import pydicom
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'04_reports/v28_priority'
CACHE = ROOT/'tmp/v28_inputs'
SRC = ROOT/'01_data/chest_xray_patient_split_dedup_clean'
BD = ROOT/'01_data/external/bdcxr_3257/test_age_1_to_5'
RS = ROOT/'01_data/external/rsna_pneumonia'
SM = ROOT/'04_reports/clean_rebuild_20260706/patient_split_manifest.csv'
RM = ROOT/'04_reports/rsna_independent_domain_shift_20260823/cohort_selection.csv'
HIST = ROOT/'04_reports/bdcxr_multiresolution_mitigation_20261203'
def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def prepare_jobs():
    d=pd.read_csv(SM)
    assert len(d)==d.sha256.nunique()==5824 and d.groupby('patient_id').split.nunique().max()==1
    for part,n in [('train',4077),('val',874),('internal',873)]:
        sub=d[d.split==('test' if part=='internal' else part)]
        assert len(sub)==n and set(sub.label)=={'NORMAL','PNEUMONIA'}
        yield part,[(SRC/r.split/r.label/r.destination_name,int(r.label=='PNEUMONIA'),r.patient_id,r.sha256) for r in sub.itertuples()]
    assert sha(BD/'manifest.csv')==json.loads((HIST/'metadata.json').read_text())['manifest_sha256']
    bd=pd.read_csv(BD/'manifest.csv')
    assert bd.image_id.nunique()==len(bd)==1639 and bd.label.sum()==1323
    yield 'Bangladesh',[(BD/'images'/(r.image_id+'.jpg'),r.label,r.image_id,r.decoded_pixel_sha256) for r in bd.itertuples()]
    rs=pd.read_csv(RM,dtype={'SOPInstanceUID':str})
    sel=rs[rs.age.between(0,17)].sort_values('nih_image').drop_duplicates('patient_id')
    maps=pd.read_json(RS/'pneumonia-challenge-dataset-mappings_2018.json')
    sel=sel.merge(maps,on='SOPInstanceUID',validate='one_to_one')
    assert len(sel)==491 and sel.label.sum()==160 and (sel.img_id==sel.nih_image).all()
    assert ((sel.cls=='Lung Opacity').astype(int)==sel.label).all() and set(sel.cls)=={'Lung Opacity','Normal'}
    yield 'RSNA',[(RS/'mdai_rsna_project_images_2018-07-20'/r.StudyInstanceUID/r.SeriesInstanceUID/(r.SOPInstanceUID+'.dcm'),r.label,r.patient_id,None) for r in sel.itertuples()]

def pair(job):
    path,y,g,digest=job
    if digest is None:
        ds=pydicom.dcmread(path)
        assert ds.SOPInstanceUID==path.stem and ds.PhotometricInterpretation in ['MONOCHROME1','MONOCHROME2']
        a=ds.pixel_array
        if ds.PhotometricInterpretation=='MONOCHROME1': a=a.max()-a
        if a.dtype!=np.uint8: a=(a/max(1,float(a.max()))*255).astype(np.uint8)
        image=Image.fromarray(a)
    else:
        with Image.open(path) as im: image=im.convert('L')
        if path.suffix.lower()!='.jpg' or not path.name.startswith('BDCXR-'):
            assert sha(path)==digest, path.name
    h=hashlib.sha256(f'{image.width}x{image.height}:'.encode()+image.tobytes()).hexdigest()
    if path.name.startswith('BDCXR-'): assert h==digest
    def resize(im,s): return im.resize((s,s),Image.Resampling.BILINEAR)
    return np.stack([resize(image,224),resize(resize(image,112),224)]),h

def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    stats={'source_manifest':sha(SM),'rsna_manifest':sha(RM),'bd_manifest':sha(BD/'manifest.csv')}
    seen=set()
    for name,jobs in prepare_jobs():
        dest=CACHE/(name+'.npy')
        x=np.lib.format.open_memmap(dest,mode='w+',dtype=np.uint8,shape=(len(jobs),2,224,224))
        hashes=[]
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i,(p,h) in enumerate(pool.map(pair,jobs)):
                x[i]=p
                hashes.append(h)
        x.flush()
        del x
        y=np.array([j[1] for j in jobs])
        groups=pd.factorize(np.array([j[2] for j in jobs]))[0]
        np.savez(CACHE/(name+'_idx.npz'),y=y,groups=groups)
        stats[name]=dict(n=len(y),positive=int(y.sum()),groups=len(set(groups)),duplicates=len(y)-len(set(hashes)),
                         overlap_previous_parts=len(set(hashes)&seen),inputs=sha(dest),
                         labels_groups=hashlib.sha256(y.tobytes()+groups.tobytes()).hexdigest())
        print(name,stats[name],flush=True)
        seen.update(hashes)
    (OUT/'inputs.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__': main()
