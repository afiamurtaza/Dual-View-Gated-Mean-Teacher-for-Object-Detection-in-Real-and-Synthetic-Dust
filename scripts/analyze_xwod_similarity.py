"""Extend the audit with mirror-aware similarity and reproducible review sheets.

No perceptual match is silently removed. Human verdicts are kept separately.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dctn
from skimage.metrics import structural_similarity

from audit_xwod import PROJECT, font, write_csv


def hashes(im):
    im=im.convert('L')
    ar=np.asarray(im.resize((32,32),Image.Resampling.LANCZOS),dtype=float)
    v=dctn(ar,type=2,norm='ortho')[:8,:8].flatten()
    ph=int(''.join('1' if x>np.median(v[1:]) else '0' for x in v),2)
    d=np.asarray(im.resize((9,8),Image.Resampling.LANCZOS))
    dh=int(''.join(map(str,(d[:,1:]>d[:,:-1]).astype(int).flatten())),2)
    return ph,dh


def main():
    out=PROJECT/'outputs/xwod_audit'
    records=json.loads((out/'manifest.json').read_text())
    features=[]
    for r in records:
        with Image.open(out/'thumbnails'/f"{r['image_id']}.jpg") as im:
            im=im.convert('RGB')
            features.append((hashes(im),hashes(ImageOps.mirror(im)),np.asarray(im.resize((96,64)),dtype=float)/255))
    pairs=[]
    for i,a in enumerate(records):
        for j in range(i+1,len(records)):
            b=records[j]
            fa,fb=features[i],features[j]
            p0=(fa[0][0]^fb[0][0]).bit_count()
            p1=(fa[0][0]^fb[1][0]).bit_count()
            d0=(fa[0][1]^fb[0][1]).bit_count()
            d1=(fa[0][1]^fb[1][1]).bit_count()
            mirror=(p1,d1)<(p0,d0)
            ph,dh=(p1,d1) if mirror else (p0,d0)
            raw_same=a['raw_pixel_sha256']==b['raw_pixel_sha256']
            display_same=a['pixel_sha256']==b['pixel_sha256']
            if ph>12 and min(d0,d1)>10 and not raw_same and not display_same:
                continue
            x,y=fa[2],fb[2][:,::-1] if mirror else fb[2]
            gx,gy=x.mean(2),y.mean(2)
            corr=float(np.corrcoef(gx.flatten(),gy.flatten())[0,1])
            ssim=float(structural_similarity(gx,gy,data_range=1))
            # Normalized RMSE robust to contrast changes, for ranking only.
            zrmse=float(np.sqrt(np.mean(((gx-gx.mean())/(gx.std()+1e-6)-(gy-gy.mean())/(gy.std()+1e-6))**2)))
            pairs.append(dict(image_a=a['image_id'],image_b=b['image_id'],phash_distance=ph,dhash_distance=dh,alignment='mirror_b' if mirror else 'as_displayed',gray_ssim=round(ssim,5),gray_correlation=round(corr,5),contrast_normalized_rmse=round(zrmse,5),cross_split=a['split']!=b['split'],weather_disagreement=a['weather']!=b['weather'],exact_raw_pixels=raw_same,exact_display_pixels=display_same,review_status='pending'))
    pairs.sort(key=lambda p:(not (p['exact_raw_pixels'] or p['exact_display_pixels']),p['phash_distance'],-p['gray_ssim']))
    for i,p in enumerate(pairs,1): p['pair_id']=f'M{i:04}'
    write_csv(out/'similarity_mirror_candidates.csv',pairs)
    selected=[p for p in pairs if p['exact_raw_pixels'] or p['exact_display_pixels'] or p['phash_distance']<=10 or (p['dhash_distance']<=6 and p['gray_correlation']>=.88)]
    folder=out/'mirror_pair_sheets'
    folder.mkdir(exist_ok=True)
    for old in folder.glob('pairs_*.jpg'): old.unlink()
    byid={r['image_id']:r for r in records}
    for page,start in enumerate(range(0,len(selected),6),1):
        sheet=Image.new('RGB',(1280,1800),'#111820');d=ImageDraw.Draw(sheet)
        for k,p in enumerate(selected[start:start+6]):
            y=k*300
            d.text((6,y),f"{p['pair_id']} p={p['phash_distance']} d={p['dhash_distance']} SSIM={p['gray_ssim']} {p['alignment']} cross-split={p['cross_split']}",fill='white',font=font(16))
            for side,key in enumerate(['image_a','image_b']):
                iid=p[key]
                d.text((side*640+6,y+24),f"{iid} | {byid[iid]['weather']}",fill='white',font=font(16))
                with Image.open(out/'thumbnails'/f'{iid}.jpg') as im:
                    im=ImageOps.contain(im,(636,248))
                    sheet.paste(im,(side*640+(640-im.width)//2,y+48))
        sheet.save(folder/f'pairs_{page:03}.jpg',quality=92)
    write_csv(out/'similarity_priority_review.csv',selected)
    # Special EXIF proof sheets use corrected annotated previews from the audit.
    exif=[r for r in records if r['exif_orientation']==2]
    folder=out/'orientation_sheets';folder.mkdir(exist_ok=True)
    for page,start in enumerate(range(0,len(exif),9),1):
        sheet=Image.new('RGB',(1800,1140),'#111820');d=ImageDraw.Draw(sheet)
        for k,r in enumerate(exif[start:start+9]):
            x,y=(k%3)*600,(k//3)*380
            d.text((x+4,y+2),r['image_id']+' | EXIF mirrored',fill='white',font=font(18))
            with Image.open(out/'annotated'/f"{r['image_id']}.jpg") as im:
                im=ImageOps.contain(im,(594,350));sheet.paste(im,(x+(600-im.width)//2,y+28))
        sheet.save(folder/f'orientation_{page:02}.jpg',quality=93)
    print(json.dumps(dict(all_candidates=len(pairs),priority_pairs=len(selected),priority_sheets=(len(selected)+5)//6,priority_cross_split=sum(p['cross_split'] for p in selected),priority_phash_hist=dict(Counter(p['phash_distance'] for p in selected))),indent=2))


if __name__=='__main__':main()
