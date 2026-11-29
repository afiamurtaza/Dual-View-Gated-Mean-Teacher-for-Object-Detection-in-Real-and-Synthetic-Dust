"""Read-only XWOD audit. Requires Pillow, numpy, scipy; never alters source data.

Run from the project directory: python scripts/audit_xwod.py
The output directory can be regenerated. Human decisions belong in visual_review.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.fft import dctn

PROJECT = Path(__file__).resolve().parents[1]
NAMES = ['person', 'car', 'truck', 'motorcycle', 'bus', 'bicycle']
COLORS = ['#ff7373', '#5ded77', '#55c8ff', '#ffb347', '#e785ff', '#fff06a']
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_digest(records):
    """Bind human review to both source image bytes and annotation bytes."""
    text='\n'.join(f"{r['image_id']}:{r['sha256']}:{r.get('label_sha256','')}" for r in sorted(records,key=lambda r:r['image_id']))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0] if rows else {})
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def font(size):
    try:
        return ImageFont.truetype('C:/Windows/Fonts/arial.ttf', size)
    except OSError:
        return ImageFont.load_default()


def groups(records, field):
    d = defaultdict(list)
    for r in records:
        if r.get(field):
            d[r[field]].append(r['image_id'])
    return [v for v in d.values() if len(v) > 1]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1) * max(0., y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def annotated(image, boxes, size=(1100, 750)):
    result = ImageOps.contain(image.convert('RGB'), size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(result)
    w, h = result.size
    for b in boxes:
        c, xc, yc, bw, bh = b['class_id'], *b['xywh']
        xy = [(xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h]
        if xy[2] <= xy[0] or xy[3] <= xy[1]:
            continue
        color = COLORS[c] if 0 <= c < 6 else '#ffffff'
        draw.rectangle(xy, outline=color, width=max(1, round(w/650)))
        label = f"{b['line']}:{NAMES[c] if 0 <= c < 6 else c}"
        f = font(max(11, min(16, w//65)))
        tx, ty = max(0, xy[0]), max(0, xy[1]-16)
        bounds = draw.textbbox((tx, ty), label, font=f)
        draw.rectangle(bounds, fill='#111111')
        draw.text((tx, ty), label, fill=color, font=f)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=PROJECT/'Dataset/XWOD/xwod_dataset/xwod_dataset')
    parser.add_argument('--output', type=Path, default=PROJECT/'outputs/xwod_audit')
    args = parser.parse_args()
    base, out = args.dataset.resolve(), args.output.resolve()
    source = base/'xwod-dust'
    if out == base or out.is_relative_to(base):
        parser.error('Audit output must be outside source dataset.')
    out.mkdir(parents=True, exist_ok=True)
    for folder in ['annotated', 'thumbnails', 'contact_sheets', 'pair_sheets']:
        (out/folder).mkdir(exist_ok=True)
    # Remove only this generator's old sheets, preventing stale pages after reruns.
    for folder, pattern in [('contact_sheets','page_*.jpg'),('pair_sheets','pairs_*.jpg')]:
        for stale in (out/folder).glob(pattern):
            stale.unlink()
    weather_rows = list(csv.DictReader((base/'xwod_weather_final.csv').open(encoding='utf-8-sig')))
    weather = {r['image_path']: r['weather_label'] for r in weather_rows}
    issues, boxes, records, thumbs = [], [], [], []
    def issue(image_id, kind, detail, severity='review'):
        issues.append(dict(image_id=image_id, severity=severity, issue=kind, detail=detail))
    if len(weather) != len(weather_rows):
        issue('', 'duplicate_weather_csv_rows', f'{len(weather_rows)-len(weather)} duplicates', 'error')
    image_paths = sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXT and not p.name.startswith('._'))
    rels = {p.relative_to(source).as_posix() for p in image_paths}
    for rel in sorted(set(weather)-rels):
        issue('', 'stale_weather_csv_row', rel, 'error')
    for p in source.rglob('labels/*.txt'):
        if not any(p.parent.parent.joinpath('images',p.stem+ext).exists() for ext in EXT):
            issue(p.stem, 'orphan_label', str(p.relative_to(source)), 'error')
    for n, p in enumerate(image_paths):
        rel = p.relative_to(source).as_posix()
        label = p.parent.parent/'labels'/f'{p.stem}.txt'
        r = dict(image_id=p.stem, image_path=rel, split=p.relative_to(source).parts[0], weather=weather.get(rel,''), sha256=sha(p), bytes=p.stat().st_size)
        if not r['weather']:
            issue(p.stem, 'missing_weather_review', rel, 'error')
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load()
                r.update(width=im.width, height=im.height, mode=im.mode, exif_orientation=im.getexif().get(274,1))
                raw_rgb = im.convert('RGB')
                r['raw_pixel_sha256'] = hashlib.sha256(str(raw_rgb.size).encode()+raw_rgb.tobytes()).hexdigest()
                # XWOD annotations for orientation=2 examples align with EXIF display
                # coordinates. Canonicalize for review and similarity, retaining raw hash.
                im = ImageOps.exif_transpose(im).convert('RGB')
                r['pixel_sha256'] = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                grey32 = np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS), dtype=float)
                dct = dctn(grey32, type=2, norm='ortho')[:8,:8].flatten()
                r['phash'] = f'{int("".join("1" if x > np.median(dct[1:]) else "0" for x in dct),2):016x}'
                g = np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
                r['dhash'] = f'{int("".join(map(str,(g[:,1:]>g[:,:-1]).astype(int).flatten())),2):016x}'
                small = np.asarray(im.resize((96,64),Image.Resampling.LANCZOS),dtype=np.float32)/255
                thumbs.append(small)
                r.update(brightness=round(float(grey32.mean()),3), contrast=round(float(grey32.std()),3), aspect=round(im.width/im.height,5))
                if r['exif_orientation'] != 1:
                    issue(p.stem, 'exif_orientation', str(r['exif_orientation']))
                if min(im.size) < 200:
                    issue(p.stem, 'low_resolution', f'{im.width}x{im.height}', 'info')
                own = []
                if not label.exists():
                    issue(p.stem,'missing_annotation',str(label),'error')
                else:
                    r['label_sha256'] = sha(label)
                    raw = label.read_text(encoding='utf-8-sig')
                    if not raw.strip():
                        issue(p.stem,'empty_annotation','Negative image or missing labels: inspect')
                    seen = set()
                    for lineno, line in enumerate(raw.splitlines(),1):
                        if not line.strip():
                            continue
                        try:
                            vals = list(map(float,line.split()))
                            if len(vals)!=5 or not all(math.isfinite(v) for v in vals):
                                raise ValueError('Expected five finite numbers')
                            c, xc, yc, bw, bh = vals
                            if not c.is_integer() or not 0<=c<6:
                                raise ValueError(f'Class outside integer range 0..5: {c}')
                            xy = [xc-bw/2,yc-bh/2,xc+bw/2,yc+bh/2]
                            if bw<=0 or bh<=0 or not all(-1e-8<=v<=1+1e-8 for v in xy):
                                issue(p.stem,'invalid_box',f'line {lineno}: {line}', 'error')
                            b = dict(image_id=p.stem,line=lineno,class_id=int(c),class_name=NAMES[int(c)],xywh=vals[1:],xyxy=xy,width_px=bw*im.width,height_px=bh*im.height,area_px=bw*bh*im.width*im.height,relative_area=bw*bh,split=r['split'],weather=r['weather'])
                            if tuple(vals) in seen:
                                issue(p.stem,'duplicate_annotation_row',f'line {lineno}: {line}')
                            seen.add(tuple(vals))
                            if min(b['width_px'],b['height_px']) < 2:
                                issue(p.stem,'sub_2px_box',f"line {lineno}: {b['width_px']:.2f}x{b['height_px']:.2f}px",'info')
                            if bw>0 and bh>0 and max(bw*im.width/(bh*im.height),bh*im.height/(bw*im.width))>15:
                                issue(p.stem,'extreme_box_aspect',f'line {lineno}')
                            own.append(b)
                        except ValueError as e:
                            issue(p.stem,'malformed_annotation',f'line {lineno}: {e}','error')
                    for bi, a in enumerate(own):
                        for b in own[bi+1:]:
                            overlap=iou(a['xyxy'],b['xyxy'])
                            if overlap >= .9 and a['class_id']==b['class_id']:
                                issue(p.stem,'same_class_iou_0.9',f"lines {a['line']},{b['line']}; IoU={overlap:.4f}")
                            elif overlap>=.8 and a['class_id']!=b['class_id']:
                                issue(p.stem,'different_class_iou_0.8',f"lines {a['line']},{b['line']}; IoU={overlap:.4f}")
                boxes.extend(own)
                r['box_count']=len(own)
                r['class_counts']=dict(Counter(b['class_name'] for b in own))
                annotated(im,own).save(out/'annotated'/f'{p.stem}.jpg',quality=90)
                ImageOps.contain(im,(560,340)).save(out/'thumbnails'/f'{p.stem}.jpg',quality=88)
        except (OSError,ValueError) as e:
            issue(p.stem,'image_decode_failed',str(e),'error')
            thumbs.append(None)
        for folder in ['images','labels']:
            origin = p if folder=='images' else label
            target = base/'xwod-by-weather'/r['weather']/r['split']/folder/origin.name
            if not target.is_file():
                issue(p.stem,'weather_copy_missing',str(target),'error')
            elif origin.exists() and sha(origin)!=sha(target):
                issue(p.stem,'weather_copy_changed',str(target),'error')
        records.append(r)
        if (n+1)%100==0:
            print(f'Validated {n+1}/{len(image_paths)} images',flush=True)

    expected={f"{r['weather']}/{r['split']}/{f}/{r['image_id']}{'.jpg' if f=='images' else '.txt'}" for r in records for f in ['images','labels']}
    actual={p.relative_to(base/'xwod-by-weather').as_posix() for p in (base/'xwod-by-weather').rglob('*') if p.is_file() and p.suffix.lower() in EXT|{'.txt'} and not p.name.startswith('._')}
    for extra in sorted(actual-expected):
        issue('', 'unexpected_weather_copy', extra,'error')
    # Both byte-identical and decoded-pixel-identical duplicates; source only.
    byte_groups=groups(records,'sha256')
    pixel_groups=groups(records,'pixel_sha256')
    raw_pixel_groups=groups(records,'raw_pixel_sha256')
    duplicates=[]
    byid={r['image_id']:r for r in records}
    for gi,g in enumerate(pixel_groups,1):
        for image_id in g:
            duplicates.append(dict(group_id=f'exact_{gi:03}',image_id=image_id,split=byid[image_id]['split'],weather=byid[image_id]['weather'],byte_identical=len({byid[k]['sha256'] for k in g})==1,annotation_identical=len({byid[k].get('label_sha256') for k in g})==1))
    pairs=[]
    for i,a in enumerate(records):
        if 'phash' not in a: continue
        for j in range(i+1,len(records)):
            b=records[j]
            if 'phash' not in b: continue
            ph=(int(a['phash'],16)^int(b['phash'],16)).bit_count()
            dh=(int(a['dhash'],16)^int(b['dhash'],16)).bit_count()
            # Broad candidate retrieval. Hash agreement is not a duplicate verdict.
            if ph<=12 or dh<=10:
                x,y=thumbs[i],thumbs[j]
                mse=float(np.mean((x-y)**2))
                gx,gy=x.mean(2).flatten(),y.mean(2).flatten()
                corr=float(np.corrcoef(gx,gy)[0,1]) if min(gx.std(),gy.std())>1e-6 else 0.
                pairs.append(dict(image_a=a['image_id'],image_b=b['image_id'],phash_distance=ph,dhash_distance=dh,thumbnail_rmse=round(mse**.5,6),gray_correlation=round(corr,6),cross_split=a['split']!=b['split'],weather_disagreement=a['weather']!=b['weather'],exact_pixels=a['pixel_sha256']==b['pixel_sha256'],review_status='unreviewed'))
    pairs.sort(key=lambda r:(not r['exact_pixels'],min(r['phash_distance'],r['dhash_distance']),-r['gray_correlation']))
    for i,pair in enumerate(pairs,1): pair['pair_id']=f'P{i:04}'
    write_csv(out/'manifest.csv',records)
    (out/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (out/'boxes.json').write_text(json.dumps(boxes,indent=2),encoding='utf-8')
    write_csv(out/'boxes.csv',[{**b,'xywh':json.dumps(b['xywh']),'xyxy':json.dumps(b['xyxy'])} for b in boxes])
    write_csv(out/'structural_issues.csv',issues,['image_id','severity','issue','detail'])
    write_csv(out/'exact_duplicate_groups.csv',duplicates,['group_id','image_id','split','weather','byte_identical','annotation_identical'])
    write_csv(out/'similarity_candidates.csv',pairs,['pair_id','image_a','image_b','phash_distance','dhash_distance','thumbnail_rmse','gray_correlation','cross_split','weather_disagreement','exact_pixels','review_status'])
    # All-image sheets, ordered by split and filename. Each image is represented once.
    for page,start in enumerate(range(0,len(records),12),1):
        sheet=Image.new('RGB',(2240,1188),'#111820')
        d=ImageDraw.Draw(sheet)
        for local,r in enumerate(records[start:start+12]):
            x,y=(local%4)*560,(local//4)*396
            d.text((x+6,y+3),f"{start+local+1:03} {r['image_id']} | {r['weather']}",fill='white',font=font(16))
            d.text((x+6,y+25),f"{r.get('width')}x{r.get('height')} | {r.get('box_count')} boxes",fill='#aabbcc',font=font(14))
            ap=out/'annotated'/f"{r['image_id']}.jpg"
            if ap.exists():
                with Image.open(ap) as im:
                    im=ImageOps.contain(im,(556,340))
                    sheet.paste(im,(x+(560-im.width)//2,y+48+(340-im.height)//2))
        sheet.save(out/'contact_sheets'/f'page_{page:02}.jpg',quality=93)
    # Pair sheets contain four pairs each for easy side-by-side comparison.
    strong=[p for p in pairs if p['phash_distance']<=8 or (p['dhash_distance']<=6 and p['gray_correlation']>=.85)]
    for page,start in enumerate(range(0,len(strong),4),1):
        sheet=Image.new('RGB',(1200,1320),'#111820')
        d=ImageDraw.Draw(sheet)
        for k,pair in enumerate(strong[start:start+4]):
            y=k*330
            d.text((6,y+2),f"{pair['pair_id']} pHash={pair['phash_distance']} dHash={pair['dhash_distance']} cross-split={pair['cross_split']} corr={pair['gray_correlation']}",fill='white',font=font(16))
            for side,key in enumerate(['image_a','image_b']):
                iid=pair[key]
                d.text((side*600+6,y+24),f"{iid} | {byid[iid]['weather']}",fill='white',font=font(16))
                with Image.open(out/'thumbnails'/f'{iid}.jpg') as im:
                    im=ImageOps.contain(im,(596,275))
                    sheet.paste(im,(side*600+(600-im.width)//2,y+48))
        sheet.save(out/'pair_sheets'/f'pairs_{page:03}.jpg',quality=93)
    summary=dict(generated_utc=datetime.now(timezone.utc).isoformat(),source=str(source),images=len(records),annotation_boxes=len(boxes),weather=dict(Counter(r['weather'] for r in records)),splits=dict(Counter(r['split'] for r in records)),split_weather={s:dict(Counter(r['weather'] for r in records if r['split']==s)) for s in ['train','valid','test']},class_map={i:n for i,n in enumerate(NAMES)},class_map_basis='https://github.com/kuanting/xwod (class order; visually cross-checked). Original data.yaml absent in supplied subset.',class_boxes=dict(Counter(b['class_name'] for b in boxes)),weather_class_boxes={w:dict(Counter(b['class_name'] for b in boxes if b['weather']==w)) for w in sorted(set(weather.values()))},split_class_boxes={s:dict(Counter(b['class_name'] for b in boxes if b['split']==s)) for s in ['train','valid','test']},dimensions=dict(Counter(f"{r.get('width')}x{r.get('height')}" for r in records)),issues=dict(Counter(i['issue'] for i in issues)),exact_byte_groups=byte_groups,exact_pixel_groups=pixel_groups,exact_redundant_images=sum(len(g)-1 for g in pixel_groups),exact_cross_split_groups=[g for g in pixel_groups if len({byid[i]['split'] for i in g})>1],similarity_candidates=len(pairs),strong_similarity_pairs=len(strong),small_boxes_native_lt32=sum(b['area_px']<32**2 for b in boxes),tiny_min_dimension_lt2px=sum(min(b['width_px'],b['height_px'])<2 for b in boxes),method_limitations=['No original URLs/video IDs: source-scene grouping must be inferred visually.','Perceptual hashes retrieve candidates; false positives and missed crops are possible.','Contact-sheet visual screening is not exhaustive instance-by-instance relabeling.','Image-only weather tags cannot establish physical particle composition.','No cross-dataset COCO/DAWN overlap check: those datasets are not provided.'])
    summary['raw_pixel_groups'] = raw_pixel_groups
    summary['pixel_hash_space'] = 'EXIF-transposed RGB pixels; raw_pixel_sha256 retained separately'
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    review_path=out/'visual_review.csv'
    if not review_path.exists():
        write_csv(review_path,[dict(image_id=r['image_id'],screened='pending',weather_proposal='',annotation_status='not_certified',notes='') for r in records])
    make_gallery(out,records,summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['dimensions','exact_byte_groups','exact_pixel_groups','exact_cross_split_groups']},indent=2),flush=True)


def make_gallery(out,records,summary):
    template='''<!doctype html><html lang="en"><meta charset="utf-8"><title>XWOD audit gallery</title>
<style>body{background:#111820;color:#edf3f8;font:16px system-ui;margin:24px}header{position:sticky;top:0;background:#111820;padding:10px;z-index:3}a{color:#88ceff}input,select,button{padding:9px;margin:4px;background:#253444;color:white;border:1px solid #54677a;border-radius:6px}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:16px}article{background:#1c2937;padding:12px;border-radius:8px}img{width:100%;height:245px;object-fit:contain}small{color:#b5c7d9}dialog{width:94vw;max-width:1500px;background:#111820;color:white;border:1px solid #7b94ad}dialog img{height:75vh}pre{white-space:pre-wrap}#legend{font-size:14px}dialog::backdrop{background:#000c}</style>
<header><h1>XWOD — complete audit gallery</h1><p>560 source images, with annotations as supplied. Originals are unchanged. Labels show annotation line number and class. Confirmed fixes are in the separate normalization copy; this gallery preserves audit evidence.</p>
<p><a href="AUDIT_REPORT.html">Audit report</a> · <a href="summary.json">Machine summary</a> · <a href="manifest.csv">Manifest</a> · <a href="structural_issues.csv">Structural issues</a> · <a href="visual_review.csv">Visual review</a> · <a href="similarity_candidates.csv">Similarity candidates</a></p>
<input id="search" placeholder="Search image ID / review notes"><select id="weather"><option value="">All weather</option><option>sand_dust</option><option>haze_fog</option><option>uncertain_mixed</option></select><select id="split"><option value="">All original splits</option><option>train</option><option>valid</option><option>test</option></select><button id="toggle">Show original images</button><span id="count"></span><p id="legend">0 person · 1 car · 2 truck · 3 motorcycle · 4 bus · 5 bicycle</p></header>
<div id="grid"></div><dialog id="detail"><button id="close">Close</button><button id="previous">Previous</button><button id="next">Next</button><button id="modalToggle">Toggle original / boxes</button><h2 id="title"></h2><img id="large"><pre id="metadata"></pre></dialog>
<script>const data=PAYLOAD; let filtered=data, annotated=true, index=0;const $=s=>document.getElementById(s);function src(r){return annotated?'annotated/'+r.image_id+'.jpg':r.original_url}function render(){filtered=data.filter(r=>(!$('weather').value||r.weather===$('weather').value)&&(!$('split').value||r.split===$('split').value)&&JSON.stringify(r).toLowerCase().includes($('search').value.toLowerCase()));$('count').textContent=filtered.length+' images';$('grid').replaceChildren(...filtered.map((r,i)=>{const a=document.createElement('article');const h=document.createElement('b');h.textContent=r.image_id;const p=document.createElement('p');p.textContent=r.weather+' | '+r.width+'×'+r.height+' | '+r.box_count+' boxes';const im=document.createElement('img');im.loading='lazy';im.src=src(r);im.alt=r.image_id;im.onclick=()=>show(i);a.append(h,p,im);return a}));}function show(i){index=(i+filtered.length)%filtered.length;const r=filtered[index];$('title').textContent=r.image_id+' | '+r.weather;$('large').src=src(r);$('metadata').textContent=JSON.stringify({classes:r.class_counts,source:r.image_path,sha256:r.sha256,review:r.review||'See visual_review.csv'},null,2);if(!$('detail').open)$('detail').showModal()}['search','weather','split'].forEach(s=>$(s).oninput=render);$('toggle').onclick=()=>{annotated=!annotated;$('toggle').textContent=annotated?'Show original images':'Show bounding boxes';render()};$('close').onclick=()=>$('detail').close();$('previous').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1);$('modalToggle').onclick=()=>{annotated=!annotated;$('toggle').textContent=annotated?'Show original images':'Show bounding boxes';render();show(index)};document.addEventListener('keydown',e=>{if($('detail').open){if(e.key==='ArrowRight')show(index+1);if(e.key==='ArrowLeft')show(index-1)}});render();</script></html>'''
    enriched=[]
    for r in records:
        item=dict(r)
        item['original_url']=Path(os.path.relpath(Path(summary['source'])/r['image_path'],out)).as_posix()
        enriched.append(item)
    template=template.replace('PAYLOAD',json.dumps(enriched).replace('</','<\\/'))
    (out/'gallery.html').write_text(template,encoding='utf-8')


if __name__=='__main__':
    main()
