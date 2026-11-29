"""Combine computational checks with recorded visual evidence. Source is read-only."""
import csv
import html
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from audit_xwod import PROJECT, NAMES, iou, make_gallery, write_csv, snapshot_digest


class UnionFind:
    def __init__(self,ids): self.parent={i:i for i in ids}
    def find(self,i):
        if self.parent[i]!=i: self.parent[i]=self.find(self.parent[i])
        return self.parent[i]
    def union(self,a,b): self.parent[self.find(a)]=self.find(b)


def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table>'


def main():
    out=PROJECT/'outputs/xwod_audit'
    summary=json.loads((out/'summary.json').read_text())
    records=json.loads((out/'manifest.json').read_text())
    evidence=json.loads((out/'visual_evidence.json').read_text())
    if evidence.get('source_snapshot_sha256')!=snapshot_digest(records):
        raise ValueError('Visual review belongs to a different source snapshot; review changed files first.')
    boxes=json.loads((out/'boxes.json').read_text())
    byid={r['image_id']:r for r in records};bybox=defaultdict(list)
    for b in boxes:bybox[b['image_id']].append(b)
    pairs=list(csv.DictReader((out/'similarity_mirror_candidates.csv').open(encoding='utf-8-sig')))
    uf=UnionFind(byid)
    for p in pairs:
        p['review_status']=evidence['pair_verdicts'].get(p['pair_id'],'not_visually_reviewed')
        if p['review_status']=='same_source_image':uf.union(p['image_a'],p['image_b'])
    for g in summary['raw_pixel_groups']:
        for i in g[1:]:uf.union(g[0],i)
    # Additional manually verified edges can cover crops missed by hash retrieval.
    for edge in evidence.get('additional_source_pairs',[]):uf.union(edge['image_a'],edge['image_b'])
    buckets=defaultdict(list)
    for iid in byid:buckets[uf.find(iid)].append(iid)
    source_groups=[];members=[];reps=[];leakage=[]
    priority={'test':0,'valid':1,'train':2}
    for n,ids in enumerate(sorted(buckets.values(),key=lambda g:min(g)),1):
        ids=sorted(ids);gid=f'S{n:04}'
        best=sorted(ids,key=lambda i:(-byid[i]['width']*byid[i]['height'],i))[0]
        safe=sorted(ids,key=lambda i:(priority[byid[i]['split']],-byid[i]['width']*byid[i]['height'],i))[0]
        splits=sorted({byid[i]['split'] for i in ids})
        source_groups.append(dict(source_group=gid,members=ids,canonical_high_resolution=best,canonical_preserve_holdout=safe,original_splits=splits,weather_labels=sorted({byid[i]['weather'] for i in ids}),class_count_conflict=len({json.dumps(byid[i]['class_counts'],sort_keys=True) for i in ids})>1,review_status='confirmed_source_variants' if len(ids)>1 else 'no_confirmed_match',scene_grouping_complete=False))
        reps.append(dict(source_group=gid,image_id=best,image_path=byid[best]['image_path'],split=byid[best]['split'],weather=byid[best]['weather'],group_size=len(ids),use_status='provisional_pending_annotation_weather_review'))
        for iid in ids:
            row=dict(source_group=gid,image_id=iid,original_split=byid[iid]['split'],weather=byid[iid]['weather'],group_size=len(ids),canonical_high_resolution=best,canonical_preserve_holdout=safe,cross_split=len(splits)>1)
            members.append(row)
            if len(splits)>1:leakage.append(row)
            byid[iid]['source_group']=gid
    write_csv(out/'reviewed_similarity_pairs.csv',[p for p in pairs if p['review_status']!='not_visually_reviewed'])
    write_csv(out/'all_similarity_candidates_review_status.csv',pairs)
    write_csv(out/'source_group_members.csv',members)
    write_csv(out/'cross_split_leakage.csv',leakage)
    write_csv(out/'provisional_unique_representatives.csv',reps)
    (out/'source_groups.json').write_text(json.dumps(source_groups,indent=2),encoding='utf-8')
    comparisons=[]
    for gn,g in enumerate(summary['raw_pixel_groups'],1):
        for iid in g[1:]:
            a,b=g[0],iid;mirror=(byid[a]['exif_orientation']==2)!=(byid[b]['exif_orientation']==2)
            ba,bb=bybox[a],bybox[b];ca=Counter(x['class_id'] for x in ba);cb=Counter(x['class_id'] for x in bb);matches=[]
            for c in range(6):
                aa=[x['xyxy'] for x in ba if x['class_id']==c];ab=[x['xyxy'] for x in bb if x['class_id']==c]
                if mirror:ab=[[1-x[2],x[1],1-x[0],x[3]] for x in ab]
                if aa and ab:
                    mat=np.array([[iou(x,y) for y in ab] for x in aa]);ii,jj=linear_sum_assignment(-mat);matches.extend(mat[ii,jj].tolist())
            comparisons.append(dict(exact_group=gn,image_a=a,image_b=b,classes_and_counts_equal=ca==cb,box_count_a=len(ba),box_count_b=len(bb),class_counts_a=json.dumps(dict(ca)),class_counts_b=json.dumps(dict(cb)),minimum_matched_iou=round(min(matches),5) if matches else '',mean_matched_iou=round(float(np.mean(matches)),5) if matches else '',comparison_basis='normalized_display_boxes; horizontal mirror compensated',annotation_file_bytes_equal=byid[a]['label_sha256']==byid[b]['label_sha256']))
    write_csv(out/'exact_duplicate_annotation_comparison.csv',comparisons)
    review=[]
    for r in records:
        n=evidence['notes'].get(r['image_id'],{})
        review.append(dict(image_id=r['image_id'],image_path=r['image_path'],original_weather=r['weather'],source_group=r['source_group'],screened='annotated_contact_sheet',detail_viewed=n.get('detail_viewed',False),weather_proposal=n.get('weather_proposal','no_change_proposed_at_screening'),annotation_status=n.get('annotation_status','no_obvious_error_at_screening_not_certified'),notes=n.get('notes','Contact-sheet screening only; instance-by-instance correctness not certified.')))
        r['review']=review[-1]
    write_csv(out/'visual_review.csv',review)
    queue=[r for r in review if r['annotation_status'] not in ['no_obvious_error_at_screening_not_certified','screening_suspicion_resolved','exif_alignment_verified'] or r['weather_proposal']!='no_change_proposed_at_screening']
    write_csv(out/'review_queue.csv',queue)
    write_csv(out/'confirmed_class_corrections.csv',evidence['class_corrections'])
    raw_groups=summary['raw_pixel_groups']
    totals=dict(images=len(records),boxes=len(boxes),raw_pixel_duplicate_groups=len(raw_groups),raw_pixel_redundant_images=sum(len(g)-1 for g in raw_groups),byte_duplicate_groups=len(summary['exact_byte_groups']),display_pixel_duplicate_groups=len(summary['exact_pixel_groups']),confirmed_source_variant_groups=sum(len(g['members'])>1 for g in source_groups),images_in_variant_groups=sum(len(g['members']) for g in source_groups if len(g['members'])>1),redundant_source_variants=len(records)-len(source_groups),provisional_unique_source_images=len(source_groups),cross_split_source_groups=sum(len(g['original_splits'])>1 for g in source_groups),cross_split_images=len(leakage),same_image_pairs_visually_confirmed=sum(p['review_status']=='same_source_image' for p in pairs),pairs_visually_reviewed=len(evidence['pair_verdicts']),unreviewed_similarity_candidates=sum(p['review_status']=='not_visually_reviewed' for p in pairs),confirmed_wrong_class_boxes=len(evidence['class_corrections']),confirmed_wrong_class_images=len({x['image_id'] for x in evidence['class_corrections']}),review_queue_images=len(queue),orientation_2_images=sum(r['exif_orientation']==2 for r in records),raw_exact_pairs_with_class_count_conflicts=sum(not r['classes_and_counts_equal'] for r in comparisons),source_groups_with_class_count_conflicts=sum(g['class_count_conflict'] for g in source_groups if len(g['members'])>1),ready_for_final_evaluation=False)
    (out/'findings.json').write_text(json.dumps(totals,indent=2),encoding='utf-8')
    make_gallery(out,records,summary)
    # Keep the detailed prose template separate from the measured tables.
    template=(PROJECT/'scripts/xwod_report_template.html').read_text(encoding='utf-8')
    weather_table=table(['Original split','Sand/dust','Haze/fog','Uncertain','Total'],[[sp,summary['split_weather'][sp].get('sand_dust',0),summary['split_weather'][sp].get('haze_fog',0),summary['split_weather'][sp].get('uncertain_mixed',0),summary['splits'][sp]] for sp in ['train','valid','test']]+[['Total',385,167,8,560]])
    class_table=table(['ID','Class','All boxes','Sand/dust boxes','Train','Validation','Test'],[[i,n,summary['class_boxes'].get(n,0),summary['weather_class_boxes']['sand_dust'].get(n,0),*[summary['split_class_boxes'][sp].get(n,0) for sp in ['train','valid','test']]] for i,n in enumerate(NAMES)])
    leak_table=table(['Source group','Original splits','Files','Class-count disagreement'],[[g['source_group'],', '.join(g['original_splits']),'<br>'.join(g['members']),g['class_count_conflict']] for g in source_groups if len(g['original_splits'])>1])
    queue_table=table(['Image','Weather proposal','Annotation status','Evidence / next action'],[[f'<a href="annotated/{r["image_id"]}.jpg">{r["image_id"]}</a>',html.escape(r['weather_proposal']),html.escape(r['annotation_status']),html.escape(r['notes'])] for r in queue])
    for key,value in {**totals,'weather_table':weather_table,'class_table':class_table,'leakage_table':leak_table,'queue_table':queue_table}.items():template=template.replace('{{'+key+'}}',str(value))
    (out/'AUDIT_REPORT.html').write_text(template,encoding='utf-8')
    print(json.dumps(totals,indent=2))


if __name__=='__main__':main()
