"""Steps 10/11 orchestration: methods receive images; this evaluator owns labels.

No adaptation implementation/settings are changed. Independent runs start fresh.
Completed run caches are verified; incomplete runs restart from the source.
"""
from pathlib import Path
import contextlib
import copy
import csv
import gc
import hashlib
import io
import json
import random
import time
import numpy as np
import torch
from coco_project import (ProjectPaths, save, sha, file_inventory, frozen_inventory,
    verify_frozen, relabel_coco_to_xwod, shared_evaluator, image_only_batches,
    runtime_report, XWOD_NAMES)
from teacher_student import GenericTeacherStudent, METHOD_SETTING_KEYS, adapter_state, cpu_tree, select_pseudo_labels
from physics_teacher_student import PhysicsTeacherStudent
from yoo_reference import make_detector, make_input, attach_adapters, YooReference, state_hash

METHODS=('frozen','yoo_reference','generic_teacher_student','physics_level0','physics_level1')
CONDITIONS=('clean','mild','moderate','severe')
CODE_FILES=('dev_comparison.py','coco_project.py','yoo_reference.py','teacher_student.py',
            'physics_teacher_student.py','dust_validation.py','step4_source_data.py')


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def subset_annotations(data, ids):
    ids=list(ids); selected=set(ids)
    assert len(ids)==len(selected) and selected <= {im['id'] for im in data['images']}
    images={im['id']:im for im in data['images']}
    return {**{k:v for k,v in data.items() if k not in ('images','annotations')},
        'images':[images[i] for i in ids],
        'annotations':[ann for ann in data['annotations'] if ann['image_id'] in selected]}


def validate_stream_rows(rows, ids):
    assert len(rows)==len(ids)==63
    assert [int(r['image_id']) for r in rows]==list(ids),'Stream scene order differs'
    assert [r['sample_id'] for r in rows]==[f'frame_{i:06d}' for i in range(63)]
    return {r['sample_id']:int(r['image_id']) for r in rows}


def validate_logs(logs, kind):
    assert len(logs)==16 and [r['images'] for r in logs]==[4]*15+[3]
    for row in logs:
        assert row['prediction_timing'] in ('before_update','teacher_before_update')
        assert row['prediction_before_update_contract'] and 0 <= row['optimizer_steps'] <= 1
        assert row['model_seconds']>0 and row['peak_allocated_gpu_mib']>0
        for key in ('loss_cls','loss_box_reg','loss_rpn_cls','loss_rpn_loc','global_align','foreground_align','total_loss'):
            assert row.get(key) is None or np.isfinite(row[key])
        if kind=='frozen': assert row['optimizer_steps']==0 and row['total_loss'] is None
        elif kind=='yoo_reference': assert row['optimizer_steps']==1 and row['pseudo_labels'] is None
        else:
            assert row['teacher_ema_updates']==row['optimizer_steps']
            assert row['student_images']+row['skipped_images']==row['images']
            assert row['updated']==bool(row['optimizer_steps'])
            assert row['pseudo_labels']==sum(row['pseudo_labels_per_image'])
            if row['student_images']==0:
                assert row['optimizer_steps']==0 and row['skip_reason']=='no_confident_pseudo_labels'


def evaluate_predictions(evaluator, gt_path, detections):
    """Use the supplied COCO evaluator; fill its empty-prediction special case."""
    data=read(gt_path); ids={im['id'] for im in data['images']}
    assert all(d['image_id'] in ids and d['category_id'] in range(6) for d in detections)
    metrics=evaluator.coco_evaluate(gt_path,detections)
    metrics.pop('summary_text',None)
    if not detections:
        support=metrics.pop('support')
        metrics['per_class']={name:dict(AP50=0. if n else None,AP=0. if n else None,support=n)
                              for name,n in support.items()}
        metrics['mAP75']=0. if any(support.values()) else None
        metrics['AR100']=0. if any(support.values()) else None
        areas=[a.get('area',a['bbox'][2]*a['bbox'][3]) for a in data['annotations'] if not a.get('iscrowd',0)]
        for key,predicate in [('AP_small',lambda a:a<32**2),('AP_medium',lambda a:32**2<=a<96**2),
                              ('AP_large',lambda a:a>=96**2)]:
            metrics[key]=0. if any(predicate(a) for a in areas) else None
    # COCO's -1 sentinel means an unsupported size/metric, never -100% AP.
    for key in ('mAP','mAP50','mAP75','AP_small','AP_medium','AP_large','AR100'):
        if metrics.get(key) is not None and metrics[key]<0: metrics[key]=None
    assert metrics['n_images']==len(ids)
    return metrics


def prefix_metrics(evaluator, full_gt, predictions, ids, sizes, output):
    data=read(full_gt); curves=[]
    for n in sizes:
        prefix=ids[:n]; selected=set(prefix)
        target=Path(output)/f'prefix_{n:02d}.json'
        save(target,subset_annotations(data,prefix))
        dets=[d for d in predictions if d['image_id'] in selected]
        metrics=evaluate_predictions(evaluator,target,dets)
        curves.append(dict(images=n,metrics=metrics,scene_ids=prefix))
    return curves


class DevComparison:
    # Old Step 10-11 development comparison; not used by Steps 0-5. Its config and results are in archive/
    # (archive/configs/, archive/outputs/step10_11_dev_comparison_v1/); move them back before running this class.
    # Steps 0-5 only use evaluate_predictions() from this file.
    def __init__(self,root):
        self.root=Path(root).resolve(); self.paths=ProjectPaths(self.root)
        self.output=self.root/'outputs/step10_11_dev_comparison_v1'
        self.output.mkdir(parents=True,exist_ok=True)
        self.protocol=read(self.root/'configs/step10_11_dev_comparison_v1.json')
        assert self.protocol['methods']==list(METHODS) and self.protocol['conditions']==list(CONDITIONS)
        assert self.protocol['scene_count']==63 and self.protocol['batch_size']==4
        assert self.protocol['cumulative_prefix_sizes']==[16,32,48,63]
        assert not self.protocol['hyperparameter_tuning'] and not self.protocol['held_out_evaluation']
        self.generic=read(self.root/self.protocol['generic_settings'])
        self.yoo=read(self.root/self.protocol['yoo_settings'])
        self.physics=read(self.root/self.protocol['physics_settings'])
        self.common={k:self.generic[k] for k in METHOD_SETTING_KEYS}
        assert self.physics['common_settings']==self.generic
        assert self.generic['seed']==self.yoo['seed']==self.protocol['seed']
        for key in ('learning_rate','momentum','weight_decay','gradient_clip_norm','adapter_reduction'):
            assert self.generic[key]==self.yoo[key]
        self.evaluator=shared_evaluator(self.paths)
        mapping=read(self.paths.root/'configs/dataset_class_mapping.json')['classes']
        self.remap={c['d2_coco80_index']:c['xwod_id'] for c in mapping}
        self.evaluator.check_coco80_indices(self.remap,self.paths.class_map)
        meta=read(self.paths.dev_streams/'meta.json')
        assert meta['recipe']==self.protocol['stream_recipe'] and meta['batch_size']==4
        self.ids=meta['adaptation_ids']; assert len(set(self.ids))==len(self.ids)==63
        self.lookups={}; self.ground_truths={}; streams={}
        for condition in CONDITIONS:
            stream=self.paths.dev_streams/f'streamA_{condition}.txt'
            with stream.with_suffix('.meta.csv').open(newline='') as f: rows=list(csv.DictReader(f))
            self.lookups[condition]=validate_stream_rows(rows,self.ids)
            assert len(stream.read_text().splitlines())==63
            source=self.paths.processed/('splits/dev.json' if condition=='clean' else f'synth/dev/{condition}.json')
            data=subset_annotations(relabel_coco_to_xwod(read(source)),self.ids)
            target=self.output/'evaluator_only'/f'{condition}_dev63.json'; save(target,data)
            self.ground_truths[condition]=target
            streams[condition]=dict(txt_sha256=sha(stream),metadata_sha256=sha(stream.with_suffix('.meta.csv')),
                                    evaluator_gt_sha256=sha(target))
        statistics_path=self.root/self.protocol['source_statistics']
        self.statistics=torch.load(statistics_path,map_location='cpu',weights_only=True)
        source_sha=sha(self.root/self.protocol['source_checkpoint'])
        assert self.statistics['source_images']==2000
        assert self.statistics['metadata']['source_checkpoint_sha256']==source_sha
        self.runtime=runtime_report()
        self.runtime.update(cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
        self.inputs=dict(protocol=self.protocol,runtime=self.runtime,settings_generic=self.generic,settings_yoo=self.yoo,
            settings_physics=self.physics,source_checkpoint_sha256=source_sha,
            source_statistics_sha256=sha(statistics_path),stream_hashes=streams,scene_ids=self.ids,
            class_map_sha256=sha(self.root/'configs/dataset_class_mapping.json'),
            code_sha256={name:sha(self.root/'scripts'/name) for name in CODE_FILES},
            supplied_evaluator_sha256=sha(self.paths.coco/'scripts/eval_source.py'),
            supplied_dust_sha256={name:sha(self.paths.coco/'dust'/name) for name in ('physics.py','colour.py')},
            torch_version=str(torch.__version__))
        path=self.output/'inputs.json'
        if path.exists(): assert read(path)==self.inputs,'Protocol/code/inputs changed: use a new output version'
        else: save(path,self.inputs)
        save(self.output/'runtime.json',self.runtime)
        self.results={}

    def protected_inventory(self):
        directories=['outputs/step4_yoo','outputs/generic_teacher_student','outputs/step7_dust_validation',
            'outputs/physics_adaptation_v1','outputs/internal_dev_comparison_v1',
            'outputs/coco_readiness/dev_streams_v1','outputs/coco_readiness/checkpoints']
        return dict(directories={p:file_inventory(self.root/p) for p in directories},
            notebooks={p.relative_to(self.root).as_posix():sha(p) for p in (self.root/'notebooks').rglob('*.ipynb')
                if p.name!='Step10_11_Dev_Learning_Comparison.ipynb'},
            method_code={name:sha(self.root/'scripts'/name) for name in CODE_FILES if name!='dev_comparison.py'},
            configs={p.name:sha(p) for p in (self.root/'configs').glob('*.json')})

    def cache_inventory(self):
        return {p.relative_to(self.paths.coco).as_posix():sha(p) for p in self.paths.coco.rglob('*')
                if p.is_file() and any(x in ('__pycache__','.pytest_cache') for x in p.parts)}

    def start_integrity(self):
        self.before=frozen_inventory(self.paths); self.protected_before=self.protected_inventory()
        self.cache_before=self.cache_inventory()
        prior=read(self.root/'outputs/physics_adaptation_v1/inputs_before.json')
        assert self.before==prior['datasets'] and self.cache_before==prior['caches']
        save(self.output/'integrity_before.json',dict(datasets=self.before,protected=self.protected_before,caches=self.cache_before))
        return dict(files_verified=sum(map(len,self.before.values())),previous_dataset_hashes_match=True)

    def _build(self,kind):
        seed=self.protocol['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if kind=='generic_teacher_student':
            method=GenericTeacherStudent(self.root,self.common); model=None; cfg=method.cfg
            counts=method.parameter_counts
        elif kind.startswith('physics_'):
            method=PhysicsTeacherStudent(self.root,self.common,self.physics[kind]); model=None; cfg=method.cfg
            counts=method.parameter_counts
        else:
            model,cfg=make_detector(self.root); method=None; counts=dict(blocks=0,trainable_parameters=0)
            if kind=='yoo_reference':
                counts=attach_adapters(model,self.yoo['adapter_reduction'])
                method=YooReference(model,cfg,self.statistics,learning_rate=self.yoo['learning_rate'],
                    gamma=self.yoo['ema_gamma'],momentum=self.yoo['momentum'],weight_decay=self.yoo['weight_decay'],
                    clip_norm=self.yoo['gradient_clip_norm'],confidence=self.yoo['foreground_confidence'])
        assert cfg.MODEL.ROI_HEADS.NUM_CLASSES==80
        if kind!='frozen': assert counts['blocks']==16 and counts['trainable_parameters']==211702
        return model,method,cfg,counts

    def _terminal_state(self,folder,kind,model,method):
        if kind=='frozen':
            save(folder/'terminal_state.json',dict(type='frozen-source-provenance',source_sha256=self.inputs['source_checkpoint_sha256']))
            return 'terminal_state.json'
        if kind!='yoo_reference':
            method.save_checkpoint(folder/'terminal_checkpoint.pt')
            return 'terminal_checkpoint.pt'
        # Complete terminal snapshot; no new mid-stream resume API is claimed.
        torch.save(dict(schema='yoo-dev-terminal-v1',adapters=adapter_state(model),
            optimizer=cpu_tree(method.optimizer.state_dict()),
            target_means=cpu_tree(method.alignment.target),alignment_counts=method.alignment.counts,
            source_checkpoint_sha256=self.inputs['source_checkpoint_sha256'],
            statistics_sha256=self.inputs['source_statistics_sha256'],
            implementation_sha256=self.inputs['code_sha256']['yoo_reference.py'],
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            batches_completed=16,resume_api_validated=False),folder/'terminal_checkpoint.pt')
        return 'terminal_checkpoint.pt'

    def run_one(self,kind,condition):
        assert kind in METHODS and condition in CONDITIONS
        folder=self.output/kind/condition; folder.mkdir(parents=True,exist_ok=True)
        run_signature=signature(dict(inputs=self.inputs,method=kind,condition=condition))
        completed=folder/'completion.json'
        if completed.exists():
            manifest=read(completed)
            assert manifest['run_signature']==run_signature,'Cached run signature differs'
            assert all(sha(folder/name)==digest for name,digest in manifest['artifacts'].items()),'Cached artifacts changed'
            result=read(folder/'result.json'); self.results.setdefault(kind,{})[condition]=result
            print(f'Reused verified complete run: {kind} / {condition}',flush=True)
            return result
        gc.collect(); torch.cuda.empty_cache()
        initialized=time.perf_counter(); model,method,cfg,counts=self._build(kind)
        initialization_seconds=time.perf_counter()-initialized
        source_model=method.student if hasattr(method,'student') else model
        initial_hash=state_hash(source_model,False)
        adapter_hash=state_hash(source_model,True) if kind!='frozen' else None
        assert all(not p.requires_grad for n,p in source_model.named_parameters() if '.acv_adapter.' not in n)
        before_path=folder/'start_state.json'
        save(before_path,dict(source_sha256=self.inputs['source_checkpoint_sha256'],
            original_model_hash=initial_hash,adapter_hash=adapter_hash,parameters=counts,
            fresh_source=True,initialization_seconds=initialization_seconds,seed=self.protocol['seed']))
        predictions=[]; native=[]; logs=[]; seen=[]
        loader=iter(image_only_batches(self.paths.dev_streams/f'streamA_{condition}.txt',
            self.paths.clean,self.paths.processed,self.paths.dev_streams,batch_size=4))
        started=time.perf_counter()
        for index in range(1,17):
            load_start=time.perf_counter(); batch=next(loader); loading_seconds=time.perf_counter()-load_start
            call_start=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
            if kind=='frozen':
                with torch.no_grad():
                    output=[model([make_input(image,cfg)[0]])[0]['instances'].to('cpu') for image in batch['images']]
                log=dict(images=len(batch['images']),optimizer_steps=0,prediction_timing='before_update',
                    total_loss=None,pseudo_labels=None,student_images=None,skipped_images=None,
                    mean_pseudo_confidence=None,updated=False,skip_reason='frozen_no_learning')
            else:
                output,log=method.adapt_batch(batch['images'])
                if kind=='yoo_reference':
                    log.update(pseudo_labels=None,student_images=None,skipped_images=None,
                        mean_pseudo_confidence=None,updated=True,skip_reason=None,
                        alignment_feature_counts={str(k):v for k,v in method.alignment.counts.items()})
            torch.cuda.synchronize(); model_seconds=time.perf_counter()-call_start
            log.update(batch=index,images_seen=min(index*4,63),data_loading_seconds=loading_seconds,
                model_seconds=model_seconds,peak_allocated_gpu_mib=round(torch.cuda.max_memory_allocated()/1024**2,1),
                peak_reserved_gpu_mib=round(torch.cuda.max_memory_reserved()/1024**2,1),
                prediction_before_update_contract=True)
            assert len(output)==len(batch['sample_ids'])==len(batch['images'])
            for sample_id,p in zip(batch['sample_ids'],output):
                image_id=self.lookups[condition][sample_id]; seen.append(image_id)
                boxes=p.pred_boxes.tensor.numpy(); scores=p.scores.numpy(); classes=p.pred_classes.numpy()
                assert np.isfinite(boxes).all() and np.isfinite(scores).all()
                native.extend(dict(image_id=image_id,sample_id=sample_id,native_class=int(c),
                    bbox_xyxy=list(map(float,b)),score=float(s)) for b,s,c in zip(boxes,scores,classes))
                predictions.extend(self.evaluator.remap_detections(image_id,boxes,scores,classes,self.remap))
            logs.append(log)
            save(folder/'update_log.json',logs); save(folder/'predictions.json',predictions)
            save(self.output/'progress.json',dict(method=kind,condition=condition,images=len(seen),
                total_images=63,batches=index,updates=sum(r['optimizer_steps'] for r in logs)))
            if index%4==0 or index==16:
                print(f'{kind} / {condition}: {len(seen)}/63 frames, updates={sum(r["optimizer_steps"] for r in logs)}',flush=True)
        stream_wall_seconds=time.perf_counter()-started
        assert seen==self.ids and logs[-1]['images']==3
        validate_logs(logs,kind)
        assert state_hash(source_model,False)==initial_hash
        if hasattr(method,'teacher'):
            assert state_hash(method.teacher,False)==initial_hash
            assert all(p.grad is None for p in method.teacher.parameters())
        changed=state_hash(source_model,True)!=adapter_hash if kind!='frozen' else False
        save(folder/'predictions_native.json',native)
        columns=['batch','images','images_seen','optimizer_steps','updated','skip_reason',
            'loss_cls','loss_box_reg','loss_rpn_cls','loss_rpn_loc','global_align','foreground_align','total_loss',
            'pseudo_labels','mean_pseudo_confidence','student_images','skipped_images',
            'data_loading_seconds','model_seconds','peak_allocated_gpu_mib','peak_reserved_gpu_mib']
        with (folder/'update_log.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader()
            writer.writerows({k:r.get(k) for k in columns} for r in logs)
        terminal=self._terminal_state(folder,kind,model,method)
        metric_start=time.perf_counter()
        curves=prefix_metrics(self.evaluator,self.ground_truths[condition],predictions,self.ids,
                             self.protocol['cumulative_prefix_sizes'],self.output/'evaluator_only'/condition)
        metrics=curves[-1]['metrics']; assert metrics['n_images']==63
        save(folder/'cumulative_metrics.json',curves)
        total_labels=sum(r.get('pseudo_labels') or 0 for r in logs)
        confidence=(sum((r.get('mean_pseudo_confidence') or 0)*(r.get('pseudo_labels') or 0) for r in logs)/total_labels
                    if total_labels else None)
        result=dict(method=kind,condition=condition,run_signature=run_signature,metrics=metrics,
            images=63,batches=16,last_batch_images=3,update_opportunities=16,
            optimizer_updates=sum(r['optimizer_steps'] for r in logs),
            skipped_update_batches=sum(not r['updated'] for r in logs) if kind!='frozen' else None,
            pseudo_labels=total_labels if kind not in ('frozen','yoo_reference') else None,
            mean_pseudo_confidence=confidence,
            student_images=sum(r.get('student_images') or 0 for r in logs) if kind not in ('frozen','yoo_reference') else None,
            mean_model_seconds_per_image=sum(r['model_seconds'] for r in logs)/63,
            steady_model_seconds_per_image=sum(r['model_seconds'] for r in logs[1:])/59,
            model_seconds=sum(r['model_seconds'] for r in logs),stream_wall_seconds=stream_wall_seconds,
            initialization_seconds=initialization_seconds,evaluator_seconds=time.perf_counter()-metric_start,
            max_allocated_gpu_mib=max(r['peak_allocated_gpu_mib'] for r in logs),
            max_reserved_gpu_mib=max(r['peak_reserved_gpu_mib'] for r in logs),
            original_detector_weights_unchanged=True,adapters_changed=changed,
            fresh_source_initialization=True,prediction_timing='before_batch_update',
            target_labels_used_for_adaptation=False,terminal_state=terminal,
            ground_truth_sha256=sha(self.ground_truths[condition]),
            stream_txt_sha256=self.inputs['stream_hashes'][condition]['txt_sha256'])
        save(folder/'result.json',result)
        artifacts=['result.json','start_state.json','update_log.json','update_log.csv','predictions.json',
                   'predictions_native.json','cumulative_metrics.json',terminal]
        save(completed,dict(run_signature=run_signature,artifacts={p:sha(folder/p) for p in artifacts}))
        self.results.setdefault(kind,{})[condition]=result
        save(self.output/'completed_runs.json',self.results)
        print(f'RESULT {kind} / {condition}: mAP50={100*metrics["mAP50"]:.3f}%, mAP50-95={100*metrics["mAP"]:.3f}%',flush=True)
        del model,method,source_model,output
        gc.collect(); torch.cuda.empty_cache()
        return result

    def run_method(self,kind):
        for condition in CONDITIONS: self.run_one(kind,condition)
        return self.results[kind]

    def validate_all(self):
        assert set(self.results)==set(METHODS)
        originals=set(); adapters=set()
        for kind in METHODS:
            assert set(self.results[kind])==set(CONDITIONS)
            for condition in CONDITIONS:
                result=self.results[kind][condition]
                assert result['images']==63 and result['batches']==16 and result['last_batch_images']==3
                folder=self.output/kind/condition
                validate_logs(read(folder/'update_log.json'),kind)
                start=read(folder/'start_state.json'); originals.add(start['original_model_hash'])
                if kind!='frozen': adapters.add(start['adapter_hash'])
                assert result['ground_truth_sha256']==sha(self.ground_truths[condition])
                assert result['stream_txt_sha256']==self.inputs['stream_hashes'][condition]['txt_sha256']
        assert len(originals)==1 and len(adapters)==1,'Methods did not share fresh source starts'
        validation=dict(runs=20,images_per_run=63,total_image_presentations=1260,
            identical_source_starts=True,identical_scene_order=True,batch_size=4,remainder_images=3,
            prediction_timing='before_batch_update',update_opportunities_per_run=16,
            actual_empty_target_skips_logged=True,all_original_weights_unchanged=True)
        save(self.output/'run_validation.json',validation)
        save(self.output/'step10_completion.json',dict(step=10,status='FULL_DEV_LOGGING_COMPLETE',
            **validation,accuracy_curves='cumulative prefixes 16/32/48/63',
            terminal_states_saved=True,losses='task-specific; absent losses are N/A, not zero'))
        return validation

    def summary_rows(self):
        rows=[]
        for condition in CONDITIONS:
            frozen=self.results['frozen'][condition]['metrics']
            generic=self.results['generic_teacher_student'][condition]['metrics']
            for kind in METHODS:
                r=self.results[kind][condition]; m=r['metrics']
                rows.append(dict(condition=condition,method=kind,mAP50_percent=100*m['mAP50'],
                    mAP50_95_percent=100*m['mAP'],delta_AP50_vs_frozen=100*(m['mAP50']-frozen['mAP50']),
                    delta_AP50_vs_generic=100*(m['mAP50']-generic['mAP50']),
                    updates=r['optimizer_updates'],pseudo_labels=r['pseudo_labels'],
                    mean_pseudo_confidence=r['mean_pseudo_confidence'],student_images=r['student_images'],
                    model_ms_per_image=1000*r['mean_model_seconds_per_image'],
                    peak_gpu_mib=r['max_allocated_gpu_mib']))
        save(self.output/'summary.json',rows)
        with (self.output/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        save(self.output/'step11_completion.json',dict(step=11,status='INITIAL_FIVE_METHOD_MATCHED_DEV_COMPARISON_COMPLETE',
            seed=self.protocol['seed'],conditions=list(CONDITIONS),methods=list(METHODS),
            hyperparameters_tuned=False,repeated_seeds=False,reliable_improvement_established=False,
            final_evaluation_run=False))
        return rows

    def finish(self):
        frozen=verify_frozen(self.paths,self.before)
        assert self.protected_inventory()==self.protected_before,'Earlier artifacts or settings changed'
        assert self.cache_inventory()==self.cache_before,'Frozen package caches changed'
        status=dict(status='STEPS_10_11_INITIAL_DEV_COMPARISON_COMPLETE',frozen_inputs=frozen,
            prior_artifacts_notebooks_method_code_and_configs_unchanged=True,frozen_package_caches_unchanged=True,
            run_validation=read(self.output/'run_validation.json'),results=self.results,
            protocol=self.protocol,hyperparameter_tuning_run=False,repeated_seed_order_analysis_run=False,
            final_eval_inference_run=False,retention_inference_run=False,xwod_inference_run=False,
            reliable_accuracy_improvement_established=False,
            next_work='Review dev differences, choose development tuning/ablation settings, then retention/uncertainty work; do not treat one run as final evidence.')
        save(self.output/'results.json',status)
        return status
