"""Generic adapter mean-teacher control; target access is image arrays only.

This is a project baseline inspired by mean-teacher weight averaging, not
an exact reproduction of a named detection self-training publication.
Native 80-class detector IDs are retained inside all training targets.
"""
from pathlib import Path
import copy
import hashlib
import json
import time
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from step4_source_data import NATIVE_BY_NAME, digest
from yoo_reference import make_detector, make_input, attach_adapters, state_hash

METHOD_SETTING_KEYS = (
    'seed','adapter_reduction','learning_rate','momentum','weight_decay',
    'gradient_clip_norm','teacher_ema_decay','pseudo_label_confidence',
    'max_pseudo_labels_per_image','min_box_side','optimizer_image_batch',
    'feature_microbatch','augmentation')

# Exact pre-extension version: its generic view/control-loop semantics are
# unchanged. Retain resume support for the already-saved generic smoke run.
LEGACY_GENERIC_SHA256 = 'e00bf87571c480bf7cbb4caed7566f4257d42d1512a5e0625dbfc970d43b790b'


def adapter_state(model):
    return {name: value.detach().cpu().clone() for name,value in model.state_dict().items()
            if '.acv_adapter.' in name}


def load_adapters(model, state):
    expected = {key for key in model.state_dict() if '.acv_adapter.' in key}
    assert set(state) == expected, 'Adapter checkpoint schema changed'
    with torch.no_grad():
        destination = model.state_dict()
        for key,value in state.items():
            assert destination[key].shape == value.shape
            destination[key].copy_(value.to(destination[key].device))


def independent_pair(root, settings):
    torch.manual_seed(settings['seed'])
    student, cfg = make_detector(root)
    parameters = attach_adapters(student, settings['adapter_reduction'])
    # Do not deepcopy the model: the adapter forward-hook closures would then
    # still refer to the original adapters. Build a separate model and copy data.
    teacher, teacher_cfg = make_detector(root)
    attach_adapters(teacher, settings['adapter_reduction'])
    teacher.load_state_dict(student.state_dict())
    teacher.requires_grad_(False).eval()
    assert cfg.dump() == teacher_cfg.dump()
    teacher_params = dict(teacher.named_parameters())
    assert all(p.data_ptr() != teacher_params[name].data_ptr() for name,p in student.named_parameters())
    assert state_hash(student, adapters=True) == state_hash(teacher, adapters=True)
    assert state_hash(student, adapters=False) == state_hash(teacher, adapters=False)
    return student, teacher, cfg, parameters


def select_pseudo_labels(instances, threshold, cap=100, min_side=1.):
    """CPU arrays with model-native IDs, from teacher predictions, not GT."""
    boxes = instances.pred_boxes.tensor.detach().cpu().numpy().copy()
    scores = instances.scores.detach().cpu().numpy().copy()
    classes = instances.pred_classes.detach().cpu().numpy().copy()
    h,w = instances.image_size
    boxes[:,[0,2]] = np.clip(boxes[:,[0,2]],0,w)
    boxes[:,[1,3]] = np.clip(boxes[:,[1,3]],0,h)
    usable = ((scores > threshold) & np.isfinite(scores) & np.isfinite(boxes).all(axis=1)
              & np.isin(classes, list(NATIVE_BY_NAME.values()))
              & ((boxes[:,2]-boxes[:,0]) >= min_side)
              & ((boxes[:,3]-boxes[:,1]) >= min_side))
    indices = np.where(usable)[0]
    indices = indices[np.argsort(-scores[indices],kind='stable')[:cap]]
    return dict(boxes=boxes[indices], classes=classes[indices], scores=scores[indices])


def strong_augment(image_bgr, boxes, rng, settings, *, apply_photometric=True):
    """Preserve dimensions; mirror boxes with pixels and apply RGB photometrics."""
    assert image_bgr.dtype == np.uint8 and image_bgr.ndim == 3 and image_bgr.shape[2] == 3
    h,w = image_bgr.shape[:2]
    boxes = np.asarray(boxes,dtype=np.float32).reshape(-1,4).copy()
    image = image_bgr.copy()
    flip = bool(rng.random() < settings['horizontal_flip_probability'])
    if flip:
        image = image[:,::-1,:].copy()
        boxes[:,[0,2]] = w-boxes[:,[2,0]]
    factors = {key:float(rng.uniform(*settings[key])) for key in ('brightness','contrast','saturation')}
    # PIL expects RGB. The detector/API uses BGR.
    rgb = Image.fromarray(np.ascontiguousarray(image[:,:,::-1]))
    rgb = ImageEnhance.Brightness(rgb).enhance(factors['brightness'])
    rgb = ImageEnhance.Contrast(rgb).enhance(factors['contrast'])
    rgb = ImageEnhance.Color(rgb).enhance(factors['saturation'])
    blur = bool(rng.random() < settings['blur_probability'])
    radius = float(rng.uniform(*settings['blur_radius'])) if blur else 0.
    if blur:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius))
    output = (np.ascontiguousarray(np.asarray(rgb)[:,:,::-1]) if apply_photometric
              else np.ascontiguousarray(image))
    boxes[:,[0,2]] = np.clip(boxes[:,[0,2]],0,w)
    boxes[:,[1,3]] = np.clip(boxes[:,[1,3]],0,h)
    assert output.shape == image_bgr.shape and output.dtype == np.uint8
    details = dict(horizontal_flip=flip, **factors, blur_radius=radius)
    if not apply_photometric:
        # Still consume exactly the same generic draws: flips remain paired
        # across generic/physics methods. Physics strength has a separate RNG.
        details.update(brightness=1.,contrast=1.,saturation=1.,blur_radius=0.,
                       generic_photometric_applied=False)
    return output, boxes, details


def student_input(image, labels, cfg, augmentation, rng, *, apply_photometric=True):
    from detectron2.structures import Boxes, Instances
    strong, boxes, details = strong_augment(image, labels['boxes'], rng, augmentation,
                                           apply_photometric=apply_photometric)
    sample, resize = make_input(strong, cfg)
    transformed = torch.as_tensor(resize.apply_box(boxes),dtype=torch.float32)
    instances = Instances(tuple(sample['image'].shape[-2:]))
    instances.gt_boxes = Boxes(transformed)
    instances.gt_boxes.clip(instances.image_size)
    instances.gt_classes = torch.as_tensor(labels['classes'],dtype=torch.int64)
    keep = instances.gt_boxes.nonempty(threshold=1e-5)
    sample['instances'] = instances[keep]
    return sample, strong, boxes, details


@torch.no_grad()
def update_teacher(teacher, student, decay):
    assert 0 <= decay < 1
    student_parameters = dict(student.named_parameters())
    count = 0
    for name, parameter in teacher.named_parameters():
        if '.acv_adapter.' in name:
            parameter.mul_(decay).add_(student_parameters[name],alpha=1-decay)
            count += parameter.numel()
    assert count > 0, 'EMA selected no adapter parameters'


def cpu_tree(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value,dict):
        return {key:cpu_tree(item) for key,item in value.items()}
    if isinstance(value,list):
        return [cpu_tree(item) for item in value]
    if isinstance(value,tuple):
        return tuple(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


class GenericTeacherStudent:
    checkpoint_schema = 'generic-teacher-student-v1'

    def __init__(self, root, settings):
        assert set(settings)==set(METHOD_SETTING_KEYS), 'Pass model hyperparameters only, not stream names or evaluator metadata'
        self.settings = copy.deepcopy(settings)
        assert self.settings['optimizer_image_batch'] == 4 and self.settings['feature_microbatch'] == 1
        assert 0 <= self.settings['pseudo_label_confidence'] <= 1
        self.student, self.teacher, self.cfg, self.parameter_counts = independent_pair(root,self.settings)
        self.parameters = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = torch.optim.SGD(self.parameters,lr=settings['learning_rate'],
            momentum=settings['momentum'],weight_decay=settings['weight_decay'])
        self.original_hash = state_hash(self.student,adapters=False)
        self.initial = adapter_state(self.student)
        self.rng = np.random.default_rng(settings['seed'])
        self.batches_seen, self.updates = 0,0
        self.confidence = settings['pseudo_label_confidence']

    def predict(self, images):
        self.teacher.eval()
        with torch.no_grad():
            return [self.teacher([make_input(image,self.cfg)[0]])[0]['instances'].to('cpu') for image in images]

    def reset(self):
        load_adapters(self.student,self.initial)
        load_adapters(self.teacher,self.initial)
        self.optimizer.state.clear()
        self.optimizer.zero_grad(set_to_none=True)
        self.student.eval(); self.teacher.eval()
        self.rng = np.random.default_rng(self.settings['seed'])
        self.batches_seen, self.updates = 0,0
        self.confidence = self.settings['pseudo_label_confidence']

    def prepare_student_input(self, image, labels):
        """Only this view-building hook differs in the physics subclasses."""
        return student_input(image,labels,self.cfg,self.settings['augmentation'],self.rng)

    def adapt_batch(self, images):
        assert isinstance(images,list) and 0 < len(images) <= 4, 'Pass 1-4 BGR uint8 arrays only'
        assert all(isinstance(im,np.ndarray) and im.dtype==np.uint8 and im.ndim==3 and im.shape[2]==3 for im in images)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        # Every prediction is made before any student or teacher update.
        predictions = self.predict(images)
        targets = [select_pseudo_labels(p,self.confidence,self.settings['max_pseudo_labels_per_image'],
                    self.settings['min_box_side']) for p in predictions]
        samples, augmentation_log = [],[]
        for index,(image,labels) in enumerate(zip(images,targets)):
            if len(labels['classes']):
                sample,_,_,details = self.prepare_student_input(image,labels)
                if len(sample['instances']):
                    samples.append((index,sample))
                    augmentation_log.append(dict(image_index=index,**details))
        self.batches_seen += 1
        log = dict(batch=self.batches_seen,images=len(images),
            pseudo_labels=sum(len(t['classes']) for t in targets),
            pseudo_labels_per_image=[len(t['classes']) for t in targets],
            student_images=len(samples),skipped_images=len(images)-len(samples),
            mean_pseudo_confidence=float(np.mean(np.concatenate([t['scores'] for t in targets])))
                                   if any(len(t['scores']) for t in targets) else None,
            updated=False,skip_reason=None,optimizer_steps=0,teacher_ema_updates=0,
            loss_cls=0.,loss_box_reg=0.,loss_rpn_cls=0.,loss_rpn_loc=0.,total_loss=0.,
            gradient_norm_before_clip=0.,prediction_timing='teacher_before_update',
            augmentation=augmentation_log)
        if not samples:
            log['skip_reason'] = 'no_confident_pseudo_labels'
        else:
            from detectron2.utils.events import EventStorage
            self.optimizer.zero_grad(set_to_none=True)
            self.student.train()
            try:
                with EventStorage(self.batches_seen):
                    for image_index,sample in samples:
                        # Deterministic detector proposal sampling, independent of
                        # unrelated notebook RNG use, also reproducible after resume.
                        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                            torch.manual_seed(self.settings['seed']+1000*self.batches_seen+image_index)
                            losses = self.student([sample])
                            assert losses and all(torch.isfinite(loss) for loss in losses.values())
                            for key,value in losses.items():
                                log[key] += float(value.detach())/len(samples)
                            (sum(losses.values())/len(samples)).backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.parameters)
                norm = torch.nn.utils.clip_grad_norm_(self.parameters,self.settings['gradient_clip_norm'])
                assert torch.isfinite(norm) and float(norm)>0, 'Student received no finite learning gradient'
                self.optimizer.step()
                update_teacher(self.teacher,self.student,self.settings['teacher_ema_decay'])
                self.updates += 1
                log.update(updated=True,optimizer_steps=1,teacher_ema_updates=1,
                           gradient_norm_before_clip=float(norm))
            finally:
                self.student.eval()
                self.optimizer.zero_grad(set_to_none=True)
            log['total_loss'] = sum(log[key] for key in ('loss_cls','loss_box_reg','loss_rpn_cls','loss_rpn_loc'))
        assert all(p.grad is None for p in self.teacher.parameters())
        torch.cuda.synchronize()
        log.update(seconds=time.perf_counter()-started,
                   peak_allocated_gpu_mib=round(torch.cuda.max_memory_allocated()/1024**2,1))
        return predictions,log

    def checkpoint_metadata(self):
        return dict(schema=self.checkpoint_schema,implementation_sha256=digest(__file__))

    def validate_checkpoint_metadata(self,state):
        assert state['schema']==self.checkpoint_schema, 'Checkpoint method differs'
        allowed = {digest(__file__)}
        if self.checkpoint_schema == 'generic-teacher-student-v1':
            allowed.add(LEGACY_GENERIC_SHA256)
        assert state['implementation_sha256'] in allowed, 'Checkpoint code differs'

    def save_checkpoint(self,path):
        assert state_hash(self.student,adapters=False)==self.original_hash
        assert state_hash(self.teacher,adapters=False)==self.original_hash
        state = dict(**self.checkpoint_metadata(),settings=self.settings,
            source_checkpoint_sha256=digest(self.cfg.MODEL.WEIGHTS),
            original_model_hash=self.original_hash,torch_version=str(torch.__version__),
            student=adapter_state(self.student),teacher=adapter_state(self.teacher),
            initial=self.initial,optimizer=cpu_tree(self.optimizer.state_dict()),
            augmentation_rng=copy.deepcopy(self.rng.bit_generator.state),
            batches_seen=self.batches_seen,updates=self.updates,confidence=self.confidence)
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(state,path)

    def load_checkpoint(self,path):
        state = torch.load(path,map_location='cpu',weights_only=True)
        self.validate_checkpoint_metadata(state)
        assert state['settings']==self.settings
        assert state['source_checkpoint_sha256']==digest(self.cfg.MODEL.WEIGHTS)
        assert state['original_model_hash']==self.original_hash
        assert state['torch_version']==str(torch.__version__)
        load_adapters(self.student,state['student']); load_adapters(self.teacher,state['teacher'])
        self.initial = state['initial']
        self.optimizer.load_state_dict(state['optimizer'])
        self.rng.bit_generator.state = state['augmentation_rng']
        self.batches_seen,self.updates = state['batches_seen'],state['updates']
        self.confidence = state['confidence']
        self.student.eval(); self.teacher.eval()
