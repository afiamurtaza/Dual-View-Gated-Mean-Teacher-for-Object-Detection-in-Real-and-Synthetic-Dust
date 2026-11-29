"""Project port of Yoo et al. (CVPR 2024), always-update adapter alignment.

Algorithm reference: natureyoo/ContinualTTA_ObjectDetection, commit
aebb6fdd29fa595e89a75c567d859e868cc0ae85 (Apache-2.0).
This port keeps the project's common 80-class source checkpoint and only
aligns the six traffic classes for which the supplied train6 has labels.
It is a documented project adaptation, not an exact published-score reproduction.
"""
from pathlib import Path
import hashlib
import inspect
import json
import math
import time
import numpy as np
import torch
from torch import nn
from step4_source_data import digest, NATIVE_BY_NAME

FEATURE_SCHEMA = 'fpn-p2-p6-spatial-mean_roi-fc2_iou-0.5_cap100_v1'
UPSTREAM_COMMIT = 'aebb6fdd29fa595e89a75c567d859e868cc0ae85'


def make_detector(root):
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file('COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml'))
    cfg.MODEL.WEIGHTS = str(Path(root) / 'outputs/coco_readiness/checkpoints/model_final_b275ba.pkl')
    provenance = json.loads(Path(cfg.MODEL.WEIGHTS).with_name('source_checkpoint.json').read_text())
    assert digest(cfg.MODEL.WEIGHTS) == provenance['sha256'], 'Common source checkpoint changed'
    cfg.MODEL.DEVICE = 'cuda'
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = .05
    predictor = DefaultPredictor(cfg)
    model = predictor.model.eval()
    assert cfg.MODEL.ROI_HEADS.NUM_CLASSES == 80
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, cfg


def make_input(bgr, cfg):
    from detectron2.data.transforms import ResizeShortestEdge
    assert isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8
    assert bgr.ndim == 3 and bgr.shape[2] == 3
    h, w = bgr.shape[:2]
    transform = ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST]*2, cfg.INPUT.MAX_SIZE_TEST).get_transform(bgr)
    resized = transform.apply_image(bgr)
    return dict(image=torch.as_tensor(np.ascontiguousarray(resized.transpose(2, 0, 1))).float(),
                height=h, width=w), transform


def forward_features(model, inputs, predictions=False):
    """No GT accepted. Proposals are detached, while ROI features keep gradients."""
    images = model.preprocess_image(inputs)
    features = model.backbone(images.tensor)
    with torch.no_grad():
        proposals, _ = model.proposal_generator(images, {k: v.detach() for k,v in features.items()}, None)
    heads = model.roi_heads
    pooled = heads.box_pooler([features[k] for k in heads.box_in_features],
                             [p.proposal_boxes for p in proposals])
    box_features = heads.box_head(pooled)
    logits, deltas = heads.box_predictor(box_features)
    global_features = {k: value.mean(dim=(2, 3)) for k,value in features.items()}
    result = None
    if predictions:
        instances, _ = heads.box_predictor.inference((logits, deltas), proposals)
        result = model._postprocess(instances, inputs, images.image_sizes)
    return global_features, box_features, logits, proposals, result


class Moments:
    """Full-covariance sufficient statistics; float64 prevents cancellation."""
    def __init__(self, width, device='cuda'):
        self.count = 0
        self.total = torch.zeros(width, dtype=torch.float64, device=device)
        self.cross = torch.zeros(width, width, dtype=torch.float64, device=device)

    def add(self, x):
        if not len(x):
            return
        x = x.detach().to(device=self.total.device, dtype=torch.float64)
        self.count += len(x)
        self.total += x.sum(0)
        self.cross += x.T @ x

    def finish(self):
        assert self.count >= 2, 'Not enough source features to estimate covariance'
        mean = self.total / self.count
        cov = (self.cross - torch.outer(self.total, self.total)/self.count)/(self.count-1)
        cov = (cov + cov.T)/2
        assert torch.isfinite(mean).all() and torch.isfinite(cov).all()
        return dict(mean=mean.float().cpu(), covariance=cov.float().cpu(), count=self.count)


def collect_source_statistics(model, cfg, manifest_path, output):
    """SOURCE-only phase: proposal features matched to source GT at IoU > .5."""
    import cv2
    from detectron2.structures import Boxes, pairwise_iou
    manifest_path, output = Path(manifest_path), Path(output)
    meta = dict(source_manifest_sha256=digest(manifest_path),
                source_checkpoint_sha256=digest(cfg.MODEL.WEIGHTS),
                config_sha256=hashlib.sha256(cfg.dump().encode()).hexdigest(),
                feature_schema=FEATURE_SCHEMA, foreground_classes=NATIVE_BY_NAME,
                source_feature_code_sha256=hashlib.sha256(''.join(inspect.getsource(obj) for obj in
                    (forward_features, make_input, Moments, collect_source_statistics)).encode()).hexdigest())
    if output.exists():
        saved = torch.load(output, map_location='cpu', weights_only=True)
        assert saved['metadata'] == meta, 'Statistics inputs changed; choose a new output version'
        print('Reusing matching, verified source statistics:', output, flush=True)
        return saved
    manifest = json.loads(manifest_path.read_text())
    global_stats = {k: Moments(256) for k in ('p2','p3','p4','p5','p6')}
    foreground = {k: Moments(1024) for k in NATIVE_BY_NAME.values()}
    generator = torch.Generator(device='cpu').manual_seed(manifest['recipe']['seed'])
    started = time.perf_counter()
    with torch.no_grad():
        for index, row in enumerate(manifest['images'], 1):
            bgr = cv2.imread(str(manifest_path.parent/'images'/row['file_name']))
            assert bgr is not None
            inp, transform = make_input(bgr, cfg)
            gl, fg, _, proposals, _ = forward_features(model, [inp])
            for key in gl:
                global_stats[key].add(gl[key])
            annotations = row['annotations']
            if annotations:
                boxes = np.array([a['bbox'] for a in annotations], dtype=np.float32).reshape(-1,4)
                boxes[:,2:] += boxes[:,:2]
                gt = Boxes(torch.as_tensor(transform.apply_box(boxes), device='cuda'))
                gt.clip(inp['image'].shape[-2:])
                labels = torch.tensor([a['native_class'] for a in annotations], device='cuda')
                overlaps, matched = pairwise_iou(proposals[0].proposal_boxes, gt).max(dim=1)
                for key in foreground:
                    indices = torch.where((overlaps > .5) & (labels[matched] == key))[0]
                    # Same per-image/per-class cap used by the released collector.
                    if len(indices) > 100:
                        pick = torch.randperm(len(indices), generator=generator)[:100].to(indices.device)
                        indices = indices[pick]
                    foreground[key].add(fg[indices])
            if index % 100 == 0 or index == len(manifest['images']):
                print(f'Source feature extraction: {index}/{len(manifest["images"])} '
                      f'({time.perf_counter()-started:.1f}s)', flush=True)
    statistics = dict(metadata=meta, gl={k:m.finish() for k,m in global_stats.items()},
                      fg={k:m.finish() for k,m in foreground.items()},
                      source_images=len(manifest['images']), upstream_commit=UPSTREAM_COMMIT)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.pt.partial')
    torch.save(statistics, temporary)
    temporary.replace(output)
    print('Saved source statistics:', output, flush=True)
    return statistics


class Adapter(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=32):
        super().__init__()
        self.down = nn.Conv2d(in_channels, in_channels//reduction, 1, bias=True)
        self.up = nn.Conv2d(in_channels//reduction, out_channels, 1, bias=True)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(torch.relu(self.down(x)))


def attach_adapters(model, reduction=32):
    from detectron2.modeling.backbone.resnet import BottleneckBlock
    blocks = [b for b in model.backbone.bottom_up.modules() if isinstance(b, BottleneckBlock)]
    assert len(blocks) == 16
    for block in blocks:
        assert not hasattr(block, 'acv_adapter'), 'Adapters already attached'
        adapter = Adapter(block.conv3.in_channels, block.conv3.out_channels, reduction).to(
            device=block.conv3.weight.device, dtype=block.conv3.weight.dtype)
        block.add_module('acv_adapter', adapter)
        # conv3's input is the activated conv2 output, as in the upstream block.
        # Its output is still before the residual sum and final ReLU.
        def parallel_branch(module, args, output, adapter=adapter):
            return output + adapter(args[0])
        block.conv3.register_forward_hook(parallel_branch)
    trainable = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
    assert trainable and all('.acv_adapter.' in name for name,_ in trainable)
    return dict(blocks=len(blocks), trainable_parameters=sum(p.numel() for _,p in trainable),
                total_parameters=sum(p.numel() for p in model.parameters()))


def state_hash(model, adapters=False):
    hasher = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        if ('.acv_adapter.' in key) == adapters:
            hasher.update(key.encode())
            hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


class FeatureAlignment:
    """The released equal-covariance symmetric KL in its quadratic form."""
    def __init__(self, statistics, gamma=128, frequency_weight=True, device='cuda'):
        self.gamma = gamma
        self.frequency_weight = frequency_weight
        self.source = {}
        self.precision = {}
        for family in ('gl','fg'):
            for key, row in statistics[family].items():
                token = (family, key)
                mean = row['mean'].to(device)
                cov = row['covariance'].to(device)
                ridge = max(float(cov.max())/30, 1e-6)
                regularized = cov + torch.eye(len(mean), device=device)*ridge
                cholesky = torch.linalg.cholesky(regularized)
                self.source[token] = mean
                self.precision[token] = torch.cholesky_inverse(cholesky)
        self.reset()

    def reset(self):
        self.target = {key: value.clone() for key,value in self.source.items()}
        self.counts = {key: 0 for family,key in self.source if family == 'fg'}

    @staticmethod
    def features_by_key(gl, fg, logits, threshold=.5):
        values = {('gl',key): value for key,value in gl.items()}
        confidence, classes = logits.softmax(dim=1)[:,:-1].max(dim=1)
        for key in NATIVE_BY_NAME.values():
            selected = (confidence >= threshold) & (classes == key)
            if selected.any():
                values[('fg',key)] = fg[selected]
        return values

    def prepare(self, rows):
        """Aggregate the whole image batch before updating any EMA or weights."""
        grouped = {}
        for image in rows:
            for key, value in image.items():
                grouped.setdefault(key, []).append(value)
        next_counts = self.counts.copy()
        for family,key in grouped:
            if family == 'fg':
                next_counts[key] += sum(len(v) for v in grouped[(family,key)])
        coefficients, next_means = {}, self.target.copy()
        losses = dict(global_align=0., foreground_align=0.)
        for token, chunks in grouped.items():
            values = torch.cat(chunks)
            previous = self.target[token]
            current = previous + (values.sum(0)-len(values)*previous)/self.gamma
            delta = current-self.source[token]
            weight = 1.
            if token[0] == 'fg' and self.frequency_weight:
                weight = min(math.log(max(next_counts.values())/next_counts[token[1]])+.01, 10.)**2
            loss = weight*.5*torch.dot(delta, self.precision[token]@delta)
            assert torch.isfinite(loss) and 0 <= float(loss) < 1e5, 'Invalid alignment loss'
            losses['global_align' if token[0]=='gl' else 'foreground_align'] += float(loss)
            coefficients[token] = (weight*(self.precision[token]@delta)/self.gamma).detach()
            next_means[token] = current.detach()
        return coefficients, next_means, next_counts, losses


class YooReference:
    """Images-only adaptation API; never receives target GT, paths or severity.

    Two passes avoid retaining four full backbone graphs on an 8-GB GPU.
    First pass obtains predictions and exact whole-batch loss coefficients;
    second pass accumulates the same loss gradients one image at a time.
    All images are individually padded in both passes and source collection.
    """
    def __init__(self, model, cfg, statistics, learning_rate=.001, gamma=128,
                 momentum=.9, weight_decay=.0001, clip_norm=1., confidence=.5):
        self.model, self.cfg = model, cfg
        self.alignment = FeatureAlignment(statistics, gamma)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.clip_norm, self.confidence = clip_norm, confidence
        self.optimizer = torch.optim.SGD(self.parameters, lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
        self.initial = {name: value.detach().clone() for name,value in model.named_parameters() if value.requires_grad}

    def reset(self):
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if name in self.initial:
                    parameter.copy_(self.initial[name])
        self.optimizer.state.clear()
        self.optimizer.zero_grad(set_to_none=True)
        self.alignment.reset()

    def adapt_batch(self, images):
        assert isinstance(images, list) and images, 'Pass only a list of BGR images'
        inputs = [make_input(image, self.cfg)[0] for image in images]
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        rows, predictions = [], []
        # FrozenBN changes arithmetic depending on x.requires_grad. Both passes
        # therefore enable gradients, but this first pass immediately detaches
        # its outputs and releases each graph without running backward.
        from detectron2.structures import Boxes, Instances
        with torch.enable_grad():
            for inp in inputs:
                gl, fg, logits, _, result = forward_features(self.model, [inp], predictions=True)
                rows.append({key: value.detach() for key,value in
                             self.alignment.features_by_key(gl,fg,logits,self.confidence).items()})
                instances = result[0]['instances']
                cpu_instances = Instances(instances.image_size)
                cpu_instances.pred_boxes = Boxes(instances.pred_boxes.tensor.detach().cpu())
                cpu_instances.scores = instances.scores.detach().cpu()
                cpu_instances.pred_classes = instances.pred_classes.detach().cpu()
                predictions.append(cpu_instances)
                del gl, fg, logits, result, instances
        with torch.no_grad():
            coefficients, means, counts, losses = self.alignment.prepare(rows)
        self.optimizer.zero_grad(set_to_none=True)
        # d[.5*(mu_t-mu_s)^T P (mu_t-mu_s)]/d(feature) = P*(mu_t-mu_s)/gamma.
        # Discrete proposal/class assignments are identical in both eval-mode passes.
        for inp, reference in zip(inputs, rows):
            gl, fg, logits, _, _ = forward_features(self.model, [inp])
            values = self.alignment.features_by_key(gl,fg,logits,self.confidence)
            assert values.keys() == reference.keys(), 'Non-deterministic class assignments'
            assert all(torch.allclose(value.detach(), reference[key], atol=2e-5, rtol=2e-5)
                       for key,value in values.items()), 'The two feature passes disagree'
            surrogate = sum((values[key]*coefficients[key]).sum() for key in values)
            surrogate.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.parameters)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.clip_norm)
        assert torch.isfinite(norm) and float(norm) > 0, 'No finite adaptation gradient'
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.alignment.target, self.alignment.counts = means, counts
        torch.cuda.synchronize()
        return predictions, dict(**losses, total_loss=sum(losses.values()),
            gradient_norm_before_clip=float(norm), images=len(images),
            optimizer_steps=1, prediction_timing='before_update',
            seconds=time.perf_counter()-started,
            peak_allocated_gpu_mib=round(torch.cuda.max_memory_allocated()/1024**2,1))
