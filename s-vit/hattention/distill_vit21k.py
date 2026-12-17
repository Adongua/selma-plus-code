"""Public CIFAR-10 distillation of a fixed-route hAttention ViT-B/16."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fot_transfer.calibrate import emit
from fot_transfer.data import balanced_subset, digest, make_splits
from fot_transfer.vit21k_probe import CHECKPOINT_SHA256, load_data, load_vit, transform
from training.model import PlainOps, forward
from .vit21k import (FORMAT, StudentOps, calibrate, classify, is_residual, load_student,
                     round_q17, validate)


def inputs(a):
    archive, split, _ = load_data(a.archive, a.splits, include_test=False)
    images, labels = archive['train']
    groups = make_splits(labels, 500, 500, 20261109)
    if any(split['indices'][k] != ids for k, ids in groups.items()):
        raise ValueError('expected the original CIFAR-10 public/val/party split')
    head = torch.load(a.head, map_location='cpu', weights_only=True)
    meta = dict(checkpoint_sha256=CHECKPOINT_SHA256, split_sha256=digest(a.splits),
                archive_sha256=archive['archive_sha256'], classes=split['classes'],
                backbone='ViT-B_16 imagenet21k', feature='final normalized CLS',
                resize='224 bilinear', mean=.5, std=.5)
    if head['format'] != 'cifar10_vit21k_head_v1' or any(head.get(k) != v for k, v in meta.items()):
        raise ValueError('incompatible teacher head, preprocessing or split')
    meta['head_sha256'] = digest(a.head)
    teacher = load_vit(a.checkpoint, a.device)
    teacher.head.load_state_dict({k: head[k] for k in ('weight', 'bias')})
    public = balanced_subset(groups['public'], labels, a.public_samples)
    val = balanced_subset(groups['val'], labels, a.val_samples)
    return teacher, images, torch.as_tensor(labels, dtype=torch.long), public, val, meta


def batch(images, ids, device):
    return torch.stack([transform(images[i]) for i in ids]).to(device)


def metrics(logits, labels):
    if not torch.isfinite(logits).all():
        raise ArithmeticError('nonfinite logits')
    return dict(samples=len(labels), top1=(logits.argmax(1) == labels).sum().item()/len(labels),
                loss=F.cross_entropy(logits, labels).item())


@torch.no_grad()
def teacher_outputs(teacher, images, ids, a):
    all_cls = []
    for start in range(0, len(ids), a.batch_size):
        x = batch(images, ids[start:start+a.batch_size], a.device)
        hidden, _ = teacher.transformer(x)
        all_cls.append(hidden[:, 0].contiguous().clone())
    cls = torch.cat(all_cls)
    return teacher.head(cls), cls


@torch.no_grad()
def evaluate(spec, params, images, labels, ids, a, snap_inputs=False):
    ops = StudentOps(params, audit=True)
    rows = []
    for start in range(0, len(ids), a.batch_size):
        x = batch(images, ids[start:start+a.batch_size], a.device)
        if snap_inputs:
            x = round_q17(x)
        logits, _ = classify(spec, ops, x)
        rows.append(logits)
    return metrics(torch.cat(rows).cpu(), labels[ids]), ops.report()


def objective(logits, cls, labels, teacher_logits, teacher_cls, temperature):
    ce = F.cross_entropy(logits, labels)
    kd = F.kl_div(F.log_softmax(logits/temperature, dim=-1),
                  F.softmax(teacher_logits/temperature, dim=-1),
                  reduction='batchmean') * temperature**2
    feature = F.mse_loss(cls, teacher_cls)
    return ce + kd + feature, (ce, kd, feature)


def write_report(root, report):
    tmp = root / 'report.json.tmp'
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    tmp.replace(root / 'report.json')


def save_student(root, spec, params, report, row):
    validate(spec, params)
    tmp = root / 'best.pt.tmp'
    torch.save(dict(format=FORMAT, spec=spec, params={k: v.detach().cpu() for k, v in params.items()},
                    source=report['source'], options=report['options'], selection=row), tmp)
    tmp.replace(root / 'best.pt')


def train(a, root, report, spec, params, images, labels, public, val, targets):
    scale = report['calibration']['residual_scale']
    for p in params.values():
        p.requires_grad_(True)
    groups = [dict(params=[p for k, p in params.items() if is_residual(k) == residual],
                   lr=a.lr * (scale if residual else 1.)) for residual in (False, True)]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.)
    batches = math.ceil(len(public)/a.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs*batches)
    rng = torch.Generator().manual_seed(a.seed)
    ops = StudentOps(params)
    y_all = labels[public].to(a.device)
    best = None
    for epoch in range(1, a.epochs+1):
        totals = torch.zeros(5, device=a.device)
        count = 0
        for step, order in enumerate(torch.randperm(len(public), generator=rng).split(a.batch_size), 1):
            x = batch(images, [public[j] for j in order.tolist()], a.device)
            optimizer.zero_grad(set_to_none=True)
            logits, cls = classify(spec, ops, x)
            loss, (ce, kd, mse) = objective(logits, cls, y_all[order], targets[0][order],
                                           targets[1][order], a.temperature)
            penalty = ops.range_penalty()
            loss = loss + penalty
            loss.backward()
            # Clip in the unscaled parameterization, then apply the chain rule
            # through the separate AdamW learning rates above.
            for p in groups[1]['params']:
                p.grad.mul_(scale)
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            count += len(order)
            totals += torch.stack([loss, ce, kd, mse, penalty]).detach() * len(order)
            if step == 1 or step % 50 == 0 or step == batches:
                emit('distill_progress', epoch=epoch, samples=count, total=len(public),
                     loss=float(totals[0]/count), lr=optimizer.param_groups[0]['lr'])
        result, audit = evaluate(spec, params, images, labels, val, a)
        train_metrics = dict(zip(('loss', 'ce', 'kl_T2', 'cls_mse', 'range_penalty'),
                                 (totals/count).tolist()))
        row = dict(epoch=epoch, training=train_metrics, validation=result,
                   validation_range_failures=audit['failures'])
        report['epochs'].append(row)
        # Prefer candidates that satisfy the validation ranges, then accuracy.
        key = (not audit['failures'], result['top1'], -result['loss'])
        if best is None or key > best:
            save_student(root, spec, params, report, row)
            best = key
            report['selected'] = row
        write_report(root, report)
        emit('epoch_complete', **row)


@torch.no_grad()
def audit_best(root, images, labels, public, val, a):
    spec, params = load_student(root / 'best.pt', a.device, torch.float32)
    audit = {}
    snapped = {k: round_q17(p) for k, p in params.items()}
    for name, ids in [('public', public), ('val', val)]:
        result, ranges = evaluate(spec, params, images, labels, ids, a)
        audit[name] = dict(metrics=result, **ranges)
        result, ranges = evaluate(spec, snapped, images, labels, ids, a, snap_inputs=True)
        audit[name + '_q17_inputs_weights'] = dict(metrics=result, **ranges)
        emit('audit_progress', split=name, fp32=audit[name]['metrics'], q17_inputs_weights=result,
             fp32_failures=audit[name]['failures'], q17_failures=ranges['failures'])
    failures = {k: v['failures'] for k, v in audit.items() if v['failures']}
    audit['failures'] = failures
    if not failures:
        # Reference replay through the unmodified range checks used by MPC experiments.
        x = batch(images, public[:1], a.device)
        logits, _ = classify(spec, StudentOps(params), x)
        reference = forward(spec, PlainOps(params), x, x.new_zeros(196, 768))
        torch.testing.assert_close(logits, reference)
        audit['shared_forward_max_error'] = float((logits-reference).abs().max())
    return audit


def run(a):
    root = Path(a.output)
    if root.exists():
        raise FileExistsError(f'choose a fresh output directory: {root}')
    torch.manual_seed(a.seed)
    teacher, images, labels, public, val, meta = inputs(a)
    root.mkdir(parents=True, mode=0o700)
    report = dict(status='running', source=meta, options=vars(a), epochs=[],
                  private_training_samples=0, official_test_read=False, mpc_validated=False,
                  selection='validation ranges first, then highest Top-1, then lowest CE')
    write_report(root, report)
    try:
        emit('calibration_started', samples=a.calibration_samples, rsa_cap=a.rsa_cap)
        inputs_cal = batch(images, public[:a.calibration_samples], a.device)
        spec, params, cal = calibrate(teacher, inputs_cal, a.rsa_cap, min(a.batch_size, 8))
        del inputs_cal
        report['calibration'] = cal
        emit('calibration_complete', heads=cal['heads'], residual_scale=cal['residual_scale'],
             teacher_logit_max_error=cal['teacher_logit_max_error'])
        teacher_logits, _ = teacher_outputs(teacher, images, val, a)
        report['teacher'] = metrics(teacher_logits.cpu(), labels[val])
        targets = teacher_outputs(teacher, images, public, a)
        del teacher, teacher_logits
        initial, audit = evaluate(spec, params, images, labels, val, a)
        report['initial'] = dict(validation=initial, **audit)
        emit('distill_started', teacher=report['teacher'], initial=initial, failures=audit['failures'])
        write_report(root, report)
        train(a, root, report, spec, params, images, labels, public, val, targets)
        del params, targets
        audit = audit_best(root, images, labels, public, val, a)
        report['audit'] = audit
        report['student_sha256'] = digest(root / 'best.pt')
        report['status'] = ('range_failure' if audit['failures'] else
                            'smoke_only' if min(len(public), len(val)) < 5000 else 'plaintext_checked')
        write_report(root, report)
        emit('distill_finished', status=report['status'], selected=report['selected'],
             failures=audit['failures'], report=str(root / 'report.json'))
        return report
    except Exception as exc:
        report.update(status='error', error=str(exc))
        write_report(root, report)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'splits', 'head', 'checkpoint', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--seed', type=int, default=20261109)
    p.add_argument('--public-samples', type=int, default=5000)
    p.add_argument('--val-samples', type=int, default=5000)
    p.add_argument('--calibration-samples', type=int, default=128)
    p.add_argument('--rsa-cap', type=int, default=6)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--temperature', type=float, default=2.)
    a = p.parse_args()
    if not (1 <= a.calibration_samples <= a.public_samples <= 5000 and
            1 <= a.val_samples <= 5000 and 0 <= a.rsa_cap <= 12 and
            a.batch_size > 0 and a.epochs > 0 and 0 < a.lr < math.inf and
            0 < a.temperature < math.inf):
        p.error('invalid split, batch size, epoch count, RSA budget or distillation parameters')
    if run(a)['status'] == 'range_failure':
        raise SystemExit('Student saved for diagnosis only. Inspect the failed ranges in report.json.')


if __name__ == '__main__':
    main()
