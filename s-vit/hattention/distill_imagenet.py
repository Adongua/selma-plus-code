"""Public ImageNet-1K transfer head, layer search, fixed student KD and numerical audit."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fot_transfer.calibrate import emit
from fot_transfer.data import digest
from fot_transfer.vit21k_probe import CHECKPOINT_SHA256, load_vit
from .distill_vit21k import metrics, objective
from .imagenet_data import Images, PREPROCESS, SEED, SIZES, read_split, subset, write_json
from .imagenet_features import TAPS, feature_objective
from .imagenet_search import SearchOps, costs
from .vit21k import (IMAGENET_FORMAT, StudentOps, calibrate, classify, is_residual, load_student,
                     round_q17, validate)


def save(path, obj):
    tmp = path.with_suffix('.pt.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def batches(a, rows, shuffle=None, size=None):
    generator = None if shuffle is None else torch.Generator().manual_seed(shuffle)
    return torch.utils.data.DataLoader(
        Images(Path(a.root), rows), batch_size=size or a.batch_size, num_workers=a.workers,
        shuffle=shuffle is not None, generator=generator, pin_memory=a.device == 'cuda')


def progress(tag, count, total, *, batch_size, **kw):
    if count == total or count % 4096 < batch_size:
        emit(tag, samples=count, total=total, **kw)


@torch.no_grad()
def features(a, teacher, rows, name):
    result = torch.empty(len(rows), 768)
    labels = torch.empty(len(rows), dtype=torch.long)
    count = 0
    for x, y, idx in batches(a, rows, size=a.feature_batch):
        hidden, _ = teacher.transformer(x.to(a.device))
        result[idx] = hidden[:, 0].cpu()
        labels[idx] = y
        count += len(idx)
        progress('teacher_features', count, len(rows), batch_size=len(idx), split=name)
    if not torch.isfinite(result).all():
        raise ArithmeticError('nonfinite teacher CLS')
    return result, labels


def prepare_teacher(a, out, source, public, val):
    path = out/'teacher.pt'
    if path.exists():
        checked(path, source)
        return
    torch.manual_seed(SEED)
    teacher = load_vit(a.checkpoint, a.device, num_classes=1000)
    cache = out/'features.pt'
    if cache.exists():
        obj = checked(cache, source)
        train_x, train_y = obj['public']
        val_x, val_y = obj['val']
    else:
        train_x, train_y = features(a, teacher, public, 'public')
        val_x, val_y = features(a, teacher, val, 'val')
        save(cache, dict(source=source, public=(train_x, train_y), val=(val_x, val_y)))
    head = teacher.head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.head_lr, weight_decay=0.)
    rng = torch.Generator().manual_seed(SEED)
    rows, best = [], None
    for epoch in range(1, a.head_epochs+1):
        head.train()
        for idx in torch.randperm(len(public), generator=rng).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(train_x[idx].to(a.device)), train_y[idx].to(a.device))
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = torch.cat([head(x.to(a.device)).cpu() for x in val_x.split(512)])
            row = dict(epoch=epoch, **metrics(logits, val_y))
            rows.append(row)
            if best is None or row['loss'] < best['loss']:
                best = row
                weights = {k: p.detach().cpu().clone() for k, p in head.state_dict().items()}
            emit('public_head_epoch', **row)
    write_json(out/'teacher.json', dict(source=source, selected=best, epochs=rows))
    save(path, dict(source=source, weights=weights, metrics=best, features_sha256=digest(cache)))


def checked(path, source):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if obj['source'] != source:
        raise ValueError(f'incompatible inputs or run settings for {path}')
    return obj


def targets(a, source, public):
    out = Path(a.output)
    probe_source = {k: v for k, v in source.items() if k != 'comparison'}
    head = checked(out/'teacher.pt', probe_source)
    weights = {k: v.to(a.device) for k, v in head['weights'].items()}
    if a.mode == 'feature':
        return None, weights, head['metrics']
    if digest(out/'features.pt') != head['features_sha256']:
        raise ValueError('public teacher cache changed')
    x, y = checked(out/'features.pt', probe_source)['public']
    if not torch.equal(y, torch.tensor([row[1] for row in public])) or x.shape != (len(public), 768):
        raise ValueError('cached targets do not match public data')
    return x, weights, head['metrics']


@torch.no_grad()
def evaluate(a, spec, params, rows, *, q17=False, reference=None):
    ops = StudentOps(params, audit=True)
    count, correct, ce = 0, 0, 0.
    if reference is not None:
        ref_spec, ref_params = reference
        ref_ops = StudentOps(ref_params)
        ref_correct = changed = elements = 0
        ref_ce = sum_abs = max_abs = 0.
    for x, y, _ in batches(a, rows):
        x, y = x.to(a.device), y.to(a.device)
        if q17:
            x = round_q17(x)
        logits, _ = classify(spec, ops, x)
        if reference is not None:
            original, _ = classify(ref_spec, ref_ops, x)
            delta = (logits - original).abs()
            if not torch.isfinite(delta).all():
                raise ArithmeticError('nonfinite reference comparison')
            ref_correct += (original.argmax(1) == y).sum().item()
            ref_ce += F.cross_entropy(original, y, reduction='sum').item()
            changed += (logits.argmax(1) != original.argmax(1)).sum().item()
            elements += delta.numel()
            sum_abs += delta.sum().item()
            max_abs = max(max_abs, delta.amax().item())
        correct += (logits.argmax(1) == y).sum().item()
        ce += F.cross_entropy(logits, y, reduction='sum').item()
        count += len(y)
        progress('evaluation', count, len(rows), batch_size=len(y), q17_inputs_weights=q17)
    result = dict(samples=count, top1=correct/count, loss=ce/count, **ops.report())
    if reference is not None:
        result['vs_original'] = dict(original_top1=ref_correct/count, original_ce=ref_ce/count,
                                     top1_delta_pp=100*(correct-ref_correct)/count,
                                     changed_predictions=changed, max_abs_logit_error=max_abs,
                                     mean_abs_logit_error=sum_abs/elements)
    return result


def artifact(spec, params, source, **meta):
    validate(spec, params)
    return dict(format=IMAGENET_FORMAT, source=source, spec=spec,
                params={k: p.detach().cpu() for k, p in params.items()}, **meta)


def trainable_parameters(params, freeze_head):
    trainable = {}
    for k, p in params.items():
        p.requires_grad_(not (freeze_head and k.startswith('head.')))
        if p.requires_grad:
            trainable[k] = p
    return trainable


def check_probe(params, head):
    for k, expected in head.items():
        if not torch.equal(params['head.'+k], expected):
            raise ValueError('student does not contain the shared frozen probe')


def optimize(a, out, source, public, val, spec, params, cal, ops, stage, supervision, head, teacher_metrics):
    searching = stage == 'search'
    n = min(a.search_samples, len(public)) if searching else len(public)
    epochs = a.search_epochs if searching else a.epochs
    scale = cal['residual_scale']
    trainable = trainable_parameters(params, a.mode != 'original')
    groups = [dict(params=[p for k, p in trainable.items() if is_residual(k) == scaled],
                   lr=a.lr * (scale if scaled else 1.)) for scaled in (False, True)]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs*math.ceil(n/a.batch_size))
    if searching:
        gate_opt = torch.optim.Adam(ops.gates.parameters(), lr=a.gate_lr)
    resume = out/(stage+'-last.pt')
    if resume.exists():
        state = checked(resume, source)
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(state['params'][k])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if searching:
            ops.gates.load_state_dict(state['gates'])
            gate_opt.load_state_dict(state['gate_opt'])
        report = state['report']
        del state
    else:
        report = dict(source=source, stage=stage, status='running', epochs=[], calibration=cal,
                      teacher=teacher_metrics, mpc_validated=False,
                      private_samples_used=0, official_val_read=False)
        if not searching:
            before = evaluate(a, spec, params, val)
            report['initial'] = before
            emit('fixed_initial', top1=before['top1'], ce=before['loss'], failures=before['failures'])
    if a.mode != 'original':
        check_probe(params, head)
    names = ('ce', 'kd', 'cls_mse')
    if a.mode == 'feature':
        names = tuple(f'tokens_{i}_mse' for i in TAPS) + ('cls_mse',)
    fields = ('loss', *names, 'range_penalty')
    report_file = out/(stage+'.json')
    write_json(report_file, report)
    for epoch in range(len(report['epochs'])+1, epochs+1):
        count = 0
        total = torch.zeros(len(fields), device=a.device)
        for step, (x, y, idx) in enumerate(batches(a, public[:n], shuffle=SEED+epoch), 1):
            optimizer.zero_grad(set_to_none=True)
            if searching:
                gate_opt.zero_grad(set_to_none=True)
            x = x.to(a.device)
            if a.mode == 'feature':
                task, parts = feature_objective(supervision, spec, ops, x)
            else:
                cls_target = supervision[idx].to(a.device)
                target = F.linear(cls_target, head['weight'], head['bias'])
                logits, cls = classify(spec, ops, x)
                task, parts = objective(logits, cls, y.to(a.device), target, cls_target, 2.)
            penalty = ops.range_penalty()
            loss = task + penalty
            if searching:
                loss = loss + ops.regularizer(a.lasso)
            loss.backward()
            for p in groups[1]['params']:
                p.grad.mul_(scale)
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if searching:
                torch.nn.utils.clip_grad_norm_(ops.gates.parameters(), 1., error_if_nonfinite=True)
                gate_opt.step()
                with torch.no_grad():
                    for gate in ops.gates:
                        gate.lsa_alpha.clamp_(0, 1)
            count += len(x)
            total += torch.stack([loss, *parts, penalty]).detach() * len(x)
            if step == 1 or step % 100 == 0 or count == n:
                emit('train_progress', stage=stage, epoch=epoch, step=step, samples=count, total=n,
                     **dict(zip(fields, (total/count).tolist())))
        if a.mode != 'original':
            check_probe(params, head)
        row = dict(epoch=epoch, samples=count, train=dict(zip(fields, (total/count).tolist())))
        if searching:
            row['alpha'] = [float(g.lsa_alpha) for g in ops.gates]
        else:
            result = evaluate(a, spec, params, val)
            row['validation'] = {k: v for k, v in result.items() if k != 'sites'}
            def score(r):
                v = r['validation']
                return not v['failures'], v['top1'], -v['loss']
            if 'selected' not in report or score(row) > score(report['selected']):
                report['selected'] = row
                save(out/'best.pt', artifact(spec, params, source, epoch=epoch))
        report['epochs'].append(row)
        state = dict(source=source, params=params, report=report,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        if searching:
            state.update(gates=ops.gates.state_dict(), gate_opt=gate_opt.state_dict())
        save(resume, state)
        write_json(report_file, report)
        emit('epoch_complete', stage=stage, **row)
    if searching:
        fixed, selection = ops.export()
        report['selection'] = selection
        save(out/'fixed.pt', artifact(fixed, params, source, calibration=cal, selection=selection))
        emit('routes_selected', costs=selection['costs'], paths=selection['head_types'])
    report['status'] = 'completed'
    write_json(report_file, report)


def search(a, out, source, public, val):
    if (out/'fixed.pt').exists():
        checked(out/'fixed.pt', source)
        return
    budget = costs(a.cost_table, a.budget_seconds, a.lsa_budget)
    cache, head, teacher_metrics = targets(a, source, public)
    teacher = load_vit(a.checkpoint, a.device, num_classes=1000)
    teacher.head.load_state_dict(head)
    data = Images(Path(a.root), public)
    x = torch.stack([data[i][0] for i in range(min(len(public), a.calibration_samples))])
    fits = []
    spec, params, cal = calibrate(teacher, x.to(a.device), a.rsa_cap, min(a.batch_size, 8), layer_fits=fits)
    if a.mode == 'feature':
        cache = teacher.transformer
    del teacher, x
    emit('calibration', teacher_logit_error=cal['teacher_logit_max_error'],
         residual_scale=cal['residual_scale'], initial_head_choices=cal['heads'])
    ops = SearchOps(params, spec, fits, budget)
    optimize(a, out, source, public, val, spec, params, cal, ops, 'search', cache, head, teacher_metrics)


def distill(a, out, source, public, val):
    cache, head, teacher_metrics = targets(a, source, public)
    if a.mode == 'feature':
        cache = load_vit(a.checkpoint, a.device, num_classes=1000).transformer
    fixed = checked(out/'fixed.pt', source)
    spec = fixed['spec']
    validate(spec, fixed['params'])
    params = {k: p.to(a.device) for k, p in fixed['params'].items()}
    optimize(a, out, source, public, val, spec, params, fixed['calibration'],
             StudentOps(params), 'distill', cache, head, teacher_metrics)


@torch.no_grad()
def audit(a, out, source, public, val, *, reference=None):
    path = out/'best.pt'
    selected = checked(path, source)['epoch']
    spec, params = load_student(path, a.device, torch.float32)
    records = {}
    for snap in (False, True):
        if snap:
            params = {k: round_q17(p) for k, p in params.items()}
            if reference is not None:
                reference = reference[0], {k: round_q17(p) for k, p in reference[1].items()}
        for k, rows in [('public', public), ('val', val)]:
            tag = k + ('_q17_inputs_weights' if snap else '')
            records[tag] = evaluate(a, spec, params, rows, q17=snap, reference=reference)
            emit('audit_split', split=tag, **{k: v for k, v in records[tag].items() if k != 'sites'})
    failures = {k: v['failures'] for k, v in records.items() if v['failures']}
    records['failures'] = failures
    status = 'range_failure' if failures else 'smoke_only' if a.smoke else 'plaintext_checked'
    result = dict(status=status, source=source, audit=records, selected_epoch=selected,
                  student_sha256=digest(path), mpc_validated=False, official_val_read=False)
    write_json(out/'report.json', result)
    emit('completed', status=status, epoch=selected, report=str(out/'report.json'))
    if failures:
        raise SystemExit('Range audit failed. Do not use this student for MPC.')


def ensure_output(out, source):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'source.json').exists():
        if json.loads((out/'source.json').read_text()) != source:
            raise ValueError('different run configuration; choose a fresh output root')
    else:
        if any(out.iterdir()):
            raise FileExistsError('nonempty output directory without source.json')
        write_json(out/'source.json', source)


def run(a):
    manifest, out = Path(a.manifest), Path(a.output)
    public, val = [read_split(manifest, k) for k in ('public', 'val')]
    if {p for p, _ in public}.intersection(p for p, _ in val):
        raise ValueError('overlapping public and validation images')
    public = subset(public, 64 if a.smoke else len(public))
    val = subset(val, 32 if a.smoke else len(val))
    selection = val[:5000]
    settings = {k: v for k, v in vars(a).items()
                if k not in ('stage', 'output', 'root', 'workers', 'manifest', 'checkpoint', 'cost_table', 'mode')}
    source = dict(dataset='ImageNet-1K', split_sha256=digest(manifest/'manifest.json'),
                  checkpoint_sha256=CHECKPOINT_SHA256, preprocessing=PREPROCESS, settings=settings,
                  cost_sha256=digest(a.cost_table) if a.cost_table else None,
                  public=len(public), validation=len(val), selection=len(selection))
    ensure_output(out, source)
    if a.stage in ('teacher', 'all'):
        emit('stage', name='teacher', public=len(public), selection=len(selection), smoke=a.smoke)
        prepare_teacher(a, out, source, public, selection)
        if a.stage == 'teacher':
            return
    if a.mode != 'original':
        # The original linear probe is shared. Keep student artifacts separate.
        checked(out/'teacher.pt', source)
        source['comparison'] = dict(mode=a.mode, frozen_head=True, probe_sha256=digest(out/'teacher.pt'),
                                    taps=list(TAPS) if a.mode == 'feature' else [])
        out = out.with_name(out.name+'-'+a.mode)
        ensure_output(out, source)
    for name, stage in [('search', search), ('distill', distill), ('audit', audit)]:
        if a.stage not in (name, 'all'):
            continue
        emit('stage', name=name, public=len(public), selection=len(selection), smoke=a.smoke, mode=a.mode)
        stage(a, out, source, public, val if name == 'audit' else selection)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['teacher', 'search', 'distill', 'audit', 'all'])
    for k in ('root', 'manifest', 'output', 'checkpoint'):
        ap.add_argument('--'+k, required=True)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--mode', choices=['original', 'supervised', 'feature'], default='original')
    ap.add_argument('--cost-table')
    ap.add_argument('--budget-seconds', type=float)
    ap.add_argument('--lsa-budget', type=int, default=48)
    ap.add_argument('--rsa-cap', type=int, default=6)
    ap.add_argument('--calibration-samples', type=int, default=128)
    ap.add_argument('--search-samples', type=int, default=230610)
    ap.add_argument('--search-epochs', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--head-epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--head-lr', type=float, default=.003)
    ap.add_argument('--gate-lr', type=float, default=.001)
    ap.add_argument('--lasso', type=float, default=.001)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--feature-batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.smoke:
        a.head_epochs = a.epochs = a.search_epochs = 1
    if (not all(0 < x < math.inf for x in (a.lr, a.head_lr, a.gate_lr)) or
            not 0 <= a.lasso < math.inf or not 1 <= a.rsa_cap < 12 or not 1 <= a.calibration_samples <= 256
            or a.workers < 0 or not 1 <= a.search_samples <= SIZES['public']
            or min(a.batch_size, a.feature_batch, a.epochs, a.search_epochs, a.head_epochs) < 1):
        ap.error('invalid learning rate, sample count, batch size, epoch count or search configuration')
    run(a)


if __name__ == '__main__':
    main()
