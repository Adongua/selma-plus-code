"""Paired two-epoch CIFAR-10 MeZO stability experiment, one seed and four new arms."""
import argparse
import json
from pathlib import Path

from .g2_mezo import SEEDS, inputs, run_experiment


RATES = {'B': (1e-5, 1e-5), 'C': (1e-6, 3e-5), 'D': (1e-7, 3e-5), 'E': (1e-6, 1e-4)}
SEED = SEEDS[0]
SIGMA = 1e-4


def describe(arm, report, details=False):
    cfg = report['config']
    epoch = cfg['steps_per_epoch']
    rows = [row for row in report['runs'].get(str(SEED), []) if row['step'] <= 2*epoch]
    first = next((row['step'] for row in rows if row['failures']), None)
    print(f"{arm} | {report['status']} | 骨干 lr={cfg['lr']:g} 头 lr={cfg.get('head_lr', cfg['lr']):g}"
          f" | 已验证至 {rows[-1]['step'] if rows else '暂无'} | 首次记录越界 {first if first is not None else '未见'}")
    by_step = {row['step']: row for row in rows}
    if epoch in by_step and 2*epoch in by_step:
        acc1, acc2 = (by_step[i]['top1'] for i in (epoch, 2*epoch))
        print(f"  第一轮 {acc1:.2%} → 第二轮 {acc2:.2%} | 变化 {100*(acc2-acc1):+.2f} pp")
    for key in ('progress', 'error'):
        if key in report:
            print(key, report[key])
    for row in rows:
        step = row['step']
        if not details and step not in (0, 1200, 4800, epoch, 2*epoch, first, rows[-1]['step']):
            continue
        d = row['delta_l2']
        line = (f"  {step:5d} 步 | 查询 {row['queries']} | Top-1 {row['top1']:.2%} CE {row['loss']:.6f}"
                f" | 净位移 L2 骨干/头 {d['backbone']:.4f}/{d['head']:.4f}")
        if 'relative_l2' in row:
            rel = row['relative_l2']
            line += f" | 相对位移 {rel['backbone']:.3%}/{rel['head']:.3%}"
        if 'coefficient' in row:
            c = row['coefficient']
            line += (f" | 最近 {c['count']} 步 c 均值 {c['mean']:.4g} |c| 均值 {c['mean_abs']:.4g}"
                     f" 最大 {c['max_abs']:.4g} RMS {c['rms']:.4g}")
        print(line, '| 越界', row['failures'])
        if details and 'sites' in row:
            print('    验证各层 [min, max]', row['sites'])


def status(root, arms, reference, details):
    print(f'CIFAR-10 ZO-SFT | 种子 {SEED} | BS=4 | σ={SIGMA:g} | 2 轮')
    reports = {}
    for arm in arms:
        path = root/arm/'report.json'
        if path.exists():
            reports[arm] = json.loads(path.read_text())
    if reference and reference.exists():
        old = json.loads(reference.read_text())
        cfg = old['config']
        if (cfg['format'] == 'g2_mezo_v1' and cfg['lr'] == 3e-5 and cfg['sigma'] == SIGMA
                and cfg['batch_size'] == 4 and cfg['head_std'] == .001
                and cfg['steps_per_epoch'] == 10002 and not cfg['meta']['smoke']
                and any(r['step'] == 20004 for r in old['runs'].get(str(SEED), []))
                and all(cfg[key] == report['config'][key] for report in reports.values()
                        for key in ('meta', 'batch_size', 'head_std', 'steps_per_epoch'))):
            describe('A 旧报告，仅取前两轮', old, details)
        else:
            print('A 旧报告配置不匹配或未完成两轮，跳过')
    else:
        print('A 未找到旧报告，跳过')
    for arm in arms:
        if arm in reports:
            describe(arm, reports[arm], details)
        else:
            print(arm, 'pending')


def run(a):
    smoke = a.stage == 'mezo-group-smoke'
    root = a.output/('mezo-group-smoke-v1' if smoke else 'mezo-group-v1')
    if a.stage == 'mezo-group-status':
        status(root, a.arms, a.reference, a.details)
        return
    spec, base, data, common = inputs(a, smoke)
    target = 2 if smoke else 2*common['steps_per_epoch']
    for arm in a.arms:
        lr, head_lr = RATES[arm]
        cfg = dict(common, format='g2_mezo_group_v1', arm=arm, lr=lr, head_lr=head_lr,
                   sigma=SIGMA, eval_interval=1000)
        print(f'{arm} | 种子 {SEED} | 骨干 lr={lr:g} 头 lr={head_lr:g} | 目标 {target} 步')
        report = run_experiment(root/arm, spec, base, data, cfg, target, [SEED],
                                'smoke_only' if smoke else 'completed')
        describe(arm, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['mezo-group', 'mezo-group-status', 'mezo-group-smoke'])
    for key in ('student', 'archive', 'splits', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='read-only original A report.json')
    parser.add_argument('--arms', nargs='+', choices=list(RATES), default=list(RATES))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--eval-batch', type=int, default=16)
    parser.add_argument('--details', action='store_true', help='show every validation and layer range')
    args = parser.parse_args()
    if args.eval_batch < 1 or len(set(args.arms)) != len(args.arms):
        parser.error('expected positive eval batch size and distinct arms')
    run(args)
