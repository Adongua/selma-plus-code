"""Compare the paired students on identical selection and audit images."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def summarize(base):
    teacher = read(base/'teacher.json')
    if not teacher or not (base/'teacher.pt').exists():
        print('Shared teacher probe not ready:', base)
        return
    probe_hash = hashlib.sha256((base/'teacher.pt').read_bytes()).hexdigest()
    selected = teacher['selected']
    print('Teacher | selection', selected)
    rows = {}
    for mode in ('supervised', 'feature'):
        root = base.with_name(base.name+'-'+mode)
        source = read(root/'source.json')
        if not source:
            print(mode, 'not started')
            continue
        settings = source.copy()
        comparison = settings.pop('comparison')
        if (settings != teacher['source'] or comparison['mode'] != mode
                or not comparison['frozen_head'] or comparison['probe_sha256'] != probe_hash):
            raise ValueError(f'{mode}: incompatible shared head or experiment settings')
        for stage in ('search', 'distill'):
            record = read(root/(stage+'.json'))
            if not record:
                continue
            if record['source'] != source:
                raise ValueError(f'{mode}: incompatible {stage} report')
            print(mode, stage, record['status'], 'epochs', len(record['epochs']))
            if record['epochs']:
                print('last train', record['epochs'][-1]['train'])
            if stage == 'search' and 'selection' in record:
                print('structure', record['selection']['costs'])
            if stage == 'distill' and 'selected' in record:
                best = record['selected']
                val = best['validation']
                if val['samples'] != selected['samples']:
                    raise ValueError('selection sample counts differ')
                print(f"selected epoch {best['epoch']} | selection {val['samples']} | "
                      f"Top-1 {val['top1']:.2%} | CE {val['loss']:.6f} | "
                      f"vs teacher {(val['top1']-selected['top1'])*100:+.2f} pp")
        report = read(root/'report.json')
        if not report:
            continue
        if report['source'] != source:
            raise ValueError(f'{mode}: incompatible audit')
        print(mode, report['status'], 'failures', report['audit']['failures'])
        for key in ('val', 'val_q17_inputs_weights'):
            row = report['audit'][key]
            if row['samples'] != source['validation']:
                raise ValueError('incomplete validation audit')
            print(f"{key} {row['samples']} | Top-1 {row['top1']:.2%} | CE {row['loss']:.6f}")
        if report['status'] == 'plaintext_checked' and not report['audit']['failures']:
            rows[mode] = report['audit']['val']
    if len(rows) == 2:
        f, s = rows['feature'], rows['supervised']
        print(f"Internal validation feature - supervised | Top-1 {(f['top1']-s['top1'])*100:+.2f} pp "
              f"| CE {f['loss']-s['loss']:+.6f}")


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
