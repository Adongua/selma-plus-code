"""Build matched Tiny-ImageNet BS=4 online cost tables from completed runs."""
import argparse
import json
from pathlib import Path

from .g2_mpc import CONFIG, OWNER, SEED, average

METHODS = {'sft': 'SFT', 'pt': 'Prompt Tuning', 'full-tiny-imagenet': 'FoT',
           'full-ttp-tiny-imagenet': 'FoT+TTP'}
STAGES = ('Forward', 'Backward', 'Optimizer', 'Total')


def read_row(key, r, first=False):
    spec = r['spec']
    if (r['dataset'] != 'tiny-imagenet' or r['batch_size'] != 4 or r['owner'] != OWNER
            or r['seed'] != SEED or r['lr'] != CONFIG.lr or r['epsilon'] != CONFIG.epsilon
            or spec['classes'] != 200 or spec['dim'] != 768 or spec['patches'] != 196
            or spec['image_shape'] != [3, 224, 224] or spec['fixture'] or r['device'] != 'cuda'):
        raise ValueError(f'{key}: incompatible experiment')
    if key in ('sft', 'pt'):
        count = 85952456 if key == 'sft' else 196*768
        if (r['method'] != key or r['warmup'] or len(r['steps']) != 1 or spec['layers'] != 12
                or spec['heads'] != 12 or r['trainable_parameters'] != count):
            raise ValueError(f'{key}: expected one unaveraged baseline step')
        step = r['steps'][0]
        return [step[k] for k in ('forward', 'backward', 'optimizer', 'total')]
    if (r['mode'] != 'full' or not r['secure_backbone'] or not r['public_fixed_batch']
            or r.get('trusted_head', False) != ('ttp' in key) or len(spec['blocks']) != 12
            or len(r['steps']) != 6 or r['warmup'] != 1 or r['encode_batch'] != 4):
        raise ValueError(f'{key}: expected full BS=4 run, six updates and one warmup')
    step = r['steps'][0] if first else average(r['steps'][1:])
    backbone = r['setup']['backbone_and_input']
    def plus_backbone(stage):
        return {k: stage[k] + backbone[k] for k in ('online_est_s', 'online_est_bytes')}
    return [plus_backbone(step['forward']), step['head_gradient'], step['optimizer'],
            plus_backbone(step['total'])]


def values(row):
    if row is None:
        return ['--'] * 8
    return [v for s in row for v in (f"{s['online_est_s']:.3f}", f"{s['online_est_bytes']/1e9:.6f}")]


def render(rows, methods=METHODS):
    md = ['| Method | ' + ' | '.join(f'{s} (s) | {s} (GB)' for s in STAGES) + ' |',
          '| --- |' + ' ---: |'*8]
    tex = [r'\begin{tabular}{l*{8}{r}}', r'\toprule',
           ' & ' + ' & '.join(r'\multicolumn{2}{c}{'+s+'}' for s in STAGES) + r' \\',
           r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
           'Method' + ' & Time (s) & Comm. (GB)'*4 + r' \\', r'\midrule']
    for key, label in methods.items():
        cells = [label]+values(rows.get(key))
        md.append('| ' + ' | '.join(cells) + ' |')
        tex.append(' & '.join(cells) + r' \\')
    return '\n'.join(md), '\n'.join(tex+[r'\bottomrule', r'\end{tabular}'])


def collect(root):
    reports, status, comparison = {}, [], {}
    for key in METHODS:
        path = root/key/'report.json'
        if not path.exists():
            status.append(f'{key}: pending')
            continue
        r = json.loads(path.read_text())
        status.append(f"{key}: {r['status']}")
        for stage, costs in r.get('measured', {}).items():
            if stage != 'total':
                status.append(f"  {stage}: {costs['online_est_s']:.3f} s, {costs['online_est_bytes']/1e9:.6f} GB")
        if r['status'] != 'completed':
            continue
        meta = r['source']
        fields = dict(indices=meta['public_indices'], split=meta['split_sha256'], provider=r['provider'])
        if key.startswith('full'):
            fields.update(student=meta['student_sha256'], betas=r['betas'], head_bits=r['head_bits'],
                          feature_bits=r['feature_bits'], ranges=r['backbone_range_checks'])
            if r.get('trusted_head'):
                op = r['mean_step']['optimizer']
                status.append(f"TTP payloads included: {op['ttp_upload_bytes']/1e6:.6f} MB up, "
                              f"{op['ttp_download_bytes']/1e6:.6f} MB down per step")
        else:
            fields.update(bits=r['precision_bits'])
            status.append(f"  {r['trainable_parameters']} parameters, Adam chunk limit {r['adam_chunk']}")
        for name, value in fields.items():
            if comparison.setdefault(name, value) != value:
                raise ValueError(f'{key}: mismatched {name}')
        if r.get('numerical_failures'):
            status.append(f"WARNING {key}: {len(r['numerical_failures'])} Adam range check failures, costs only")
        reports[key] = r
    note = ('ViT-B/16 · Tiny-ImageNet · BS=4. Inline online estimates, GB = 10^9 bytes. '
            'SFT/PT use one step each, no warmup, cost only. FoT denotes the frozen G2 '
            'backbone and exact classifier gradient. Backward includes the head gradient. '
            'Forward includes one secure backbone pass per uncached batch. Model sharing excluded. '
            'Totals use rank-wise step totals. FoT+TTP discloses classifier gradients to a local '
            'trusted process and counts both IPC payloads. Missing results are marked --.')
    lines = [note, '', *status]
    for first, name in [(False, 'table'), (True, 'first-step')]:
        rows = {k: read_row(k, r, first) for k, r in reports.items()}
        title = ('First update for all methods' if first else
                 'FoT rows use one backbone pass plus mean head costs over updates 2-6')
        md, tex = render(rows)
        lines.extend(['', '## '+title, '', md])
        if reports:
            (root/(name+'.tex')).write_text('% '+note+'\n% '+title+'\n% '+' | '.join(status)+'\n'+tex+'\n')
    text = '\n'.join(lines)+'\n'
    if reports:
        (root/'table.md').write_text(text)
    return text


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(collect(parser.parse_args().root))
