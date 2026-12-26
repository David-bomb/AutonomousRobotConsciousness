from pathlib import Path
import json, hashlib, os
HERE = Path(__file__).resolve().parent
D = Path(os.environ.get('DIPLOM_ROOT', 'C:/Users/David/University/Diplom'))
source = D / 'results/RL90-2steps/transfer/first-choice/path-head-training-names.json'
source = source if source.is_file() else HERE / 'source-banks/path-head-training-names.json'
names = set(json.loads(source.read_bytes()))
assert len(names) == 716
with (D / 'results/E-0016/sequence/train.jsonl').open(encoding='utf8') as stream:
    by = {r['name']: r['geometry'] for r in map(json.loads, stream)}
head = {by[n] for n in names}
assert len(head) == 716
stages = {}
totals = {}
for stage in ('sequence-primary100', 'sequence-primary-next100', 'sequence-select100'):
    folder = HERE / stage
    if not (folder / 'summary.json').exists():
        continue
    rlist = json.loads((folder / 'bank.json').read_bytes())['maps']
    bygroup = {False: [], True: []}
    over = []
    for n, g in rlist:
        assert by[n] == g and (n in names) == (g in head)
        r = json.loads((folder / (n + '.json')).read_bytes())['results']
        b = r['control']['outcome'] == 'SUCCESS'
        c = r['jointPlan']['outcome'] == 'SUCCESS'
        bygroup[g in head].append([n, g, b, c])
        if g in head:
            over.append([n, g])
    p = {}
    for k, rows in bygroup.items():
        p['in_path_head' if k else 'outside_path_head'] = {'maps': len(rows), 'baseline': sum((b for _, _, b, c in rows)), 'jointPlan': sum((c for _, _, b, c in rows)), 'rescued': [n for n, _, b, c in rows if c and (not b)], 'lost': [n for n, _, b, c in rows if b and (not c)]}
    stages[stage] = {'overlap': len(over), 'names_and_geometry': over, 'strata': p}
report = {'path_head_names_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'path_head_sorted_geometry_sha256': hashlib.sha256('\n'.join(sorted(head)).encode()).hexdigest(), 'upstream_count': len(head), 'stages': stages}
(HERE / 'ancestry.json').write_text(json.dumps(report, indent=2), encoding='utf8')
print({k: v['strata'] for k, v in stages.items()})
