from pathlib import Path
import json, hashlib, collections
HERE = Path(__file__).resolve().parent

def J(name):
    return json.loads((HERE / name).read_bytes())

def pair(folder, A, B):
    groups = {'rescued': [], 'lost': [], 'changed_trajectories': []}
    counts = {k: collections.Counter() for k in (A, B)}
    files = J(folder + '/bank.json')['maps']
    for n, g in files:
        r = J(folder + '/' + n + '.json')
        a, b = [r['results'][k] for k in (A, B)]
        win = [q['outcome'] == 'SUCCESS' for q in (a, b)]
        if win == [False, True]:
            groups['rescued'].append(n)
        if win == [True, False]:
            groups['lost'].append(n)
        if a['actions'] != b['actions']:
            groups['changed_trajectories'].append(n)
        for k, t in ((A, a), (B, b)):
            counts[k].update({'success': t['outcome'] == 'SUCCESS', 'both': t['both'], 'first': t['first'] is not None, 'changes': len(t['changes']), 'actions': len(t['actions'])})
    return {'cases': len(files), 'policies': [A, B], 'summary': {k: dict(v) for k, v in counts.items()}, **groups}

def exported(name):
    summary = J(name + '/summary.json')
    rows = J(name + '/examples.json')
    summary['unique_full_grid_hashes'] = len({e['sha256'] for row in rows for e in row['examples']})
    return summary

def main():
    f = J('final-freeze.json')
    winner = f['candidate']
    stages = ['initial96', 'fitted96', 'sequence-primary100', 'sequence-primary-next100', 'reserved80', 'sequence-select100', 'dev-final', 'loop48']
    results = {k: J(k + '/summary.json') for k in stages}
    abl = {b: pair('reserved80', a, b) for a, b in [('probeBase', 'probeRisk'), ('probeBase', 'probeAdapt'), ('probePlan', 'probePlanRisk'), ('probePlan', 'probePlanAdapt')]}
    loop = {b: pair('loop48', a, b) for a, b in [('familyPlan', 'loopPlan'), ('probePlanRisk', 'loopProbeRisk')]}
    choices = J('selection-for-sequence.json')
    res = {'candidate': winner, 'selected_api': J('selected-api.json'), 'rebuild': J('rebuild-audit.json'), 'freeze': f, 'primary_seal': hashlib.sha256((HERE / 'freeze-joint/seal.json').read_bytes()).hexdigest(), 'primary': {k: pair(k, 'control', 'jointPlan') for k in ['fitted96', 'sequence-primary100', 'sequence-primary-next100', 'sequence-select100', 'dev-final']}, 'final_dev': pair('dev-final', 'control', winner), 'physical_summaries': results, 'probe_pairwise': abl, 'fixed_loops_pairwise': loop, 'frozen_secondary_choice': choices, 'partial_terminal': {k: v for k, v in J('terminal-partial.json').items() if k != 'maps'}, 'predecessor_geometry_crossings': {k: {'overlap': v['overlap'], 'strata': v['strata']} for k, v in J('ancestry.json')['stages'].items()}, 'simulation_checks': J('replay-audit.json')['total'], 'policy_api': {k: v for k, v in J('api-audit.json').items() if k != 'cases'}, 'teacher_checked': {k: v for k, v in J('teacher-audit.json').items() if k != 'cases'}, 'banks': J('banks-checked.json'), 'head': J('head.json'), 'specific_head': J('station.json'), 'station_stock': J('station-stock-ablation.json'), 'static_directed_proposals': J('static320/summary.json'), 'stock_conditioned': J('stock240/summary.json'), 'family_prior': J('family240/summary.json'), 'examples': {k: exported(k) for k in ['posterior-examples', 'family-examples', 'loop-examples']}, 'family_audit': J('families-audit.json'), 'loop_audit': J('loop-audit.json'), 'risk': J('probe240/summary.json')}
    (HERE / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf8')
    print('result', winner, res['final_dev']['summary'])
if __name__ == '__main__':
    main()


