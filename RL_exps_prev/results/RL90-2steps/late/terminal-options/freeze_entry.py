"""Freeze the single selected policy and all factors that affect its normal entry."""
import argparse,json
from datetime import datetime,timezone
from hashlib import sha256
from banks import HERE,SUITE,save
from trials import configuration

def digest(p):return sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('policy');p.add_argument('evidence',nargs='+');a=p.parse_args()
    assert not (HERE/'freeze.json').exists() and not any((HERE/n).exists() for n in ('held-first.jsonl','held-second.jsonl'))
    cfg=configuration(a.policy);assets=['terminal_entry.py','public_runtime.py','route_policy.py','terminal_routes.dll']
    kind=cfg.get('type') if isinstance(cfg,dict) else None
    if kind:assets+=['front.py','frontiers.dll']
    if kind in ('learned','risk','guard','proof','look','effect'):assets+=['option_actor.py','teacher-head.pt']
    if kind=='learned' and cfg['kind']=='terminal':assets+=['term_value.py','terminal-value.pt']
    if kind in ('risk','guard','proof','look','effect') or kind=='learned' and cfg['kind']=='hybrid':assets+=['hybrid-head.pt']
    if kind=='conditional':assets+=['conditional.py','conditional.dll']
    if kind=='guard':assets+=['route_guard.py']
    if kind=='risk':assets+=['risk_gate.py','risk-head.pt']
    if kind in ('proof','look'):assets+=['certified.py','proof.dll']
    if kind=='look':assets+=['visible_rollout.py']
    if kind=='safe':assets+=['safe_route.py']
    if kind=='frontier':assets+=['frontier_option.py']
    if kind=='effect':assets+=['effect_gate.py','route_guard.py']
    seal=dict(policy=a.policy,config=cfg,frozen_utc=datetime.now(timezone.utc).isoformat(),parent=digest(SUITE/'wave9/seal.json'),
        reward='physical SUCCESS only',runtime={s:digest(HERE/s) for s in sorted(assets)},training_basis={n:digest(HERE/n) for n in sorted(a.evidence)},
        held_banks={k:digest(HERE/(k+'-train.jsonl')) for k in ('first','second')},entry='terminal_entry.load(selection_bytes).scores(view)')
    save(HERE/'freeze.json',seal);h=digest(HERE/'freeze.json');save(HERE/'selection.json',dict(policy=a.policy,freeze=h));print('freeze',a.policy,h,flush=True)

if __name__=='__main__':main()
