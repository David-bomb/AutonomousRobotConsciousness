"""Trace a lost training finish to the first deviation and the later irreversible action."""
import json
from collections import Counter

import torch

from clone_wave4 import HERE, MOVES, env_for
from global_atlas import parent, ROOT
from late_opportunities import prefix, first_loss, teacher
from maze.grid import destination


def describe(env, pair, own, chosen, oracle):
    v=env.view
    costs=oracle.scores(env);f=env._lengths["F"]
    def movement(a):
        q=destination(env.level.grid,v.position,MOVES[a]) or v.position
        return dict(action=int(a),down=bool(f[q]<v.fuel_distance),physically_viable=bool(costs[a]<teacher.INF))
    return dict(t=env.steps,fuel=v.fuel,range=v.fuel_distance,wave9=movement(own),selected=movement(chosen))


def main():
    source=ROOT/"results/E-0016/data/train.jsonl"
    rows={r["name"]:r for r in map(json.loads,source.read_bytes().splitlines())}
    evidence=json.loads((HERE/"first-fuel-changes.json").read_bytes())
    result={}
    for family,entry in evidence["families"].items():
        counts=Counter();records=[];cache={}
        for case in entry["first_divergences"]:
            if case["config"] not in (1,5,9) or not case["before"] or case["after"]:continue
            row=rows[case["index"]];env=env_for(row);oracle=teacher.Teacher(env.level)
            file=HERE/"action-search"/family/"fit"/(row["name"]+f".{case['config']}.json")
            actions=bytes.fromhex(json.loads(file.read_bytes())["actions"])
            state,pair=prefix(env,actions,case["t"]);a,c=case["first"]
            assert int(parent().adjust(state.view,pair).argmax())==a and actions[case["t"]]==c
            first=describe(state,pair,a,c,oracle)
            key=(row["name"],actions)
            if key not in cache:
                step=first_loss(env,actions);assert step>=case["t"]
                state,pair=prefix(env,actions,step)
                own=int(parent().adjust(state.view,pair).argmax())
                ending=describe(state,pair,own,actions[step],oracle)
                assert not ending["selected"]["physically_viable"]
                cache[key]=ending
            ending=cache[key]
            counts["lost_paired_routes"]+=1
            counts["first_new_action_still_viable"]+=int(first["selected"]["physically_viable"])
            counts["first_both_down"]+=int(first["wave9"]["down"] and first["selected"]["down"])
            counts["last_action_overrode_wave9"]+=int(ending["wave9"]["action"]!=ending["selected"]["action"])
            counts["wave9_viable_at_new_failure"]+=int(ending["wave9"]["physically_viable"])
            records.append(dict(map=row["name"],config=case["config"],first=first,last=ending))
        result[family]=dict(counts=counts,episodes=records)
    (HERE/"fuel-choice-viability.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print({k:dict(v["counts"]) for k,v in result.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
