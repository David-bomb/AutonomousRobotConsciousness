"""Достижимость измеренной замены хода в первых расхождениях полных поездок train."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import torch

from protocol import HERE, course, digest, read
from service_cyclelesson48 import OUT as TRIAL, FOLDER, SOURCE, prepare
from service_postcredit48_v2 import data_of, BANK
from service_post48 import mask, rows_of

OUT = HERE/"service-followup"/"choice-179.json"
TEMPS = (.005,.01,.025,.05,.10,.25,.50)


def expected(q,a,known,good,close,earliest,t):
    p = (q.double()/t).softmax(1)
    greedy = p.gather(1,a[:,None]).squeeze(1)
    prefix = torch.cat((p.new_ones(1),greedy.cumprod(0)[:-1]))
    proposed = prefix[:,None]*p
    different = torch.arange(8)[None,:]!=a[:,None]
    assert abs(float(proposed[different].sum()+greedy.prod())-1.)<1.e-10
    return dict(reach=float(prefix[earliest]),close=float(proposed[close].sum()),
        good=float(proposed[good].sum()),unknown=float(proposed[different&~known].sum()),
        unchanged=float(greedy.prod()))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    _,within,before,plain = prepare()
    _,rows,tapes,_ = rows_of(0)
    z,(a,b,r),_ = data_of(0)
    known = torch.from_numpy(mask({k:z[k].numpy() for k in ("q","action","step")}))
    assert digest(SOURCE/"weights.pt")==read(TRIAL/"registration.json")["weights"]
    tasks = {}
    predicted = defaultdict(lambda:defaultdict(Counter))
    roles = {"within":within,"before":before,"plain":plain}
    for role,items in roles.items():
        for item in items:
            k = item["task_id"]
            i = item["index"]
            base = tapes[i]
            assert not base["success"] and k==rows[i]["task_id"] and k not in tasks
            use = z["index"]==i
            q,action,m = z["q"][use],a[use],known[use]
            good = m&(r[use]>0)
            close = good&((q.max(1,keepdim=True).values-q)<=.1)
            assert close.any() and len(q)==item["values"]["observed"]
            first = int(torch.where(close.any(1))[0][0])
            assert action.tolist()==list(map(int,base["commands"][:len(q)]))
            tasks[k] = (base,m,good,close,first,role)
            for temp in TEMPS:
                record = expected(q,action,m,good,close,first,temp)
                for tag in (role,"all"):
                    predicted[tag][str(temp)].update(record)
    assert len(tasks)==91
    for role,temps in predicted.items():
        size = len(tasks) if role=="all" else len(roles[role])
        for t,counts in temps.items():
            temps[t] = {k:v/size for k,v in counts.items()}
    plan = read(TRIAL/"orders.json")
    report = read(TRIAL/"complete.json")
    assert report["registration"]==digest(TRIAL/"registration.json")
    grouped = defaultdict(Counter)
    details = {}
    for pt in report["outcomes"]+report["repeat"]:
        if pt["planned_groups"]!=66:
            continue
        method,seed,lesson = pt["method"],pt["seed"],pt["lesson"]
        path = HERE/"runs"/f'{method}-g4-{pt["origin"]}-s{seed}-{TRIAL.name}'/"groups.jsonl"
        tape = [json.loads(x) for x in path.read_bytes().splitlines()]
        assert [[p["task"],p["kind"]] for p in tape]==plan[str(seed)][lesson]
        assert len(tape)==66 and all(len(p["rides"])==4 for p in tape)
        branch = Counter()
        for i,p in enumerate(tape):
            if p["kind"]=="won":continue
            base,valid,good,close,first,role = tasks[p["task"]]
            assert p["kind"]=="miss" and p["wins"]==sum(t["success"] for t in p["rides"])
            for t in p["rides"]:
                assert t["name"]==base["name"] and t["steps"]==len(t["commands"])
                ref,now = base["commands"],t["commands"]
                j = next((pos for pos,(c,d)in enumerate(zip(ref,now)) if c!=d),None)
                if j is None:
                    assert t==base
                known = near = solved = inside = False
                late = j is not None and j>=len(valid)
                if j is not None and not late:
                    move = int(now[j])
                    known = bool(valid[j,move])
                    solved = bool(good[j,move])
                    near = bool(close[j,move])
                    if role=="within":
                        onset = next(x["onset"] for x in within if x["task_id"]==p["task"])
                        inside = j>=onset
                too_early = j is not None and j<first
                assert not (too_early and near)
                rec = dict(rides=1,wins=t["success"],early=int(too_early),early_wins=int(too_early and t["success"]),
                    unchanged=int(j is None),after_repeat=int(late),known=int(known),good=int(solved),
                    good_wins=int(solved and t["success"]),close=int(near),close_wins=int(near and t["success"]),
                    in_close_cycle=int(inside and near),in_close_cycle_wins=int(inside and near and t["success"]),
                    at_first=int(j==first),reward=t["actual_return"])
                branch.update(rec)
                for key in ["all",method,role,"lesson-"+lesson]:
                    grouped[key].update(rec)
                if lesson!="grow" or i>=22:
                    grouped["excluding_shared_first_pass"].update(rec)
        assert branch["rides"]==132
        details[f"{method}-{lesson}-{seed}"] = dict(groups=digest(path),counts=branch)
    assert len(details)==16 and grouped["all"]["rides"]==2112
    assert grouped["excluding_shared_first_pass"]["rides"]==1936
    course.register(OUT, dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),reference=digest(BANK/"0"/"result.json"),
        registration=digest(TRIAL/"registration.json"),orders=digest(TRIAL/"orders.json"),source=digest(TRIAL/"complete.json"),
        branches=details,groups=grouped,expected=predicted,
        scope="First deviation from frozen 144 on the same train task before a repeated observation. "
        "Close refers to a known single replacement with logit gap at most 0.1 and positive old greedy continuation. "
        "Actual wins use fully sampled training episodes. Expected quantities are probability masses, not win rates."))
    for name in ("all","excluding_shared_first_pass","within"):print(name,dict(grouped[name]))
    for k,item in predicted["all"].items():print(k,*[round(item[x],5) for x in ("reach","close","good","unknown","unchanged")])


if __name__=="__main__":
    main()
