"""Проверить причинность выхода из повтора до того, как наблюдение встретится второй раз."""
from collections import Counter, defaultdict
from pathlib import Path
import torch

from frontier_data import FOLDER
from leader_frontier import ACTOR, OUT as SOURCE
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from rollout_values import eight
from review_revision import revised
from visit_sampling import OUT as VISITS

OUT=HERE/"first-visit-exit"


def first_repeat(row,record):
    seen={}
    env=course.CourseRide(row)
    for t,cmd in enumerate(record["commands"]):
        view=env.view()
        if view in seen: return seen[view],t
        seen[view]=t
        _,done=env.step(int(cmd))
        if done!=(t+1==record["steps"]):
            raise ValueError("Unexpected termination before first repeat")
    assert env.record()==record
    return None


def main():
    torch.set_num_threads(1)
    result=read(VISITS/"complete.json")
    assert result["counts"]["confirmation"]["greedy_rescued"]==57
    weights=ACTOR/"weights.pt"
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    pilot=set(read(HERE/"module-merge/registration.json")["split"]["fit"])
    sources=read(SOURCE/"calibration-result.json")["labels"]
    revised(OUT/"registration.json",OUT/"registration-v2.json",dict(code=digest(Path(__file__)),source=digest(VISITS/"complete.json"),
         donor=digest(weights),bank=digest(FOLDER/"train.json"),forks=digest(HERE/"rollout_values.py"),
         design="All 960 original training maps. For each native greedy ride with a repeated full public view, fork all eight commands at the first occurrence of that view before the loop. Each counterfactual takes exactly one alternative then follows the unchanged single-view greedy donor to native termination. Match the baseline and the action used by the prior visit collector when the view recurred. Separate previously rescued maps, other failures and baseline successes, by the original 120/840 panels. Keep every failure; best-of-eight is training signal only.",
         rule="Consider improving encounter decisions in a student network only if, on the second 840 maps, at least 24 failed native maps in four families have a physically successful one-command counterfactual at that earlier view."),"code","forks")
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    totals=defaultdict(Counter)
    fam=defaultdict(Counter)
    files={}
    for tid,row in sorted(tasks.items()):
        if (HERE/"verified-target.json").exists(): return
        split="pilot" if tid in pilot else "confirmation"
        source=SOURCE/"calibration"/(tid+".json")
        assert sources[tid]["tape"]==digest(source)
        base=read(source)["greedy"]
        change=read(VISITS/split/(tid+".json"))
        later=change["first_changes"][0]
        visit=change["records"][0]
        rec=first_repeat(row,base)
        assert (rec is None)==(later is None)
        c=totals[split]
        c.update(maps=1,base_wins=base["success"],visit_wins=visit["success"])
        if rec is None: continue
        early,t=rec
        assert later==t and 0<=early<t and base["commands"][early]==base["commands"][later]
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            _,fork=eight(net,row,base["commands"][:early],{})
            course.register(path,dict(task=tid,early=early,repeat=t,later_action=int(visit["commands"][t]),**fork))
        data=read(path)
        assert data["early"]==early and data["repeat"]==t and data["rides"][data["greedy"]]==base
        changes=[r["success"] for r in data["rides"]]
        earlier=data["rides"][data["later_action"]]
        win=any(changes) and not base["success"]
        rescued=visit["success"] and not base["success"]
        c.update(repeated=1,failed=int(not base["success"]),visit_rescues_here=rescued,single_rescue=int(win),
                 one_selected_rescue=int(earlier["success"] and not base["success"]),
                 both_correctable=int(win and rescued),selected_on_visit_rescues=int(earlier["success"] and rescued),
                 changed_loss=int(not earlier["success"] and base["success"]),commands=sum(r["steps"] for r in data["rides"]))
        fam[split][row["family"]]+=int(win)
        files[tid]=digest(path)
    gate=totals["confirmation"]["single_rescue"]>=24 and sum(v>0 for v in fam["confirmation"].values())>=4
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),stats=totals,rescues_by_family=fam,eligible=gate,cases=files))
    print("Physical first-visit corrections",dict(totals),gate,flush=True)


if __name__=="__main__":
    main()
