"""Смещение распределения действий в первом расхождении на ранее пройденных учебных картах."""
from collections import Counter
from pathlib import Path
from statistics import median
import torch

from frontier_data import FOLDER
from policy_impl import Navigator, batch, encode
from protocol import DONORS, HERE, course, digest, read
from retry_candidates import OUT as BANK


def network(weights):
    net=Navigator()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    return net.eval()


@torch.inference_mode()
def inspect(old_net,new_net,rows,old,new):
    pending=[]
    output=[]
    fixed=Counter()
    for name,before in old.items():
        if before["status"]!="SUCCESS":
            continue
        after=new[name]
        same=before["commands"]==after["commands"]
        won=after["status"]=="SUCCESS"
        if same:
            assert won
            fixed["same_success"]+=1
            continue
        old_actions=before["commands"]
        new_actions=after["commands"]
        i=next(n for n,(a,b) in enumerate(zip(old_actions,new_actions)) if a!=b)
        env=course.CourseRide(rows[name])
        for a in old_actions[:i]:
            assert not env.step(int(a))[1]
        view=env.view()
        pending.append(encode(view))
        output.append(dict(name=name,prefix=i,old=int(old_actions[i]),new=int(new_actions[i]),won=won,
                           previous_move_failed=view.moved is False))
    for j in range(0,len(output),32):
        states=batch(pending[j:j+32],"cpu")
        ref=(old_net(*states)/.25).double().log_softmax(1)
        now=(new_net(*states)/.25).double().log_softmax(1)
        for previous,current,r in zip(ref,now,output[j:j+32]):
            assert int(previous.argmax())==r["old"] and int(current.argmax())==r["new"]
            r.update(reference_chosen_probability=float(previous[r["old"]].exp()),
                     actor_probability_old_action=float(current[r["old"]].exp()),
                     reference_log_margin=float(previous[r["old"]]-previous[r["new"]]),
                     reverse_kl=float((current.exp()*(current-previous)).sum()))
    result={}
    for tag,won in (("lost",False),("altered_success",True)):
        group=[r for r in output if r["won"]==won]
        result[tag]=dict(n=len(group),median_kl=median(r["reverse_kl"] for r in group) if group else None,
                          median_old_probability=median(r["reference_chosen_probability"] for r in group) if group else None,
                          median_new_probability_of_old=median(r["actor_probability_old_action"] for r in group) if group else None,
                          median_reference_margin=median(r["reference_log_margin"] for r in group) if group else None,
                          median_common_steps=median(r["prefix"] for r in group) if group else None,
                          changed_after_bump=sum(r["previous_move_failed"] for r in group))
    assert fixed["same_success"]+len(output)==469
    return dict(unchanged=fixed["same_success"],summaries=result,cases=output)


def main():
    torch.set_num_threads(1)
    bank={r["task_id"]:r for pool in read(FOLDER/"train.json").values() for r in pool}
    tasks={bank[tid]["name"]:bank[tid] for tid in read(BANK/"candidates.json")["labels"]}
    donor={item["name"]:item["greedy"] for p in (BANK/"calibration").glob("batch-*.json") for item in read(p)}
    assert len(tasks)==720 and tasks.keys()==donor.keys() and all("train" in k for k in tasks)
    original=network(DONORS["grpo"])
    result={}
    for variant in ("retry-greedy","retry-retention","retry-group-gradient"):
        folder=HERE/"runs"/f"grpo-g4-grpo-s95002-{variant}"/"131072"
        file=folder/"train-720/rides.json"
        current={r["name"]:r for r in read(file)}
        assert current.keys()==tasks.keys()
        report=inspect(original,network(folder/"weights.pt"),tasks,donor,current)
        result[variant]=dict(tape=digest(file),weights=digest(folder/"weights.pt"),**report)
        print(variant,report["unchanged"],report["summaries"],flush=True)
    course.register(HERE/"train-policy-drift.json",dict(source=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
                    old_weights=digest(DONORS["grpo"]),T=.25,reports=result))


if __name__=="__main__":
    main()
