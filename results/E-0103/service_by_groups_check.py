"""Проверка границы группы и восстановления на искусственных записях, без обучения."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
from types import SimpleNamespace
import random
import tempfile
import torch

from protocol import HERE,digest,course,read
import night
import measure
import resume_guard
import service_by_groups48 as runner
import service_closefamily48 as training

class Schedule:
    def __init__(self,pools,seed):
        self.cursor=0
        self.weak=set()
    def next(self):
        self.cursor+=1
        return self.cursor,"example"
def init(origin,seed):
    net=torch.nn.Linear(1,1)
    return SimpleNamespace(net=net,optim=torch.optim.Adam(net.parameters()),commands=0,updates=0,rng=random.Random(seed))
def fit(learner,paths,adv,method):
    learner.updates+=1
    return [(0.,0.,0.)]
def freeze(net,path):
    torch.save(dict(state=net.state_dict()),path)
def main():
    torch.set_num_threads(1)
    lengths=[]
    def group(learner,row,g):
        assert g==4 and row==len(lengths)+1
        n=100 if row==3 else row
        lengths.append(n)
        success=[0]*4 if row%3==0 else [1,1,1,0]
        return [[0]*n]*4,[dict(actual_return=float(t),success=t,steps=n,commands="0"*n)for t in success]
    def outcome(net,path,folder):
        return dict(weights=digest(path))
    cfg=dict(method="dapo",origin="synthetic",seed=537,group=4,starts_per_batch=1,temperature=.10,source_weights="example",family_bank="example")
    d=HERE/"review-20261216"
    d.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=d)as name:
        tmp=Path(name)
        (tmp/"registration.json").write_text("{}",encoding="utf-8")
        (tmp/"objectives.py").write_text("# stub",encoding="utf-8")
        def record(folder,label,values):
            with patch.object(measure,"HERE",tmp):
                measure.event(folder,label,values)
        with patch.multiple(night,HERE=tmp,event=record,run_locked=runner.run_locked,baseline=lambda *args:dict(weights="example",dev=0),
                initialize=init,collect=group,measure=outcome,checked_score=lambda folder,s:s),\
             patch.object(night.family_report,"check_block"),patch.object(night.family_report,"audit"),\
             patch.object(resume_guard,"training_rows",return_value=dict(enumerate(range(17)))),\
             patch.object(resume_guard,"check_group"),patch.multiple(runner,HERE=tmp,fit=fit,event=record),\
             patch.object(course.trainer,"freeze",freeze),patch.multiple(torch.cuda,get_rng_state=lambda:torch.tensor([0]),set_rng_state=lambda t:None,get_device_name=lambda:"synthetic",max_memory_allocated=lambda:0):
            vals=[]
            for n in (8,8,16,8,16):
                got=night.run(dict(cfg,planned_groups=n),{},dict(enumerate(range(17))),Schedule)
                assert got["groups"]==n and got["commands"]==sum(lengths[:n])*4==got["config"]["budget"]
                assert got["updates"]==n-n//3 and got["config"]["planned_groups"]==n
                vals.append(got["commands"])
            recorded=[row["event"] for row in course.lines(tmp/"events.jsonl")]
            assert recorded==["train-start","measured"]*2
            assert len(lengths)==16 and len(set(vals))==2
            try:
                night.run(dict(cfg,planned_groups=8,temperature=.25),{},dict(enumerate(range(17))),Schedule)
            except (ValueError,RuntimeError,AssertionError):pass
            else:raise AssertionError("Changed configuration was not rejected")
    record=dict(code=digest(Path(__file__)),driver=digest(HERE/"service_by_groups48.py"),night=digest(HERE/"night.py"),
        no_learning=True,exposures=[8,8,16,8,16],physical_lengths=lengths,commands=vals,events=recorded,
        scope="Artificial constant path lengths, in-process branch lock, DAPO rejection, restore after 8 groups, idempotent reads at both checkpoints, changed configuration rejected. No physical rollouts, model updates or evaluation.")
    record.update(measure=digest(HERE/"measure.py"), journal=digest(HERE/"journal_io.py"))
    version=sha256("".join(record[k] for k in ("code","driver","night","measure","journal")).encode()).hexdigest()[:16]
    course.register(d/f"resume-{version}.json",record)
    print(record,flush=True)
if __name__=="__main__":main()
