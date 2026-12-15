"""Fresh load from the installed ordinary entry, including independent first-argmax action replay."""
import hashlib
import importlib.util
import json
import sys
import numpy as np
import torch
from station_banks import HERE,RUN,GEN,SEEDS,sha,put,rows
from witness_data import level
from station_trials import journal
from maze.environment import Environment,Status
from maze.interface import Move
import first_combined as reference_entry

def regenerate(split):
    expected=rows(split)
    saved=json.loads((HERE/(split+"-generator-truth.json")).read_bytes())
    result=[]
    def trace(frame,event,ret):
        if event=="return" and frame.f_code is GEN.draft.__code__ and isinstance(ret,dict):
            loc=frame.f_locals;result.append((loc["first_kind"],list(loc["first"]),list(loc["second"])))
    GEN.SEED=SEEDS[split];old=sys.getprofile();sys.setprofile(trace);checked=0
    try:
        for actual,stored,t in zip(GEN.generate(),expected,saved,strict=True):
            actual["name"]=f"witness-{SEEDS[split]}-"+actual["name"]
            assert actual==stored and result[-1]==(t["first_type"],t["first"],t["second"]);checked+=1
    finally:sys.setprofile(old)
    return checked

def main():
    torch.set_num_threads(1)
    dest=RUN/"witness/specific-stations";seal=json.loads((dest/"seal.json").read_bytes())
    for name,h in seal["files"].items():assert sha((dest/name).resolve())==h,name
    completed=HERE/"package-check.json"
    if completed.is_file():
        prior=json.loads(completed.read_bytes())
        assert prior["published_seal"]==sha(dest/"seal.json") and len(prior["checks"])==16
        assert prior["recreated_original_generator"]=={"hold-1":100,"hold-2":100}
        return
    mod=importlib.util.spec_from_file_location("published_witness",dest/"station_policy.py")
    exported=importlib.util.module_from_spec(mod);mod.loader.exec_module(exported)
    raw=(dest/seal["weights"]).read_bytes();ref=(RUN/"wave9/selection.json").read_bytes();checks=[]
    packed=exported.load(raw)
    head=torch.load(HERE/"specific-head.pt",map_location="cpu",weights_only=True)
    assert all(torch.equal(w,packed.net.state_dict()[k]) for k,w in head["state"].items())
    for split in ("hold-1","hold-2"):
        bank=rows(split)
        for n in (0,25,50,75):
            r=bank[n];record=json.loads((HERE/split/(r["name"]+".json")).read_bytes())["arms"]
            for arm in ("wave9","specific"):
                ctrl=reference_entry.load(ref) if arm=="wave9" else exported.load(raw)
                stock=reference_entry.load(ref);choice=exported.load(raw) if arm=="specific" else None
                e=Environment(level(r),health_period=2);expect=record[arm];trace=hashlib.sha256();post=0
                for a in bytes.fromhex(expect["actions"]):
                    v=e.view;assert e.status is Status.RUNNING
                    scores=np.asarray(ctrl.scores(v));z=np.asarray(stock.scores(v))
                    if arm=="wave9" or e.refuels or e.repairs:
                        assert np.array_equal(scores,z);post+=1
                    if choice is not None:assert list(Move).index(choice.choose(v))==a
                    assert int(scores.argmax())==a
                    trace.update(scores.astype("<f8").tobytes());e.step(list(Move)[a])
                assert e.status.name==expect["outcome"] and e.steps==expect["steps"]
                checks.append(dict(name=r["name"],arm=arm,steps=e.steps,outcome=e.status.name,score_sha256=trace.hexdigest(),stock_scores_equal=post))
    reg={s:regenerate(s) for s in ("hold-1","hold-2")}
    put(HERE/"package-check.json",dict(published_seal=sha(dest/"seal.json"),runtime_hashes=len(seal["files"]),checks=checks,recreated_original_generator=reg,
        note="Original inherited training digests copied from ancestor seal. Central ancestry banks were not opened."))

if __name__=="__main__":main()
