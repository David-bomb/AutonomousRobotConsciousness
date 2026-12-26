"""Полный перебор замены одного хода по типу карты и обслуживания. Только сохранённые поездки train."""
from pathlib import Path
from collections import Counter,defaultdict
import torch
from protocol import HERE,digest,course,read
from service_fullfail48 import verified,OUT as BANK,SOURCE
from service_post48 import rows_of
from frontier_data import FOLDER

def main():
    torch.set_num_threads(1)
    x,(a,start,reward)=verified()
    native,rows,tapes,first=rows_of(0)
    assert rows==native
    gap=x["q"].max(1,keepdim=True).values-x["q"]
    assert gap.shape==reward.shape
    obs=x["head"][:,552:615].reshape(-1,9,7)
    near=obs[:,:,-2:].sum((1,2))>0
    stations=obs[:,4,-2:].sum(1)>0
    assert not (stations&~near).any()
    families=defaultdict(Counter)
    status=defaultdict(Counter)
    services=defaultdict(Counter)
    bands=defaultdict(Counter)
    chosen=defaultdict(Counter)
    overall=Counter()
    for i,(row,t) in enumerate(zip(rows,tapes,strict=True)):
        sim=course.CourseRide(row)
        horizon=min(row["fuel"],row["health"]*sim.env.health_period)
        free=row["shortest"]<=horizon
        assert t["shortest"]==sim.shortest==row["feasible_length"]
        if free:assert row["shortest"]==t["shortest"]
        kind="optional" if free else ("on_path" if row["shortest"]==t["shortest"] else "detour")
        if kind!="optional" and t["success"]:assert t["services"]
        ok=t["success"]
        use=x["index"]==i
        view=use[:,None]&(reward>0)&(a[:,None]!=torch.arange(8))
        hit=view.any(1)
        moves=x["step"]
        ct=Counter(maps=1,won=ok,failed=1-ok,visited=int(bool(t["services"])),shortest=int(ok and t["steps"]==t["shortest"]))
        if not ok:
            positive=int(view.any())
            ct.update(rescue=positive,first=int((hit&(moves==0)).any()),later=int((hit&(moves>0)).any()),
                near_any=int((hit&near).any()),near_later=int((hit&near&(moves>0)).any()),
                on_later=int((hit&stations&(moves>0)).any()),near_only=int(positive and not (hit&~near).any()),
                first_only=int(positive and not (hit&(moves>0)).any()),narrow=int((view&(gap<=.1)).any()),
                narrow_later=int((view&(gap<=.1)&(moves>0)[:,None]).any()),narrow_near=int((view&(gap<=.1)&near[:,None]).any()))
        families[row["family"]].update(ct)
        status[t["status"]].update(ct)
        services[kind].update(ct)
        chosen["service" if t["services"] else "none"].update(ct)
        bands[str(20*(t["shortest"]//20))].update(ct)
        overall.update(ct)
    assert overall["won"]==373 and overall["rescue"]==253 and overall["failed"]==587
    assert overall["first"]==103 and overall["later"]==239 and overall["narrow"]==91
    assert services["detour"]["maps"]==62
    out=dict(analysis=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),source=digest(BANK/"result.json"),
             train=digest(FOLDER/"train.json"),counts=overall,by_family=families,by_status=status,by_service=services,
             by_nominal_length=bands,by_visits=chosen,
             meaning="One physical change followed by the same frozen policy. Seven alternative actions per distinct observation in all failed episodes until first repeat. Alternative actions on original successes remain sparse. Counts are parents; categories overlap. Near includes the central cell. Narrow: gap <=0.10. Bands are feasible length rounded down to multiple of twenty.")
    course.register(BANK/"opportunities.json",out)
    print(overall,services,flush=True)
    for k,a in sorted(families.items()):print(k,a['won'],a['failed'],a['rescue'],a['first'],a['narrow'],a['near_later'])

if __name__=="__main__":main()
