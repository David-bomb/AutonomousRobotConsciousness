"""Check the frozen real entry point and changed-stock wave9 continuations against saved actions."""
from collections import Counter
import json
from banks import HERE,ordered_fit,rows,write
from core import env_for,q9,advance,legal,np
from controller import load

def main():
    read=lambda f:json.loads((HERE/f).read_bytes());fr=read("freeze.json");ctrl=load();c=Counter()
    example=env_for(rows("hold-1")[0]).view
    reference=ctrl.scores(example,(None,None));weight_file=HERE/"weights.json"
    for supplied in (weight_file,str(weight_file),weight_file.read_bytes()):
        assert np.array_equal(reference,load(supplied).scores(example,(None,None)))
        c["verified_weight_arguments"]+=1
    for stage in ("hold-1","hold-2"):
        bank=rows(stage)
        # Verify every initial callback and every switched route's early prefix, plus a deterministic coverage sample.
        for i,r in enumerate(bank):
            result=read(stage+"/"+r["name"]+".json");a=result["selected"][fr["winner"]]
            t=result["trips"][str(a)]
            e=env_for(r);ctrl.reset();pair=(None,None)
            cutoff=min(t["steps"],45 if i<8 or a!=result["selected"]["wave9"] else 1)
            for step,d in enumerate(t["actions"][:cutoff]):
                v=e.view;ordinary=ctrl.scores(v);explicit=ctrl.scores(v,pair)
                assert np.array_equal(ordinary,explicit) and int(ordinary.argmax())==int(d)
                if step:assert np.array_equal(ordinary,q9(v,pair))
                c["public_scores"]+=1;c["verified_initials"]+=step==0
                pair=advance(e,int(d))
    records=ordered_fit()
    readings=read("training-order.json")["initial_readings"]
    checks=[r for r in records if (HERE/"fit"/(r["name"]+".json")).exists()]
    for r in checks:
        raw=read("fit/"+r["name"]+".json")
        expected=readings[r["name"]][1:]
        for delta in [b["delta"] for b in raw["budgets"]] or [(0,0)]:
            v=env_for(r,delta).view
            assert [v.fuel_distance,v.repair_distance]==expected and legal(v)==raw["legal"]
            assert (v.fuel,v.health)==(r["fuel"]+delta[0],r["health"]+delta[1])
            c["training_initial_readings_and_stock"]+=1
    for r in checks[:10]:
        raw=read("fit/"+r["name"]+".json")
        for b in raw["budgets"][::2]:
            for a,t in b["trips"].items():
                e=env_for(r,tuple(b["delta"]));pair=advance(e,int(a))
                for d in t["actions"][1:41]:
                    assert int(q9(e.view,pair).argmax())==int(d)
                    pair=advance(e,int(d));c["training_wave9_continuation_actions"]+=1
    write(HERE/"api-audit.json",dict(counts=c,mode=fr["winner"]))
    print(c,flush=True)
if __name__=="__main__":main()
