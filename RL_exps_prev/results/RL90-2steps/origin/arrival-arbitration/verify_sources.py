"""Compare ordinary registered callbacks with stateless adapters on recorded observations."""
from collections import Counter
from importlib import import_module
import json
from banks import HERE,RUN,rows,write
from sources import env_for,choices,policies,np,MOVES,active,same_inactive_opening
from controller import load

def main():
    wave9=import_module("results.RL90-2steps.wave9.first_combined")
    wave6=import_module("results.RL90-2steps.wave6.final_entry")
    arrival=policies()[2]
    originals=(wave9.load((RUN/"wave9/selection.json").read_bytes()),
               wave6.load((RUN/"wave6/selection.json").read_bytes()),
               arrival.load((RUN/"margins/arrival-margin/frozen.pt").read_bytes()))
    model=load();counts=Counter()
    for k,row in enumerate(rows("hold-1")[:16]):
        src=json.loads((HERE/"hold-1"/(row["name"]+".json")).read_bytes())["out"]
        arm=model.mode;acts=src[arm]["actions"]
        e=env_for(row);model.reset();prev=(None,None)
        for step,d in enumerate(acts[:60]):
            v=e.view
            if step<28 or step%7==0:
                qs=choices(v,prev)
                for official,q in zip(originals,qs):
                    official.previous=prev
                    assert np.array_equal(official.scores(v),q)
                    counts["identical_source_logits"]+=8
                if not active(v):
                    assert np.array_equal(qs[0],qs[2])
                    counts["inactive_safe_equals_wave9"]+=1
                if same_inactive_opening(v):
                    assert np.array_equal(qs[0],qs[1])
                    counts["inactive_opening_equals_wave9"]+=1
            stateless=model.scores(v,prev)
            ordinary=model.scores(v)
            assert np.array_equal(ordinary,stateless) and int(ordinary.argmax())==int(d)
            counts["candidate_snapshot_calls"]+=1
            prev=v.fuel_distance,v.repair_distance;e.step(MOVES[int(d)])
    write(HERE/"api-audit.json",dict(counts=counts,source_bank="hold-1",rows=16,stage="after-freeze"))
    print(counts,flush=True)

if __name__=="__main__":main()
