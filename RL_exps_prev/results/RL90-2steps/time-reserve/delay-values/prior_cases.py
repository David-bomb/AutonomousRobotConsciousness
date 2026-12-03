"""Trace the three previously lost starts and a positive comparison with the final ordinary policies."""
import json
from banks_delay import HERE,MAND,lines,save
from physical_delay import env,base,ride,MOVES,Status
from infer_delay import advice,adjust
from native_delay import oracle,INF
def main():
    entries=json.loads((HERE/'freeze.json').read_bytes())['entries'];src=json.loads((MAND/'failure-viability.json').read_bytes())['cases'];out=[]
    for case in src:
        bank=case['bank'];i=case['index'];r=lines(MAND/(bank+'-maps.jsonl'))[i];e=env(r);h=(None,None);history=[];critical=(case.get('first_avoidable_loss') or case['first'])['step']
        def act(n,v,h,q):return int(q.argmax()) if n=='wave9' else adjust(*entries[n],v,h,q)
        while e.status==Status.RUNNING and e.steps<=critical+4:
            v=e.view;q=base(v,h);b=int(q.argmax());dx=oracle(r,e);vals={}
            for name,(model,conf) in entries.items():
                components=[model] if model.startswith(('large-','small-')) else [scale+'-'+name for scale in ('small','large')]
                heads={}
                for component in components:
                    p,z=advice(component,v,h);heads[component]=dict(p0=p.round(4).tolist(),area=z.round(4).tolist())
                vals[name]=dict(chosen=adjust(model,conf,v,h,q),component_predictions=heads)
            history.append(dict(step=e.steps,position=e.position,fuel=v.fuel,F=v.fuel_distance,health=v.health,R=v.repair_distance,parent=b,true_zero=(dx[:,0]<INF).tolist(),true_area=(dx<INF).sum(1).tolist(),predictions=vals))
            h=v.fuel_distance,v.repair_distance;e.step(MOVES[b])
        trips=ride(r,['wave9',*entries],act);out.append(dict(source=case,history=history,trips=trips))
    save(HERE/'three-prior-failures.json',out)
if __name__=='__main__':main()
