"""The original three delayed interventions, at the earlier irreversible ordinary decision."""
import json
from banks_delay import HERE,MAND,lines,save
from physical_delay import env,MOVES,base
from native_delay import oracle,INF
from infer_delay import advice
def main():
    src=json.loads((MAND/'failure-viability.json').read_bytes())['cases'];out=[]
    for item in src:
        mark=item.get('first_avoidable_loss')
        if not mark:continue
        bank=item['bank'];i=item['index'];r=lines(MAND/(bank+'-maps.jsonl'))[i];aa=bytes.fromhex(lines(MAND/(bank+'-routes.jsonl'))[i]['trips']['parent']['actions']);e=env(r);h=(None,None)
        for a in aa[:mark['step']]:h=(e.view.fuel_distance,e.view.repair_distance);e.step(MOVES[a])
        q=base(e.view,h);b=int(q.argmax());o=oracle(r,e);legal=(o<INF).any(1)
        from infer_delay import eligible
        av,_=eligible(e.view,h);pred={}
        for size in ('small','large'):
            for arm in ('zero','dense'):
                name=size+'-'+arm;p,z=advice(name,e.view,h);a=int((p*.65+z*.35+(-3)*(~av)).argmax());pred[name]=dict(chosen=a,viable=bool(o[a,0]<INF),chosen_value=float(p[a]),parent_value=float(p[b]),chosen_area=float(z[a]),parent_area=float(z[b]))
        out.append(dict(bank=bank,index=i,geometry=r['geometry'],step=e.steps,fuel_gap=e.fuel-e.view.fuel_distance,health=e.health,parent=b,true_curve=((o<INF).astype(int)).tolist(),prediction=pred))
    save(HERE/'original-boundary-predictions.json',out)
if __name__=='__main__':main()
