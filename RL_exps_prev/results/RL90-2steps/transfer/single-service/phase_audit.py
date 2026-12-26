"""Check contact certificates against actual historical service counts on train trips."""
import argparse
from collections import Counter
import json
from shared import HERE,MOVES,make_env,rows,stage,truth_kind,coverage
from contact import phase,proof_positions

def main(bank):
    maps,ledgers=rows(bank);count=Counter();examples=[]
    for r in maps:
        e=make_env(r)
        for raw in ledgers[r["geometry"]]["actions"]:
            v=e.view;k=truth_kind(e);old=stage(v);wide=phase(v)
            if k:count[k+"_single_steps"]+=1
            if old:count[old+"_stock_gate"]+=1
            if wide:count[wide+"_extended_gate"]+=1
            if wide!=old:
                assert wide==k
                if len(examples)<15:examples.append([r["geometry"],e.steps,wide,v.fuel,v.health])
            if wide and wide!=k:count["wrong_gate"]+=1
            f,rp=coverage(v.memory)
            for kind,seen,ground in (("F",f,e.refuels),("R",rp,e.repairs)):
                if seen<9:continue
                if v.position in proof_positions(v.memory,kind):
                    assert ground>0
                    count[kind+"_all_certified_steps"]+=1
            e.step(MOVES[int(raw)])
    out=dict(bank=bank,maps=len(maps),counts=dict(count),examples=examples)
    (HERE/("contact-"+bank+".json")).write_text(json.dumps(out,indent=2))
    print(bank,dict(count),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");main(p.parse_args().bank)
