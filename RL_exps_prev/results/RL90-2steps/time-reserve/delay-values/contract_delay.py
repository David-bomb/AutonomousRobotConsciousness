"""Exercise the ordinary entry under reuse, score shape and legal actions on fresh training observations."""
import json
from collections import Counter
from banks_delay import HERE,lines,save
from physical_delay import env,MOVES,Status
from entry_delay import load
def main():
    result={};rows=lines(HERE/'fresh/valid-002.jsonl')
    for arm,selection in (('dense','selection.json'),('zero','zero-selection.json')):
        model=load((HERE/selection).read_bytes());count=Counter();record=[]
        for i in range(0,100,4):
            e=env(rows[i]);model.previous=(777,-888)
            from maze.grid import destination
            for j in range(12):
                if e.status!=Status.RUNNING:break
                v=e.view;q=model.scores(v);a=int(q.argmax());assert q.shape==(8,) and destination(e.level.grid,e.position,MOVES[a]) is not None
                assert model.previous==(v.fuel_distance,v.repair_distance);count['frames']+=1
                if j==0:
                    new=load((HERE/selection).read_bytes());check=new.scores(v);assert (q==check).all();count['verified_resets']+=1
                e.step(MOVES[a])
            record.append(dict(geometry=rows[i]['geometry'],steps=e.steps,last_pair=list(model.previous)))
        result[arm]=dict(**count,examples=record)
    save(HERE/'contract-check.json',result)
if __name__=='__main__':main()
