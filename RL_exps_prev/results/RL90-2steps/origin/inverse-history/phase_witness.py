"""Test whether full-map sensitivity to depletion parity can occur at identical observations."""
import json
from banks import HERE,save,bank
from counterexamples import reverse_walks,true_witness
from collect import environment,Teacher
from runtime_local import MOVES,previous,scores
from maze.environment import Status
def main():
    rows={r["geometry"]:r for r in bank("cal")}
    recs={r["geometry"]:r for r in map(json.loads,(HERE/"cal-prefixes.jsonl").read_bytes().splitlines())}
    changes=json.loads((HERE/"parity.json").read_bytes())["examples"];out=[]
    def tail(e,h):
        seq=[]
        while e.status is Status.RUNNING:
            v=e.view;a=int(scores(v,h).argmax());seq.append(str(a));h=previous(v);e.step(MOVES[a])
        return dict(actions="".join(seq),status=e.status.name)
    for c in changes:
        r=rows[c["geometry"]];rec=recs[c["geometry"]];e=environment(r);h=(None,None);t=c["step"]
        for a in rec["seq"][:t]:v=e.view;h=previous(v);e.step(MOVES[a])
        v=e.view;matches=[]
        for p,path in reverse_walks(v,True):
            if len(path)%2==t%2:continue
            stock=[v.fuel+len(path),v.health+len(path)//2]
            witness=true_witness(e.level.grid,p,stock,r["tier"],e.level.goal)
            if witness is None:continue
            board=[list(s.replace("A",".")) for s in r["grid"]];board[p[1]][p[0]]="A"
            rr=dict(r,grid=["".join(s) for s in board],fuel=stock[0],health=stock[1]);alt=environment(rr)
            ph=(None,None)
            for a in path:
                ph=previous(alt.view);alt.step(MOVES[a])
            assert alt.view==v and ph==h and t%2!=len(path)%2 and alt.status is Status.RUNNING
            q=Teacher(alt.level).scores(alt)
            assert q.tolist()==c["flipped"]
            matches.append(dict(start=p,t=len(path),stock=stock,actions=path,certificate=witness,tail=tail(alt,ph)))
            break
        out.append(dict(geometry=r["geometry"],step=t,prefix=rec["seq"][:t],origin=r["name"],
                   full_actual=c["actual"],full_alternate=c["flipped"],other=matches,
                   reference_tail=tail(e,h) if matches else None))
    save(HERE/"phase-witness.json",dict(examined=len(changes),proved=sum(bool(z["other"]) for z in out),records=out))
    print("phase witnesses",len(changes),sum(bool(z["other"]) for z in out),flush=True)
def wave_history():
    rows={r["geometry"]:r for r in bank("cal")}
    source=json.loads((HERE/"ambiguity.json").read_bytes())["examples"];records=[]
    for ex in source:
        r=rows[ex["geometry"]];p=ex["alternate_start"];stock=ex["alternate_stock"]
        board=[list(s.replace("A",".")) for s in r["grid"]];board[p[1]][p[0]]="A"
        e=environment(dict(r,grid=["".join(s) for s in board],fuel=stock[0],health=stock[1]))
        h=(None,None);diffs=[]
        for i,a in enumerate(ex["alternate_actions"]):
            v=e.view;b=int(scores(v,h).argmax())
            if a!=b:diffs.append([i,b,a])
            h=previous(v);e.step(MOVES[a])
        records.append(dict(geometry=r["geometry"],real_step=ex["real_t"],alternative_step=ex["alternate_t"],mismatches=diffs))
    n=sum(not row["mismatches"] for row in records)
    save(HERE/"wave9-ambiguity.json",dict(examined=len(records),identical_to_frozen_policy=n,records=records))
    print("policy-realized ambiguous histories",n,len(records),flush=True)
if __name__=="__main__":main();wave_history()
