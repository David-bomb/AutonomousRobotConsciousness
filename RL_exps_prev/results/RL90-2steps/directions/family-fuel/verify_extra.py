"""Independent original-physics replay of paired prefixes, 400 full starts and the exploratory 200."""
import argparse,json
from collections import Counter
from banks import HERE,SOURCE,lines,save,digest
from physical import env,MOVES
from paired_routes import clone
from verify_routes import replay
from data import logs
def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['source','critical','rise']);kind=p.parse_args().kind;src=HERE/{'source':'source-starts.jsonl','critical':'critical-routes.jsonl','rise':'rise-check-routes.jsonl'}[kind];maps=lines(SOURCE);rows=lines(src);logged=logs() if kind=='critical' else {};n=Counter();changes=Counter();witness=[]
    for r in rows:
        i=r['index'];m=maps[i];assert m['geometry']==r['geometry'];e=env(m)
        if kind=='critical':
            for b in bytes.fromhex(logged[i]['base']['actions'])[:r['step']]:e.step(MOVES[b])
        routes=r['routes'] if kind=='critical' else r['trips'];base=routes['parent']
        for name,d in routes.items():
            first,edits=replay(m,d,None if name=='parent' else base,clone(e));n[name]+=1
            for _,a,b in edits:changes[f'{name} / {a} -> {b}']+=1
            if first and (d['outcome']=='SUCCESS')!=(base['outcome']=='SUCCESS'):
                witness.append(dict(index=i,geometry=r['geometry'],arm=name,kind=r.get('kind',kind),prefix_step=r.get('step',0),parent=base['outcome'],candidate=d['outcome'],first=first))
    save(HERE/(kind+'-full-audit.json'),dict(source=digest(src),replayed=dict(n),override_deltas=dict(changes),terminal_change_witnesses=witness));print(kind,'audit',n,'flips',len(witness),flush=True)
if __name__=='__main__':main()
