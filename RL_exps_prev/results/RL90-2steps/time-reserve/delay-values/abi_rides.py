"""Prospective evaluation. Each ordinary controller starts a real independent canonical environment."""
import argparse,json,os
from banks_delay import HERE,lines,digest
from physical_delay import base,env,MOVES,Status
from entry_delay import load
def trip(row,controller):
    environment=env(row);previous=(None,None);actions=bytearray();changes=[]
    while environment.status==Status.RUNNING:
        view=environment.view;original=int(base(view,previous).argmax())
        action=original if controller is None else int(controller.scores(view).argmax())
        if action!=original:changes.append([environment.steps,original,action,view.fuel,view.fuel_distance,view.health,view.repair_distance])
        previous=view.fuel_distance,view.repair_distance;actions.append(action);environment.step(MOVES[action])
    return dict(outcome=environment.status.name,length=environment.steps,actions=actions.hex(),changes=changes,fuel=environment.fuel,health=environment.health,refuels=environment.refuels,repairs=environment.repairs)
def main():
    args=argparse.ArgumentParser();args.add_argument('bank',choices=('first','second'));args.add_argument('offset',type=int);args.add_argument('stride',type=int);p=args.parse_args()
    frozen=HERE/'freeze.json';selection=json.loads((HERE/'selection.json').read_bytes());assert selection['freeze']==digest(frozen)
    root=HERE/('runs-student-'+p.bank);root.mkdir(exist_ok=True);rows=lines(HERE/(p.bank+'-maps.jsonl'));controllers={'wave9':None,'zero':load((HERE/'zero-selection.json').read_bytes()),'dense':load((HERE/'selection.json').read_bytes())}
    order=[i+25*((t+i)%4) for i in range(25) for t in range(4)]
    for i in order[p.offset::p.stride]:
        dest=root/f'{i:03}.json'
        if dest.exists():continue
        row=rows[i];trips={n:trip(row,controller) for n,controller in controllers.items()};tmp=dest.with_suffix('.partial')
        tmp.write_text(json.dumps(dict(index=i,geometry=row['geometry'],tier=row['tier'],family=row['family'],trips=trips,entry='entry_delay.load(selection).scores(view)',freeze=selection['freeze']),separators=(',',':')));os.replace(tmp,dest)
        if i%25==0:print(p.bank,i,{n:t['outcome'] for n,t in trips.items()},flush=True)
if __name__=='__main__':main()
