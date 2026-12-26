"""Summarize map-paired physical completions, preserving witness identifiers and all failed changes."""
import argparse,json
from collections import Counter
from banks_delay import HERE,save
def results(path):
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('*.json'))];return rows
def summary(rows):
    if not rows:return {}
    out={};base='wave9'
    for arm in rows[0]['trips']:
        rr=[];wins=[];loss=[];ed=0;changed=0;tiers={};cases={};lengths=[]
        for r in rows:
            trips=r['trips'];p=trips[base];t=trips[arm];b=p['outcome']=='SUCCESS';a=t['outcome']=='SUCCESS';ch=t['changes'];ed+=len(ch);changed+=bool(ch);lengths.append(t['length']);rr.append(a)
            tier=tiers.setdefault(r['tier'],[0,0,0,0]);tier[0]+=1;tier[1]+=a;tier[2]+=a and not b;tier[3]+=b and not a
            if a!=b:
                (wins if a else loss).append(r['index']);cases[str(r['index'])]=dict(geometry=r['geometry'],tier=r['tier'],family=r['family'],parent=p['outcome'],child=t['outcome'],first_change=ch[0] if ch else None,parent_length=p['length'],child_length=t['length'])
        out[arm]=dict(finish=sum(rr),total=len(rows),gains=wins,losses=loss,changed_maps=changed,changed_actions=ed,tiers=tiers,paired_cases=cases,average_length=sum(lengths)/len(lengths),maximum_length=max(lengths))
    return out
def main():
    a=argparse.ArgumentParser();a.add_argument('folder');p=a.parse_args();rows=results(HERE/('runs-'+p.folder));res=summary(rows);save(HERE/(p.folder+'-results.json'),res);print(len(rows),{n:(x['finish'],len(x['gains']),len(x['losses'])) for n,x in res.items()})
if __name__=='__main__':main()
