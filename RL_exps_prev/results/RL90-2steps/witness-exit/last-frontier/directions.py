"""Compare target persistence and actual W9 directions along the complete, already labelled training trips."""
from collections import Counter
from base import *
from proof import Physical
def main():
    source=(P/'train-1600.jsonl').read_bytes().splitlines();by={'success':Counter(),'failure':Counter()};details=[]
    for fn in sorted((P/'natural').glob('*.json')):
        z=read(fn);e=Physical(json.loads(source[z['index']]));scheduled={r['t']:r for r in z['records']};seen={};old={};counts=Counter();examples=[]
        for t,a in enumerate(bytes.fromhex(z['actions'])):
            if t>=z['first_both']:
                key=(bytes(e.memory),e.p,e.f,e.hp)
                if t in scheduled:seen[key]=scheduled[t]['data']
                data=seen[key]
                for name in ('reference','bounded','round_reference','round_bounded'):
                    row=data.get(name)
                    if row:
                        counts[name+'_present']+=1;counts[name+'_equals_W9']+=row[7]==a
                        if old.get(name) is not None:
                            counts[name+'_consecutive']+=1;counts[name+'_same_u']+=old[name]==row[0]
                        old[name]=row[0]
                    else:old[name]=None
                r=data.get('reference');s=data.get('bounded')
                topo_action=r[7] if r else a;bounded_action=s[7] if s else a
                if topo_action!=bounded_action:
                    counts['effective_direction_disagreements']+=1
                    if r and not s:counts['strict_abstention_changed_actual_command']+=1
                if r and not s:counts['bounded_abstained_while_topology_had_a_target']+=1
                if r and s and r[7]!=s[7]:
                    counts['direction_disagreements']+=1;counts['W9_follows_topology']+=a==r[7];counts['W9_follows_bounded']+=a==s[7]
                    if len(examples)<6:examples.append(dict(step=t,position=e.p,W9=a,topology=r[7],bounded=s[7],topology_u=r[0],bounded_u=s[0],fuel=e.f,hp=e.hp))
                r=data.get('round_reference');s=data.get('round_bounded')
                if r and s and r[7]!=s[7]:counts['round_direction_disagreements']+=1
            e.move(a)
        assert e.state==z['status'];by[z['group']].update(counts);details.append(dict(index=z['index'],group=z['group'],counts=counts,examples=examples))
    write(P/'direction-audit.json',dict(groups=by,episodes=details));print(by,flush=True)
if __name__=='__main__':main()
