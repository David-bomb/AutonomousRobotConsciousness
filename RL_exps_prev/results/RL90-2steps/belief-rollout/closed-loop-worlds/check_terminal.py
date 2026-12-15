"""Independently verify every long synthetic physical path and its recurrence certificate."""
import argparse,hashlib,json
from collections import Counter
from core import HERE,Observation,MOVES,decide,unpack,save
from check_hyp import fields,local
from check_actual import advance
import analysis as A
def audit(pilot_cycles=False):
    cc={c['id']:c for c in A.read('public.json')};counts=Counter();by=Counter();terminal=Counter()
    folder='terminal-pilot' if pilot_cycles else 'terminal-full';short_folder='pilot' if pilot_cycles else 'predictions'
    for path in sorted((HERE/folder).glob('*.json')):
        r=json.loads(path.read_bytes());c=cc[r['id']];v,pair=unpack(c['obs']);short=A.read(short_folder+'/'+r['id']+'.json');w=len(v.memory[0]);h=len(v.memory)
        if pilot_cycles and not any(t['cycle_start'] is not None for z in r['worlds'] for t in z['traces']):continue
        sampled=int(hashlib.sha256(('terminal-check'+r['id']).encode()).hexdigest()[:8],16)%31==0
        if pilot_cycles:sampled=True
        counts['branches']+=1
        for world,s0 in zip(r['worlds'],short['worlds']):
            g=s0['flat'];assert world['geometry']==hashlib.sha256(g.encode()).hexdigest()
            df,dr=fields(g,w);goal=g.index('B');counts['worlds']+=1
            for tr,ref in zip(world['traces'],s0['traces']):
                if pilot_cycles and tr['cycle_start'] is None:continue
                aa=bytes.fromhex(tr['actions']);p=v.position[0]+v.position[1]*w;f=v.fuel;hp=v.health;phase=tr['phase'];n=phase;prior=pair;last=v.last_move;moved=v.moved;mem=list(''.join(v.memory))
                status='RUNNING';cycle=tr['cycle_start'];initial=None
                def obs_here():
                    window=local(g,w,p,mem);memory=tuple(''.join(mem[y*w:(y+1)*w]) for y in range(h))
                    return Observation(memory,window,(p%w,p//w),goal%w-p%w,goal//w-p//w,df[p],dr[p],f,hp,last,moved)
                for i,a in enumerate(aa):
                    assert status=='RUNNING'
                    if sampled or cycle is not None:
                        obs=obs_here()
                        if i==cycle:initial=(obs,prior,n%2)
                        if sampled and i:assert decide(obs,prior)==a;counts['recomputed_w9_actions']+=1
                    assert i or a==tr['first'];prior=(df[p],dr[p]);old=p;p,f,hp,n,status=advance(g,w,p,f,hp,n,a,goal);last=MOVES[a];moved=p!=old
                    if status=='LIMIT' and n<8*w*h+phase:status='RUNNING'
                    if status=='RUNNING' and n>=8*w*h+phase:status='LIMIT'
                if cycle is not None:
                    assert 0<cycle<len(aa) and status=='RUNNING' and initial==(obs_here(),prior,n%2);status='CYCLE';counts['cycles']+=1
                assert status==tr['status'] and int(status=='SUCCESS')==tr['success'] and [p%w,p//w]==tr['final_position'] and f==tr['final_f'] and hp==tr['final_hp']
                counts['physical_actions']+=len(aa);counts['paths']+=1;terminal[status]+=1
                by[f'{("own" if tr["first"]==c["own"] else "alternative")}:{ref["tail"][0]},{ref["tail"][3]},{tr["success"]}']+=1
    save(HERE/('pilot-cycle-audit.json' if pilot_cycles else 'terminal-audit.json'),dict(counts=counts,status=terminal,immediate_then_H24_then_finish=by));print(dict(counts),dict(terminal),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot-cycles',action='store_true');audit(p.parse_args().pilot_cycles)
