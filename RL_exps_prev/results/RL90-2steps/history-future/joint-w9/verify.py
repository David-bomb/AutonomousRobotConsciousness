"""Independent observation construction, prefix and tail physics, and real-trip replay."""
import argparse,hashlib,importlib,json
from collections import Counter,deque
from banks import P,write
import joint_model as J
advance=importlib.import_module('results.RL90-2steps.belief-rollout.closed-loop-worlds.check_actual').advance
directions=tuple(m.value for m in J.MOVES)
def fields(g,w):
    h=len(g)//w
    def bfs(typ):
        steps={p:0 for p,c in enumerate(g) if c==typ};q=deque(steps)
        while q:
            p=q.popleft();x,y=p%w,p//w
            for dx,dy in directions:
                nx,ny=x+dx,y+dy;b=ny*w+nx
                if not (0<=nx<w and 0<=ny<h) or b in steps or g[b]=='#':continue
                if dx and dy and (g[p+dx]=='#' or g[p+dy*w]=='#'):continue
                steps[b]=steps[p]+1;q.append(b)
        return steps
    return bfs('F'),bfs('R')
def observe(g,w,p,mem,target,dist,f,h,last,moved):
    x,y=p%w,p//w;window=[]
    for j in range(y-1,y+2):
        row=''
        for i in range(x-1,x+2):
            if 0<=i<w and 0<=j<len(g)//w:
                k=i+w*j;mem[k]=g[k];row+=g[k]
            else:row+='#'
        window.append(row)
    memory=tuple(''.join(mem[j:j+w]) for j in range(0,len(g),w))
    return J.core.Observation(memory,tuple(window),(x,y),target%w-x,target//w-y,dist[0].get(p),dist[1].get(p),f,h,last,moved)
def audit_row(r,c):
    z=r['prediction'];v,old=J.core.unpack(r['obs']);w=len(v.memory[0]);p0=v.position[0]+v.position[1]*w
    check=int(hashlib.sha256(('joint verification'+r['id']).encode()).hexdigest(),16)%13==0
    for sha,world in z['worlds'].items():
        g=world['flat'];assert hashlib.sha256(g.encode()).hexdigest()==sha;goal=g.index('B');dist=fields(g,w)
        assert all(m=='?' or m==k for m,k in zip(''.join(v.memory),g))
        assert (dist[0].get(p0),dist[1].get(p0))==(v.fuel_distance,v.repair_distance)
        dx,dy=v.last_move.value if v.moved else (0,0);p1=p0-dx-dy*w
        assert all(i is None or i==d.get(p1) for i,d in zip(old,dist));c['both_gauges']+=1
        assert world['phases']==sorted({a[1]%2 for a in world['matches']})
        for start,t,word in world['matches']:
            p=start[0]+w*start[1];f=v.fuel+t;hp=v.health+t//2;n=0;last=moved=None;prior=(None,None)
            mem=[m if m in 'FR' else '?' for m in g]
            for a in map(int,word):
                o=observe(g,w,p,mem,goal,dist,f,hp,last,moved)
                assert J.w9(o,prior)==a;prior=(o.fuel_distance,o.repair_distance);vpos=p
                p,f,hp,n,status=advance(g,w,p,f,hp,n,a,goal);assert status=='RUNNING';last=J.MOVES[a];moved=p!=vpos;c['prefix_commands']+=1
            assert observe(g,w,p,mem,goal,dist,f,hp,last,moved)==v and prior==old and n==t;c['exact_witnesses']+=1
        handle=J.core.native().open_tail(g.encode(),w,len(v.memory))
        try:
            for tr in world['traces']:
                for key in ('own','alternative'):
                    b=tr[key];aa=bytes.fromhex(b['actions']);assert aa[0]==b['first']==z[key];p=p0;f=v.fuel;hp=v.health;status='RUNNING'
                    n=tr['witness'][1] if tr['witness'] is not None else tr['phase'];assert n%2==tr['phase'];prior=old
                    mem=list(''.join(v.memory));last=v.last_move;moved=v.moved;idx=0
                    for i in range(1,25):
                        if status=='RUNNING':
                            a=aa[idx];idx+=1
                            if check:
                                o=observe(g,w,p,mem,goal,dist,f,hp,last,moved)
                                if i>1:assert J.w9(o,prior)==a;c['recomputed_future_w9']+=1
                            prior=(dist[0].get(p),dist[1].get(p));before=p
                            p,f,hp,n,status=advance(g,w,p,f,hp,n,a,goal);last=J.MOVES[a];moved=p!=before;c['future_commands']+=1
                        if i in (1,8,24):
                            k=(1,8,24).index(i);ok=status=='SUCCESS' or (status=='RUNNING' and J.core.native().tail(handle,p,f,hp,n%2))
                            assert b['ends'][k]==[status,[p%w,p//w],f,hp,n%2] and int(bool(ok))==b['tail'][k]
                            c['checked_horizons']+=1
                    assert idx==len(aa);c['future_paths']+=1
        finally:J.core.native().close_tail(handle)
        c['worlds']+=1
    c['interventions']+=1
def imagined(folder):
    c=Counter()
    for f in sorted((P/folder).glob('*.json')):audit_row(json.loads(f.read_bytes()),c)
    write(P/('verify-'+folder+'.json'),c);print(folder,c,flush=True)
def real():
    maps=[json.loads(l) for i in range(20) for l in (P/'banks'/f'train-{i:02}.jsonl').read_bytes().splitlines()]
    c=Counter()
    for i,row in enumerate(maps):
        ref=json.loads((P/'new-trips'/f'{i:04}.json').read_bytes());assert ref['geometry']==row['geometry']
        w=len(row['grid'][0]);g=''.join(row['grid']);target=g.index('B')
        def replay(aa):
            p=g.index('A');f=row['fuel'];hp=row['health'];n=fr=rp=0;st='RUNNING'
            for a in aa:
                assert st=='RUNNING';q=p;p,f,hp,n,st=advance(g,w,p,f,hp,n,a,target)
                fr+=p!=q and g[p]=='F';rp+=p!=q and g[p]=='R'
            return st,f,hp,n,fr,rp
        scan=bytes.fromhex(ref['scan_actions']);assert len(scan)==ref['scanned']
        at={b['step']:b for b in ref['branches']};p=g.index('A');f=row['fuel'];hp=row['health'];n=0;st='RUNNING'
        board=g.replace('A','.');dist=fields(board,w);mem=[ch if ch in 'FR' else '?' for ch in board];prior=(None,None);last=moved=None;seen=set()
        for t in range(len(scan)+1):
            v=observe(board,w,p,mem,target,dist,f,hp,last,moved);state=(v,prior,n%2)
            if t in at:
                assert (v,prior)==J.core.unpack(at[t]['obs']);c['exact_real_junctions']+=1
            if t==len(scan):
                if ref['scan_end']=='irreversible-footprint-bound':assert sum(k not in '?FR' for k in mem)>39
                if ref['scan_end']=='exact-cycle':assert state in seen
                if ref['scan_end']=='terminal':assert st!='RUNNING'
                break
            seen.add(state);prior=(v.fuel_distance,v.repair_distance);q=p;a=scan[t];p,f,hp,n,st=advance(board,w,p,f,hp,n,a,target)
            last=J.MOVES[a];moved=p!=q
        if ref['baseline'] is None:
            replay(scan);assert not ref['branches'];c['no_offer_prefixes']+=1;continue
        assert ref['branches'];parent=bytes.fromhex(ref['baseline']['actions']);assert parent.startswith(scan)
        for b in [dict(trip=ref['baseline']),*ref['branches']]:
            trip=b['trip'];aa=bytes.fromhex(trip['actions']);expected=tuple(trip[k] for k in ('status','fuel','hp','steps','refuels','repairs'))
            assert replay(aa)==expected and expected[0]!='RUNNING';c['real_complete_trips']+=1;c['real_commands']+=len(aa)
            if 'step' in b:
                t=b['step'];assert aa[:t]==parent[:t] and parent[t]==b['own'] and aa[t]==b['alternative'] and aa[t]!=parent[t]
                c['real_alternatives']+=1
    write(P/'verify-new-real.json',c);print(c,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('historical','supplement','new-scores','real'));m=a.parse_args().mode
    real() if m=='real' else imagined(m)
