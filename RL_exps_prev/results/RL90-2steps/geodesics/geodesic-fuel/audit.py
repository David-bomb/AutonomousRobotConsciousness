"""Independent integer simulator, full route ledger, and post-run verification of first divergences."""
from collections import Counter,defaultdict
import hashlib,json
from common import HERE,RUN,sha,read,write,MOVES
from tiny import graph,dist,INF

def geometry(grid):
    lines=tuple(''.join('#' if c=='#' else '.' for c in line) for line in grid);forms=[]
    for _ in range(4):forms.extend(('\n'.join(lines),'\n'.join(lines[::-1])));lines=tuple(map(''.join,zip(*lines[::-1])))
    return hashlib.sha256(min(forms).encode()).hexdigest()

class Ledger:
    def __init__(self,row):
        self.grid=row['grid'];self.initial=row['fuel'],row['health'];self.limit=len(self.grid)*len(self.grid[0])*8
        self.points={s:[(x,y) for y,line in enumerate(self.grid) for x,c in enumerate(line) if c==s] for s in 'ABFR'}
        self.g=graph(self.grid);self.next={p:dict(z) for p,z in self.g.items()}
        self.df=dist(self.g,self.points['F']);self.dr=dist(self.g,self.points['R']);self.dg=dist(self.g,self.points['B'])
    def replay(self,actions,keep=()):
        keep=set(keep);p=self.points['A'][0];f,h=self.initial;status='RUNNING';first=None;services=set();snap={};prior=[None,None]
        for t,action in enumerate(actions,1):
            assert status=='RUNNING';a=int(action);q=self.next[p][a];gauges=[self.df[p],self.dr[p]]
            if t in keep:snap[t]=dict(position=list(p),stock=[f,h],previous=prior,gauge=gauges,wave_after=[self.df[q],self.dr[q]],goal=self.dg[p],action=a)
            p=q;prior=gauges;c=self.grid[p[1]][p[0]];f=100 if c=='F' else f-1;h=100 if c=='R' else h-(t%2==0)
            if c in 'FR':first=first or [t,c];services.add(c)
            if c=='B':status='SUCCESS'
            elif f==0:status='EMPTY'
            elif h==0:status='BROKEN'
            elif t==self.limit:status='LIMIT'
        return dict(end=[list(p),f,h],outcome=status,first=first,both=len(services)==2,steps=len(actions)),snap

def main():
    fr=read(HERE/'freeze.json');assert all(sha(HERE/k)==v for k,v in fr['files'].items()) and all(sha(RUN/k)==v for k,v in fr['parents'].items())
    bank=read(HERE/'banks.json');past=set((HERE/'excluded-geometry.txt').read_text().split());assert len(past)==bank['exclusions'] and sha(HERE/'excluded-geometry.txt')==bank['excluded_sha']
    totals=Counter();train=set();panels=defaultdict(Counter);term=read(HERE/'terminal-fit.json');term_by=defaultdict(list);fits=read(HERE/'fit-manifest.json')['records']
    for f,checksum in term['files'].items():
        file=HERE/'terminal'/f;assert sha(file)==checksum;r=read(file);term_by[r['name']].append(r)
    for name,g,old in read(HERE/'train-order.json'):
        rec=read(HERE/'train'/(name+'.json'));assert rec['geometry']==g==geometry(rec['row']['grid']) and g not in train;train.add(g)
        ledger=Ledger(rec['row']);meta,states=ledger.replay(rec['actions'],(r['step']+1 for r in rec['states']))
        assert rec['outcome']==meta['outcome'] and rec['end']==meta['end'] and rec['first']==([meta['first']] if meta['first'] else [])
        for z in rec['states']:
            s=states[z['step']+1];p=tuple(s['position']);assert z['wave9']==s['action'] and z['previous']==s['previous']
            truth={a for a,q in ledger.next[p].items() if ledger.df[q]==ledger.df[p]-1}
            assert set(z['truth'])==truth and z['view'][5:7]==s['gauge']
        totals['native_training_episodes']+=1;totals['native_training_steps']+=meta['steps'];totals['training_observed_states']+=len(rec['states'])
        sup=HERE/'supervision'/(name+'.json');assert sha(sup)==fits[sup.name];panels['prior' if old else 'additional'].update(read(sup)['counts'])
        for branch in term_by[name]:
            t=branch['step'];assert rec['actions'][t]==str(branch['own'])
            for a,trip in branch['trips'].items():
                assert trip['actions'].startswith(a);d,_=ledger.replay(rec['actions'][:t]+trip['actions'])
                assert trip['outcome']==d['outcome'] and trip['end']==d['end'] and trip['total_steps']==d['steps']
                totals['terminal_branches']+=1;totals['terminal_actions_after_prefix']+=len(trip['actions'])
    seen=set();safe=defaultdict(list);changed={}
    for stage in ('pick','hold-1','hold-2'):
        path=HERE/(stage+'.jsonl');assert sha(path)==bank['banks'][stage]['sha'];rows=[json.loads(x) for x in path.read_bytes().splitlines()]
        hashes={r['geometry'] for r in rows};assert len(hashes)==100 and not hashes&(past|seen|train) and set(Counter(r['tier'] for r in rows).values())=={25};seen.update(hashes)
        summary=read(HERE/(stage+'-summary.json'));changed[stage]={k:v['changes'] for k,v in summary['modes'].items()}
        for row in rows:
            r=read(HERE/('trips-'+stage)/(row['name']+'.json'));assert r['geometry']==geometry(row['grid']) and r['native']==[row['fuel'],row['health']]
            ledger=Ledger(row);base=r['routes'][r['chosen']['wave9']];indexes={z['events'][0]['step'] for z in r['routes'].values() if z['events']}
            _,base_snap=ledger.replay(base['actions'],indexes)
            for key,trip in r['routes'].items():
                assert hashlib.sha256(trip['actions'].encode()).hexdigest()==key
                meta,snaps=ledger.replay(trip['actions'],[z['step'] for z in trip['events']]);assert all(meta[k]==trip[k] for k in meta)
                for z in trip['events']:
                    s=snaps[z['step']];assert all(z[k]==s[k] for k in ('position','stock','previous','gauge')) and s['wave_after']==z['observed_next'] and s['action']==z['chosen']
                totals[stage+'_physical_routes']+=1;totals[stage+'_route_actions']+=trip['steps']
            for mode,key in r['chosen'].items():
                trip=r['routes'][key];totals[stage+'_policy_episodes']+=1
                if not trip['events'] or mode not in ('safe-01','safe-rank-01','simple-0','joint-0'):continue
                z=trip['events'][0];base_at=base_snap[z['step']];fuel=z['stock'][0]
                assert base_at['action']==z['wave9'] and base_at['wave_after'][0]>fuel-1 and base_at['goal']>fuel and base['outcome']!='SUCCESS'
                safe[stage+'/'+mode].append(dict(name=row['name'],step=z['step'],fuel=fuel,baseline_next_f=base_at['wave_after'][0],
                    true_goal=base_at['goal'],baseline_outcome=base['outcome'],candidate_outcome=trip['outcome']))
    write(HERE/'audit.json',dict(counts=totals,training_panels=panels,excluded=len(past),independent_native_banks=len(seen),safe=safe));write(HERE/'changed-actions.json',changed)
    print('audited',totals,flush=True)
if __name__=='__main__':main()
