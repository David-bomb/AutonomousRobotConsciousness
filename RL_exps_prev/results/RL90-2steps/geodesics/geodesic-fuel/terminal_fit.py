from collections import Counter,defaultdict
from common import HERE,read,write,sha
from ranking import fit_head

def main():
    files=sorted((HERE/'terminal').glob('*.json'));by=defaultdict(list);counts=Counter();seen={};examples=[]
    for p in files:
        r=read(p);name=r['name']
        if name not in seen:seen[name]={z['step']:z for z in read(HERE/'supervision'/(name+'.json'))['rows']}
        g=seen[name][r['step']];opts=sorted(map(int,r['trips']));winners=[a for a in opts if r['trips'][str(a)]['outcome']=='SUCCESS']
        native=r['trips'][str(r['own'])]['outcome']=='SUCCESS';counts['states']+=1;counts['trips']+=len(opts)
        counts['terminal_actions']+=sum(len(x['actions']) for x in r['trips'].values());counts['gradient_ambiguous']+=len(r['actual_down'])>1
        if 0<len(winners)<len(opts):
            counts['discriminating_states']+=1;counts['rescuable']+=not native;counts['losable']+=native
            counts['pairs']+=len(winners)*(len(opts)-len(winners));examples.append([name,r['step'],r['own'],r['actual_down'],winners])
        by[name].append(dict(true=winners,walk=opts,simple=opts,x=g['x']))
    initial=HERE/'weights-geometry.json'
    if not initial.exists():initial.write_bytes((HERE/'weights.json').read_bytes())
    out=read(initial);records=[dict(rows=z) for z in by.values()]
    out['terminal']=fit_head(records,True,671891) if counts['pairs']>=8 and len(by)>=4 else out['joint']
    write(HERE/'weights.json',out);write(HERE/'terminal-fit.json',dict(counts=counts,maps=len(by),examples=examples,
        files={p.name:sha(p) for p in files},head_pairs=out['terminal']['pairs'],fallback=counts['pairs']<8 or len(by)<4))
    print('terminal model',counts,len(by),flush=True)
if __name__=='__main__':main()
