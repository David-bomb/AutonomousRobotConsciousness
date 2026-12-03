"""Package the full source pool and verify both terminal outcomes on every legacy paired change."""
import json,zipfile
from collections import Counter
from banks import P,DIP,write,sha
from collect import HIST,OLD,BEL,pc,core,physical_step
from verify import advance
def read(p):return json.loads(p.read_bytes())
def encoded(d):return (json.dumps(d,separators=(',',':'))+'\n').encode()
def one(r,row,aa,bb):
    predicted=r['prediction'];t=r['step'];assert row['geometry']==r['geometry']
    assert bb[:t]==aa[:t] and (aa[t],bb[t])==(predicted['own'],predicted['alternative'])
    e=pc.env(row);old=(None,None)
    for a in aa[:t]:old=physical_step(e,a)
    v,h=core.unpack(r['obs']);assert e.view==v and old==h
    def replay(path):
        g=''.join(row['grid']);w=len(row['grid'][0]);p=g.index('A');goal=g.index('B');f=row['fuel'];hp=row['health'];n=0;status='RUNNING'
        for a in path:
            assert status=='RUNNING';p,f,hp,n,status=advance(g,w,p,f,hp,n,a,goal)
        assert status!='RUNNING';return status
    assert (replay(aa),replay(bb))==(r['parent'],r['changed'])
    return dict(step=t,parent=aa.hex(),alternative=bb.hex(),terminal=[r['parent'],r['changed']])
def main():
    files=sorted((P/'historical').glob('*.json'));extras=sorted((P/'supplement').glob('*.json'));assert len(files)==129 and len(extras)==6
    byid={r['id']:r for r in read(BEL/'ordinary-labelled-train.json')};cold={r['name']:r for r in map(json.loads,(OLD/'causal.jsonl').read_bytes().splitlines())}
    src=DIP/'results/RL90-2steps/belief-rollout/closed-loop-worlds/actual-traces.zip'
    dest=P/'legacy-sources.zip';seen=set();counts=Counter()
    with zipfile.ZipFile(src) as source,zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as out:
        def attach(path,data):
            if path not in seen:
                info=zipfile.ZipInfo(path,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
                out.writestr(info,data,compresslevel=4);seen.add(path)
        for f in files:
            r=read(f);i,j=map(int,r['id'].split('-'));key=f'{i:05}.json';row=json.loads(source.read('maps/'+key))
            parent=json.loads(source.read('parent/'+key));branch=json.loads(source.read('causal/'+key))['branches'][j];t=r['step']
            aa=bytes.fromhex(parent['actions']);bb=aa[:t]+bytes.fromhex(branch['actions'])
            trip=one(r,row,aa,bb);counts.update(historical=1,parent_ticks=len(aa),alternate_ticks=len(bb))
            attach('maps/'+row['geometry']+'.json',encoded(row));attach('trips/'+f.name,encoded(trip));attach('ordinary/'+f.name,encoded(byid[r['id']]))
            attach('proposals/'+f.name,(OLD/'proposal-records'/f.name).read_bytes());attach('pools/'+f.name,(HIST/'external'/f.name).read_bytes())
        for f in extras:
            r=read(f);name,j=r['id'].rsplit('-',1);source=read(OLD/'causal-trips'/(name+'.json'));row=cold[name];branch=source['branches'][int(j)]
            aa=bytes(map(int,source['baseline']['actions']));bb=bytes(map(int,branch['trip']['actions']))
            trip=one(r,row,aa,bb);counts.update(supplement=1,parent_ticks=len(aa),alternate_ticks=len(bb))
            attach('maps/'+row['geometry']+'.json',encoded(row));attach('trips/'+f.name,encoded(trip))
            attach('ordinary/'+f.name,encoded(branch['event']));attach('pools/'+f.name,(OLD/'observations-causal'/(branch['event']['key']+'.json')).read_bytes())
    write(P/'verify-legacy-real.json',dict(counts=counts,archive=sha(dest),original_archive=sha(src),members=len(seen)))
    print('legacy actual replay',counts,flush=True)
if __name__=='__main__':main()
