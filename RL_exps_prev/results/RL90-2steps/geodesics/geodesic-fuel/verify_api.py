from collections import Counter
import json
import numpy as np
from common import HERE,read,write,q9,env,step,restore,MOVES
from controller import load
from search import joint
from tiny import graph,dist

def certificates():
    counts=Counter();examples=[];geoms=set()
    for file in sorted((HERE/'supervision').glob('*.json')):
        sup=read(file)
        if not sup['rows']:continue
        training=read(HERE/'train'/file.name);states={z['step']:z for z in training['states']}
        for r in sup['rows'][:3]:
            z=states[r['step']];v=restore(z['view']);prior=tuple(z['previous']);matrix,paths,all_open=joint(v,prior,1000,2)
            x,y=v.position;dx,dy=v.last_move.value if v.moved else (0,0);previous=x-dx,y-dy;goal=x+v.dx,y+v.dy
            for a,data in enumerate(matrix):
                if data[0]!=1:continue
                mask=all_open[a];grid=[]
                for yy,line in enumerate(v.memory):
                    chars=[]
                    for xx,c in enumerate(line):
                        assert c=='?' or (c!='#')==bool(mask[yy,xx]);chars.append(('.' if c=='?' else c) if mask[yy,xx] else '#')
                    grid.append(''.join(chars))
                assert mask[goal[1],goal[0]]
                g=graph(grid);gs={c:[(xx,yy) for yy,line in enumerate(grid) for xx,k in enumerate(line) if k==c] for c in 'FR'}
                df,dr=dist(g,gs['F']),dist(g,gs['R']);assert (df[v.position],dr[v.position])==(v.fuel_distance,v.repair_distance)
                if prior[0] is not None:assert df[previous]==prior[0]
                if prior[1] is not None:assert dr[previous]==prior[1]
                pos=v.position
                for action in paths[a]:pos=dict(g[pos])[action]
                assert pos in gs['F'] and paths[a][0]==a and len(paths[a])==v.fuel_distance
                geoms.add(sup['geometry']);counts['physical_snapshot_certificates']+=1
                if len(examples)<12:examples.append(dict(name=sup['name'],step=r['step'],position=v.position,previous_position=previous,
                    gauge=[v.fuel_distance,v.repair_distance],previous=prior,action=a,path=paths[a],public_memory=v.memory,completed_grid=grid,
                    true_on_original=a in z['truth']))
            counts['physical_snapshot_queries']+=1
        if len(geoms)>=50:break
    counts['geometries']=len(geoms);write(HERE/'certificate-examples.json',examples);return counts

def main():
    fixed=read(HERE/'freeze.json');winner=fixed['winner'];agent=load();count=certificates()
    for stage in ('hold-1','hold-2'):
        rows=[json.loads(v) for v in (HERE/(stage+'.jsonl')).read_bytes().splitlines()]
        for i,row in enumerate(rows):
            record=read(HERE/('trips-'+stage)/(row['name']+'.json'));trip=record['routes'][record['chosen'][winner]]
            # Every changed decision on the selected route is checked through the actual public API.
            selected={z['step'] for z in trip['events']};ordinary_limit=24 if i<8 else 1
            bound=max([ordinary_limit,*selected]);e=env(row);pair=(None,None);agent.reset()
            for t,ch in enumerate(trip['actions'][:bound],1):
                v=e.view
                if t<=ordinary_limit:
                    ordinary=agent.scores(v);explicit=agent.scores(v,pair)
                    assert np.array_equal(ordinary,explicit) and int(explicit.argmax())==int(ch)
                    count['ordinary_and_explicit']+=1;count['held_initials']+=t==1
                elif t in selected:assert int(agent.scores(v,pair).argmax())==int(ch)
                if t in selected:count['verified_interventions']+=1
                pair=step(e,int(ch))
    write(HERE/'api-audit.json',dict(mode=winner,counts=count));print('public API and certificates',count,flush=True)
if __name__=='__main__':main()
