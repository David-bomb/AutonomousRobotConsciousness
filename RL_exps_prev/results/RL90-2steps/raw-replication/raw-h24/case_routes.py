"""Describe station contacts and the first divergent physical decision on all outcome-changing maps."""
from common_run import *
from audit import graph
def main():
    primary=read(P/'primary-results.json');cases=[]
    for kind in ('gain','loss'):
        for ref in primary['combined']['raw_vs_w9'][kind]:
            bank=ref['bank'];i=ref['index'];row=json.loads((P/'banks'/(bank+'.jsonl')).read_bytes().splitlines()[i])
            full=read(P/('physical-'+bank)/f'{i:03}.json')['arms'];single=read(P/('single-'+bank)/f'{i:03}.json')['arms']['one']
            grid=''.join(row['grid']);w=len(row['grid'][0]);to,df,dr=graph(grid.replace('A','.'),w);routes={}
            for m,z in {**full,'one':single}.items():
                p=grid.index('A');contacts=[];visited=set()
                for t,a in enumerate(bytes.fromhex(z['actions']),1):
                    q=to[p][a]
                    if q!=p and grid[q] in 'FRB' and grid[q] not in visited:
                        contacts.append(dict(type=grid[q],t=t,position=[q%w,q//w]));visited.add(grid[q])
                    p=q
                routes[m]=dict(end=z['status'],steps=z['state'][4],unique_first_contacts=contacts,interventions=[e['t'] for e in z['edits']])
            first=full['raw-H24']['edits'][0];x,y=first['position'];p=y*w+x;ob=first['observation'];a=first['action'];b=first['own']
            cases.append(dict(transition=kind,bank=bank,index=i,tier=row['tier'],geometry=row['geometry'],step=first['t'],position=[x,y],stocks=[ob['fuel'],ob['health']],
                previous_FR=ob['pair'],FR=[df[p],dr[p]],own=b,alternative=a,FR_after_own=[df[to[p][b]],dr[to[p][b]]],FR_after_alternative=[df[to[p][a]],dr[to[p][a]]],routes=routes))
    write(P/'case-routes.json',dict(cases=cases,method='Post-primary only. Exact physical grid used by this diagnosis of previously sealed successes/losses, never by a real controller. Earliest contact of each type per true path.'))
if __name__=='__main__':main()
