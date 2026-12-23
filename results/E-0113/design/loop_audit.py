"""Post hoc diagnostic on previously released A and M1 tapes. No model call and no training."""
from collections import Counter
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import scope113 as s

PINS=[["course-96201","deee6a8b88de3f55d8f2afc8c38727b6df79836406e7a2d7fcf43f3c87f20160","0daa034bbfb4f8d2e4708d1b04df438f26571115db9af8c3c02f4b6c0de11d47","72884e749b6c26f17b5f5941f677e96dcd59d3d2cb9d77c1428ef81e1b25fd8a","4a4a4d80411225713e780d5870d818679b648ec372893473e7afb3c4e689a84e","2f86bbe7590a51338816a9f1e65562352c0ee97567925cba01dbff3d00f7f9c5","d3a673df3519aa2910d10e986db8d179447116afff8d69a661cd7ec53528a6a6"],["course-96202","655cc820f196ce5bab3ef8b2467289e97cf19bea9c4b03b8f194a0d50079c3db","1f5f185419232b60751534b96f3640eff31ef56d1cc90a7abaf4e27e0f2bea11","0d817eff61c89474dff7f3f4ad19b2c8bf7ddbb93faec453383f9a946e2d997f","f436409268257ba3eb817f1f62d38777a164ab510bf3f3ae9e5d0e4c5c9560d5","3496b31ff3d3393c3b6f345109467091357d361a12af348af28580c8db326631","feb8cd25cd4d5c2aee33e21e382e2b49559633a2a1a5ed2b4f6af7e860bcdcf0"],["course-96203","ebd6636036fd6ea39ba93f551324c761b96fe5bbc37b0317cbe1e6760c0dd1c2","7c991e6f0d24c32b5bca5f3ab522c322beb6702d6f9d7628d77a70ecfb653bb8","9d06fbaab2716e09905d285da5520794acd1ad5fcba94dccce5af8b2772a666a","17d952ee66103ff39f696963cdf53919eaebe72429a75c0fb0bc54b79428f93f","92f99e0d27bff26314c29b331d7ee71cd18096c3942986cd65306546d9a65b7c","f0907a45abecb7b93121232840bbe3251184e98dbd98f613a3f42bbe273471bf"]]
SERIES='ac7b5325f7728469d114eb00fc12e93a827538cb3e6d1ea806f8bb2692a5e704'
OFF=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def walk(level,trip,diag):
    grid=level['grid']
    h,w=len(grid),len(grid[0])
    def inside(x,y):
        return 0<=x<w and 0<=y<h
    def wall(x,y):
        return not inside(x,y)or grid[y][x]=='#'
    pos,=[(i,j) for j,row in enumerate(grid)for i,c in enumerate(row)if c=='A']
    previous=direction=moved=None
    known={(i,j)for j,row in enumerate(grid)for i,c in enumerate(row)if c in 'FR'}
    visited={pos}
    seen={}
    stats=Counter(trips=1,commands=trip['steps'],won=int(trip['success']))
    first=None
    collision=None
    log=[]
    commands=trip['commands']
    for t,ch in enumerate(commands):
        x,y=pos
        # All cells used for degree/validity are within the current window.
        known.update((x+i,y+j)for i,j in ((0,0),*OFF)if inside(x+i,y+j))
        state=(pos,len(known),direction,moved)
        if state in seen:
            s.check(commands[seen[state]]==ch,'different choices at a repeated observation')
            if first is None:
                first=t
                period=t-seen[state]
                stats['cycle_trips']=1
                stats['cycle_'+(str(period)if period<=2 else 'longer')]=1
                stats['commands_from_repeat']=len(commands)-t
                s.check(commands[t:]==commands[t-period:-period],'period mismatch')
        else:
            seen[state]=t
        def reason(u,v):
            if not inside(x+u,y+v):
                return 'border'
            target=wall(x+u,y+v)
            if not u*v:
                return 'axis_wall'if target else None
            side=wall(x+u,y)or wall(x,y+v)
            return ('diagonal_both' if target and side else 'diagonal_target' if target
                    else 'diagonal_side'if side else None)
        a=int(ch)
        u,v=OFF[a]
        new=x+u,y+v
        degree=sum(reason(*step)is None for step in OFF)
        fail=reason(u,v)
        action=('hit' if fail else 'return_only'if new==previous and degree==1
                else 'return_with_choice'if new==previous else 'other_seen'if new in visited else 'new')
        log.append((state,degree,action,grid[y][x] in 'FR'))
        if first is None:
            stats['before_repeat']+=1
            stats['before_'+action]+=1
            if grid[y][x]in 'FR':
                stats['from_station_'+action]+=1
            if degree==1 and previous is not None:
                stats['dead_end_after_entry']+=1
            if degree>1 and previous is not None:
                stats['other_exit_possible']+=1
        stats[action]+=1
        direction=ch
        moved=fail is None
        if moved:
            previous=pos
            pos=new
            visited.add(new)
        else:
            stats['hit_'+fail]+=1
            if collision is None:
                collision=t
                stats['collision_trips']=1
                stats['first_'+fail]=1
                stats['commands_after_first_hit']=len(commands)-t-1
                stats['trips_with_next_after_hit']=int(t+1<len(commands))
                stats['same_next_command_after_hit']=int(t+1<len(commands) and commands[t+1]==ch)
    r=diag['repeated_input']
    s.check((first is None)==(r is None) and not diag['inconsistent_actions'] and
            (first is None or first==r['begin']+r['period'] and r['period']==period),'observation identity')
    s.check(trip['steps']==len(commands) and trip['bumps']==stats['hit']==diag['bumps'] and
            diag['revisited']==sum(stats[k]for k in ('return_only','return_with_choice','other_seen'))
            and bool(trip['success'])==(grid[pos[1]][pos[0]]=='B'),'movement mismatch')
    stats['collision_and_repeat']=int(collision is not None and first is not None and first>collision)
    return stats,log


def analyze(levels,prior,tapes,review):
    out={}
    for name,level in levels.items():
        m=review[name]
        a,b=prior[name],tapes[name]
        before,l=walk(level,a,m['archived'])
        after,r=walk(level,b,m['current'])
        k=str(int(a['success']))+str(int(b['success']))
        s.check(k==m['pair'],'outcome')
        delta=Counter(trips=1)
        for i,(u,v) in enumerate(zip(a['commands'],b['commands'])):
            s.check(l[i][:2]==r[i][:2] and l[i][3]==r[i][3],'different observations before first split')
            if u!=v:
                delta.update(split=1,at_start=int(i==0),on_station=int(l[i][3]))
                delta['degree_'+str(l[i][1])]+=1
                delta['M1_'+l[i][2]]+=1
                delta['A_'+r[i][2]]+=1
                delta[l[i][2]+'__'+r[i][2]]+=1
                break
        else:
            delta['identical'if a['commands']==b['commands']else 'prefix_only']+=1
        for key in ('all',k):
            totals=out.setdefault(key,dict(M1=Counter(),A=Counter(),first_choice=Counter()))
            totals['M1'].update(before)
            totals['A'].update(after)
            totals['first_choice'].update(delta)
    s.check(out['all']['M1']['trips']==100 and out['all']['M1']['won']==50,'reference')
    return out


def main(key):
    code=s.sources('design/loop_audit','design/diagnose')
    plan=dict(series=SERIES,code=code,participants=PINS,m1=s.M1_SHA,labels=s.LABEL_SHA,dev=s.DEV_SHA)
    s.check(s.sha(s.pack(plan))==key,'registration')
    f=s.HERE/'reports/series-a.json'
    s.check(s.digest(f)==SERIES,'A series')
    course=s.read(f)
    levels={v['name']:v for v in map(json.loads,s.data(s.DEV).splitlines())}
    archive={v['name']:v for v in json.loads(s.data(s.M1))}
    s.check(len(archive)==len(levels)==100 and archive.keys()==levels.keys(),'roster')
    result={}
    for pins,member in zip(PINS,course['members'],strict=True):
        label,reg,complete,nom,outcome,proof,digest=pins
        d=s.HERE/'scores'/label
        g=s.HERE/'reports'/('diagnose-'+label+'.json')
        s.check(label==member['id']and reg==member['reg']and complete==member['complete']and
                s.digest(g)==digest and s.digest(d/'dev/verified.json')==proof and
                s.digest(d/'nomination.json')==nom==member['proof']['proof']and
                s.digest(d/'dev/outcomes.json')==outcome==member['proof']['result'],'source')
        diagnosis=s.read(g)
        s.check(diagnosis['proof']==proof and diagnosis['code']==code['design/diagnose.py']and
                diagnosis['m1']==s.M1_SHA and diagnosis['panel']==s.DEV_SHA and
                diagnosis['labels']==s.LABEL_SHA,'diagnosis')
        current={v['name']:v for v in s.read(d/'dev/outcomes.json')['traces']}
        observations={v['name']:v for v in diagnosis['maps']}
        s.check(current.keys()==observations.keys()==levels.keys(),'different roster')
        result[label]=analyze(levels,archive,current,observations)
    s.check(s.READS=={s.DEV,s.M1} and code==s.sources('design/loop_audit','design/diagnose'),'scope')
    print(s.put(s.HERE/'reports/loops-a.json',dict(plan=plan,signature=key,counts=result)))


if __name__=='__main__':
    s.install('replay')
    main(*sys.argv[1:])
