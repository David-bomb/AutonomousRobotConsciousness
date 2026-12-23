"""After frozen E-0113 measurements only. Trace the recorded commands without querying a policy."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import scope113 as s
import session113 as st
import score113 as scoring


MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def trace(row,tape,distances,source):
    grid=row['grid']
    w,h=len(grid[0]),len(grid)
    def tile(p):
        x,y=p
        return grid[y][x] if 0<=x<w and 0<=y<h else '#'
    def legal(p,dx,dy):
        x,y=p
        return tile((x+dx,y+dy))!='#' and (not(dx and dy) or
                tile((x+dx,y))!='#' and tile((x,y+dy))!='#')
    def coords(symbols):
        return {(x,y)for y,line in enumerate(grid) for x,c in enumerate(line) if c in symbols}
    pos,=coords('A')
    goal,=coords('B')
    known=coords('FR')
    encountered=set()
    available=set()
    previous=moved=None
    seen={}
    sequence=[]
    events=[]
    repeated=knocks=0
    visited={pos}
    commands=tape['commands']
    d,shortest,group=distances[row['name']]
    need=('F' if d>row['fuel']else '')+('R'if d>2*row['health']else '')
    s.check((group=='optional')==(not need) and shortest==tape['shortest'],'reference lengths')
    loop=None
    conflicts=0
    first_halt=0
    max_halt=0
    for i,ch in enumerate(commands):
        s.check(ch in '01234567' and pos!=goal,'invalid command')
        x,y=pos
        for dx,dy in ((0,0),*MOVES):
            p=x+dx,y+dy
            if 0<=p[0]<w and 0<=p[1]<h:
                known.add(p)
            c=tile(p)
            if c in 'FR':
                encountered.add(c)
                if (dx or dy)and legal(pos,dx,dy):
                    available.add(c)
        # On one static level memory only replaces unknown cells. Equal size at two
        # times implies equal content. Window, displacements and road distances are
        # determined by the same position. Hidden counters are excluded.
        key=pos,len(known),previous,moved
        if key in seen:
            j=seen[key]
            conflicts+=int(commands[j]!=ch)
            if loop is None:
                loop=dict(period=i-j,begin=j,positions=len(set(sequence[j:i])),
                          kind='fixed'if len(set(sequence[j:i]))==1 else 'moving')
        else:
            seen[key]=i
        sequence.append(pos)
        previous=ch
        u,v=MOVES[int(ch)]
        moved=bool(legal(pos,u,v))
        if moved:
            first_halt=0
            pos=x+u,y+v
            repeated+=pos in visited
            visited.add(pos)
            if tile(pos) in 'FR':
                events.append([i+1,tile(pos)])
        else:
            knocks+=1
            first_halt+=1
            max_halt=max(max_halt,first_halt)
    kinds=Counter(k for _,k in events)
    win=int(tape['success'])
    s.check(len(commands)==tape['steps'] and win==int(pos==goal)==int(tape['status']=='SUCCESS')
            and tape['bumps']==knocks and tape['refuels']==kinds['F'] and tape['repairs']==kinds['R'],
            'recorded movement')
    if source=='current':
        s.check(repeated==tape.get('repeats') and events==tape.get('services') and
                d==tape.get('direct'),'observed service sequence')
    else:
        s.check(source=='archived' and isinstance(tape.get('services'),str) and
                tape['services']==''.join(dict.fromkeys(k for _,k in events)),'reference order of first services')
    if conflicts:
        loop=None
    # Each required type is a lower bound. A detour to one type may require a second.
    phases={}
    for c in need:
        if kinds[c]:
            phase='received_finished'if win else 'received_failed'
        elif c not in encountered:
            phase='not_in_window'
        elif c not in available:
            phase='window_no_legal_entry'
        else:
            phase='entry_available_not_taken'
        phases[c]=phase
    missing=[c for c in need if not kinds[c]]
    s.check(not win or not missing,'missed mandatory type')
    if win:
        reason='finish'
    elif not need:
        reason='optional_failed'
    elif missing:
        reason=('mandatory_type_missing_after_other_service' if events else
                'no_service_visible_entry' if any(c in available for c in need) else
                'no_service_visible_blocked' if any(c in encountered for c in need) else
                'no_service_none_in_window')
    else:
        reason='received_all_lower_bounds_failed'
    return dict(name=row['name'],family=row['family'],skill=group,win=win,status=tape['status'],
                steps=len(commands),bumps=knocks,revisited=repeated,distinct=len(visited),
                repeated_input=loop,inconsistent_actions=conflicts,station_count=sum(kinds.values()),
                lower_bound=need or 'none',types_received=''.join(sorted(kinds.keys()))or 'none',
                visible=''.join(sorted(encountered))or 'none',legal=''.join(sorted(available))or 'none',
                stages=phases,reason=reason,max_unchanged_position=max_halt)


def summarize(rows):
    def counts(field):
        return dict(Counter(x[field]for x in rows))
    return dict(n=len(rows),success=sum(x['win']for x in rows),status=counts('status'),
                failure_or_finish=counts('reason'),required_bounds=counts('lower_bound'),
                received=counts('types_received'),service_stages={c:dict(Counter(x['stages'][c]
                     for x in rows if c in x['stages']))for c in 'FR'},
                repeated_input=dict(Counter(q['repeated_input']['kind'] if q['repeated_input']else
                     'conflicting' if q['inconsistent_actions']else 'none' for q in rows if not q['win'])),
                command_count=sum(x['steps']for x in rows),bumps=sum(x['bumps']for x in rows))


def compute(ident,reg,proof):
    run=st.directory(ident)
    output=scoring.scores(run)
    issued=output/'dev'
    check=issued/'verified.json'
    s.check(s.digest(check)==proof,'prior dev measurement')
    accepted=s.read(check)
    plan=st.verify_config(run,reg)
    nom=s.digest(output/'nomination.json')
    who=s.read(output/'nomination.json')['selected']
    s.check(accepted['reg']==reg and accepted['proof']==nom and accepted['ref']==who
        and plan['control']==s.sources(*st.CONTROL)==accepted['control'] and
        accepted['external']==scoring.external(run,reg,plan,who,'dev',nom,issued),'unconfirmed results')
    raw=(issued/'outcomes.json').read_bytes()
    s.check(s.sha(raw)==accepted['result'],'trace publication')
    record=json.loads(raw)
    s.check(record['ticket']==s.digest(issued/'issued.json'),'assignment')
    labels=json.loads(s.data(s.LABELS))
    s.check(labels['dev']==s.DEV_SHA and not labels['disagreements'],'reference')
    distances=labels['distances']
    actual=record['traces']
    previous=json.loads(s.data(s.M1))
    panel=list(map(json.loads,s.data(s.DEV).splitlines()))
    s.check(len(panel)==len(previous)==len(actual)==len(distances)==100 and
            all(set(r['name'] for r in rows)==set(distances)for rows in (panel,actual,previous)),
            'panel identity')
    s.check(Counter(v[2] for v in distances.values())==dict(detour=8,on_path=77,optional=15)
            and sum(r['steps']for r in previous)==9975 and sum(r['steps']for r in actual)==accepted['commands'],
            'service classes or counts')
    old={r['name']:r for r in previous}
    new={r['name']:r for r in actual}
    flags=defaultdict(list)
    rows=[]
    for row in panel:
        name=row['name']
        a=trace(row,old[name],distances,'archived')
        b=trace(row,new[name],distances,'current')
        pair=str(a['win'])+str(b['win'])
        flags[pair].append(b)
        rows.append(dict(name=name,archived=a,current=b,pair=pair))
    outcome={key:summarize(flags[key])for key in ('00','01','10','11')}
    all_rows=[item['current']for item in rows]
    s.check(len(flags['10'])+len(flags['11'])==50 and
            len(flags['01'])+len(flags['11'])==accepted['success'] and
            all(r['inconsistent_actions']==0 for r in all_rows),'comparison')
    s.check(s.READS=={s.DEV,s.M1,s.LABELS} and proof==s.digest(check),'scope')
    result=dict(source=s.sources(*st.CONTROL),
                code=s.digest(Path(__file__)),reg=reg,proof=proof,panel=s.DEV_SHA,m1=s.M1_SHA,
                labels=s.LABEL_SHA,counts=outcome,aggregate=summarize(all_rows),
                by_class={g:summarize([r for r in all_rows if r['skill']==g])
                          for g in ('optional','on_path','detour')},
                both_ids=[r['name'] for r in rows if r['pair']=='11'],
                caveat='First bit M1, second current. F/R labels are lower bounds. Window excludes the terminal view.',
                maps=rows)
    # The per-card report remains separate from the controller, the nomination and any fitting.
    target=s.HERE/'reports'/('diagnose-'+ident+'.json')
    print(s.put(target,result),result['aggregate'],{k:v['n']for k,v in outcome.items()})


if __name__=='__main__':
    s.install('replay')
    compute(*sys.argv[1:])
