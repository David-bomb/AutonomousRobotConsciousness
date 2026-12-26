"""H-20. Recompute the full new admission pool without rejected endpoint candidates.
Controlled comparison only. Freeze all later trajectories, including the two acquisition panels.
Do not claim anything about extra maps that a different downstream search might reach.
"""
from roadimpact112 import *
import roadimpact112 as review
AFFECT=X/'checks/endpoint-current'/digest(Path(__file__))[:10]
def banned_data():
    names=sorted(refresh112.rd.program('endpoint'))
    root=refresh112.rd.roads_tag('endpoint')
    rec=read(root/'registration.json');proof=read(root/'verified.json')
    require(proof['registration']==digest(root/'registration.json') and
            sorted(proof['outputs'])==names and rec['spec']['diagnostic'] and
            not rec['spec']['eligible_by_probe'],'wrong protocol')
    require(rec['spec']['history']==digest(ROOT_EFFECT/'verified.json'),'historical effect')
    return names,root
def compare_ready():
    names,root=banned_data()
    first=points(boundaries(),False);more=points(boundaries2(),False)
    require(set(names)<=set(first) and not set(names)&set(more),'non-local removal')
    rs=read(REFRESH/'registration.json')['spec']
    require(rs['sources']==first and read(ADMIT/'registration.json')['spec']['plus']==more,'prefix register')
    regs={name(p):read(p/'verified.json')['raw'] for p in set(BANKS+FINAL+[PACKED,EXPAND,REPEAT,INVENTORY])}
    return paired_register(AFFECT,dict(method='remove two providers at input. Other trips fixed, no sampling or new guesses.',
                   removed=names,pre=first,more=more,evidence=digest(root/'verified.json'),parents=regs,
                   prior=read(PAIRS/'first/verified.json')['result']),
                   [*FINAL_CODE,Path(review.__file__),Path(__file__),X/'resolved.json',ROOT_EFFECT/'verified.json'])
def differences(full,reduced,removed):
    def describe(q):
        return dict(actor=q['source'],locator=q.get('locator'),length=q['record']['steps'],commands=sha(q['record']['commands'].encode()))
    delta=compare_stock(trace(full),trace(reduced))
    direct={t:describe(q) for t,q in full.items() if q.get('source')=='online' and q['locator'][0] in removed}
    require(not delta['new'] and set(delta['gone']+delta['changed'])<=direct.keys(),'unexpected dependence')
    require(all((full[t]['record']['steps'],full[t]['record']['commands'])<
               (reduced[t]['record']['steps'],reduced[t]['record']['commands']) for t in delta['changed']),'order')
    return dict(from_n=len(full),to_n=len(reduced),before=direct,after={t:describe(reduced[t]) for t in direct if t in reduced},delta=delta)
def fresh(arm):
    setup();reg,plan=registered_spec(AFFECT)
    roots_=set(BANKS+FINAL+[PACKED,EXPAND,REPEAT,INVENTORY])
    inputs=[*teacher_files(PAIRS/'first',arm),*decision_files(arm),*materials(plan['pre'],arm),*materials(plan['more'],arm),
                *files_panel(arm),*[p for r in roots_ for p in layout_files(arm,r)],*peer_inputs(AFFECT,['complete'])]
    opened=own_input(AFFECT,arm,inputs)
    require({name(p):bundle(p,arm)[1]['raw'] for p in roots_}==plan['parents'],'proof')
    require(own_teacher('first',arm)[1]['result']==plan['prior'],'teacher receipts')
    base=bundle(REFRESH,arm)[0];full=bundle(ADMIT,arm)[0];actual=bundle(INVENTORY,arm)[0]
    v,report,dropped=without(plan['pre'],arm,plan['removed'])
    require(v['prefixes']==base['prefixes'],'prefix changed')
    first=differences(base['best'],v['best'],plan['removed'])
    env=native_input(bundle(LAYOUT,arm)[0]['family']['native'])
    post,_,stats=stock112.combine(plan['more'],arm,env,v,proposals(arm),{})
    require(post['prefixes']==full['prefixes'],'2nd prefixes changed')
    second=differences(full['best'],post['best'],plan['removed'])
    f=post['best'].copy()
    for r in FINAL[1:]:
        b=bundle(r,arm)[0]
        require(not f.keys()&b['best'].keys(),'overlap')
        f.update(b['best'])
    last=differences(actual['best'],f,plan['removed'])
    require(last['delta']==second['delta'],'would require new supplemental search')
    save(AFFECT/arm/'reads.json',sorted(opened))
    delta=last['delta']
    payload=dict(dropped=dropped,early=first,augmented=second,final=last,admissions=report,supplemental=stats,
                 replacements={t:f[t] for t in delta['changed']},unmeasured=delta['gone'])
    close(AFFECT,arm,reg,payload,dict(omitted=dropped,first=first['delta'],last=delta,n_without=len(f)))
if __name__=='__main__':
    if sys.argv[1]=='run':compare_ready();run_pair(Path(__file__),AFFECT,[])
    else:fresh(sys.argv[1])
