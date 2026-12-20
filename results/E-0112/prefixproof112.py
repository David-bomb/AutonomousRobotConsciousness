"""H-11. Reconstruct branch indices by comparing the released commands to the next forced command."""
from scope112 import *
from collections import Counter,defaultdict
import zlib
import walkproof112 as motion
from rescueproof112 import same,TEACH
HERE=Path(__file__);OUT=X/'checks/release-physical'/digest(HERE)[:10]
ROOT=X/'prefixes';LONG=X/'matched/long-bank'
def payload(folder,leaf,r,h=None):
    x=(folder/'A'/leaf).read_bytes()
    require(x==(folder/'B'/leaf).read_bytes() and sha(x)==r,'packed '+leaf)
    y=zlib.decompress(x);require(h is None or sha(y)==h,'decoded '+leaf)
    return json.loads(y)
def check():
    signed=read(ROOT/'verified.json');spec=read(ROOT/'registration.json')['spec']
    require(signed['registration']==digest(ROOT/'registration.json'),'publication')
    long=read(LONG/'verified.json');origins=payload(LONG,'origins.z',spec['pairs'])
    require(spec['pairs']==long['detail']['source']and long['registration']==digest(LONG/'registration.json'),'provenance')
    paired={k:v for k,v in origins.items()if v}
    require(spec['teacher']==read(TEACH/'verified.json')['result'],'first tape')
    files=same(TEACH,'result.json',spec['teacher'])['files']
    data=payload(ROOT,'data.z',signed['encoded'],signed['raw'])
    runs=payload(ROOT,'attempts.z',data['source'])
    gate=same(ROOT,'gate.json')
    table={r['task_id']:r for r in motion.curriculum()['family']['native']}
    require(set(paired)==set(runs['runs'])==set(data['release'])==set(runs['base'])==set(runs['staged']),'tasks')
    order=['greedy-near','witness-near','greedy-far','witness-far']
    require(order==spec['order'] and spec['release']==[30,4],'criteria')
    motions=defaultdict(Counter);scores=defaultdict(Counter);winners={};rescued=set();release=Counter();counts=Counter();skills=defaultdict(Counter)
    rows={}
    for t,b in sorted(paired.items()):
        env=motion.Arena(table[t]);d=env.distance();h=env.least(d)
        skill='optional'if d<=min(env.fuel,env.health*2)else'on_path'if h==d else'detour'
        history=same(TEACH,'tasks/'+t+'.json',files[t])['base']['new']['greedy']
        require(history==runs['base'][t],'greedy teacher')
        for band in ('near','far'):
            tmp=motion.Arena(b[band]['task']);td=tmp.distance();th=tmp.least(td)
            for rec in [b[band]['record'],runs['staged'][t][band]]:
                motions['changed_goal'].update(motion.audit(tmp,rec,(td,th)))
        for key in order:
            mode,band=key.split('-');trial=runs['runs'][t][key];actual=trial['record']
            tape=(b[band]['record']if mode=='witness'else runs['staged'][t][band])['commands']
            motions['native'].update(motion.audit(env,actual,(d,h)))
            k=min(len(tape),actual['steps']);done=k==actual['steps']
            require((k,len(tape),done)==(trial['prefix_used'],trial['proposed'],trial['ended_in_prefix']) and actual['commands'][:k]==tape[:k],'handover')
            changed=not history['commands'].startswith(tape[:k])
            require(changed or actual==history,'greedy release')
            scores[key].update(maps=1,commands=actual['steps'],prefix=k,wins=actual['success'])
            if actual['success']:
                if not history['success'] and not done and changed:rescued.add(t)
                if t not in winners or actual['steps']<winners[t]['record']['steps']:winners[t]=dict(arm=key,record=actual)
        near=b['near']['record']['commands'];far=b['far']['record']['commands']
        obs=data['release'][t];recs=obs['native_records']
        require(far.startswith(near) and recs['0']==history,'initial')
        ids=[0];edits=[];flips=[]
        for k,c in enumerate(far,1):
            j=ids[-1];before=recs[str(j)]
            require(before['steps']>=k and before['commands'][:k-1]==far[:k-1],'before prefix')
            if before['commands'][k-1]==c:ids.append(j);continue
            after=recs[str(k)];edits.append(k);ids.append(k)
            require(after['commands'].startswith(far[:k]),'forced action')
            if bool(after['success'])!=bool(before['success']):
                flips.append(dict(k=k,prior=j,helpful=bool(after['success']),changes_through_k=len(edits)))
        require(set(recs)==set(map(str,ids)) and (edits,ids,flips)==(obs['changes'],obs['indices'],obs['flips']),'independent branches')
        for band,k in [('near',len(near)),('far',len(far))]:
            require(recs[str(ids[k])]==runs['runs'][t]['witness-'+band]['record'],'reference forced')
        for rec in recs.values():motions['release'].update(motion.audit(env,rec,(d,h)))
        solved=any(x['success']for x in recs.values())
        cli=Counter(maps=1,trips=len(recs),commands=sum(x['steps']for x in recs.values()))
        release.update(cli)
        cli.update(greedy=history['success'],won=t in winners,helped=t in rescued,changed=len(edits),released=solved,
                   extra=solved and not history['success'],benefits=sum(x['helpful']for x in flips),harms=sum(not x['helpful']for x in flips))
        counts.update(cli);skills[skill].update(cli);rows[t]=dict(summary=cli,skill=skill,flips=flips)
    fam=len({table[t]['family']for t in rescued})
    expected=dict(gate=len(rescued)>=30 and fam>=4,stats=scores,helped=len(rescued),families=fam,selected=len(winners),maps=len(paired))
    require(winners==data['best'] and expected==gate and gate['gate'],'selection and eligibility')
    require(dict(**expected,release=release,rescued=counts['extra'])==signed['detail'],'signed stats')
    out=dict(script=digest(HERE),registration=signed['registration'],actor=spec['actor'],teacher=spec['teacher'],inputs=spec['pairs'],
             source=signed['raw'],cases=save(OUT/'cases.json',rows),total=counts,gate=expected,skills=skills,physics=motions)
    save(OUT/'verified.json',out);print(name(OUT),dict(counts),dict(skills))
if __name__=='__main__':check()
