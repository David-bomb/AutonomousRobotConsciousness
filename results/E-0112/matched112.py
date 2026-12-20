"""Training-only reconstruction of long, matched detour and service endpoints."""
from roads112 import *
import functools
MATCH=X/'matched'
REFRESH=X/'refresh'
TRACK=dict(detour=('flat','outward'),long=('near','far'),service=('hard','safe'))
GROUPS=dict(detour='DetourSchedule',long='PairedDistanceSchedule',service='ServiceSchedule')
PATHS=dict(detour='detour-',long='reached-',service='service-goal-')
SCRIPT=dict(detour='detour_order_course',long='long_achieved_study',service='service_goal_course')
TOKENS=dict(detour='detour_bank',long='long_achieved_bank',service='service_goal_bank')
C_MATCH=F_CODE+[Path(__file__),*[F/(k+'.py') for k in ('detour_pairs','detour_difficulty','detour_varied_goals','service_achieved_goals',
            'long_achieved_data','long_achieved_banks',*SCRIPT.values())]]
def schedules(kind):
    result={a:b for a,b in classes().items() if TOKENS[kind] in b[0]}
    require(len(result)==4,'all warm and random controls')
    return result
def screening(kind):
    return {a:[[c['budget'],c.get('far_per_six',c.get('hard_per_six',c.get('order')))] for c in seq] for a,seq in schedules(kind).items()}
def api():
    ns=dict(GEOM,LIMITS=dict(d8=(5,8),d16=(9,16),d32=(17,32)),BAND='d16',GOALS=8,lru_cache=functools.lru_cache,
        register_row=history112.register_row)
    for k,names in [('detour_difficulty','geometry'),('detour_pairs','moved pair'),('detour_varied_goals','example'),
        ('service_achieved_goals','geodesic_arrivals observe finish choose'),('long_achieved_data','replay_goal paired')]:
        registered(k+'.py',names,ns)
    return ns
def source_bank(kind,arm,generated):
    if arm=='hist':
        native=native_input(read(CASES)['native'])
        if kind!='detour':
            folder=CONTROL/'first'
            if generated:
                root=folder/arm
                require(digest(root/'result.json')==read(folder/'verified.json')['result'],'regenerated teachers')
            else:root=e(109)/'first/hist'
        previous=read(F/'native-archive-256/result.json')['best'] if kind=='service' else {}
    else:
        native=native_input(bundle(LAYOUT,arm)[0]['family']['native'])
        if kind!='detour':root=own_teacher('first',arm)[0]
        previous=bundle(REFRESH,arm)[0]['best'] if kind=='service' else {}
    if kind=='detour':return native,None,{},dict()
    manifest=read(root/'result.json')
    return native,root,previous,manifest['files']
def old_style(data):
    return sha(json.dumps(data,ensure_ascii=False,indent=2).replace('\n','\r\n').encode('utf-8'))
def build_matched(kind,arm,root,generated):
    native,base,previous,proof=source_bank(kind,arm,generated)
    keys=TRACK[kind];bank={k:[] for k in keys};index={};sources={};stats=Counter();families=Counter();ns=api()
    for i,tid in enumerate(sorted(native),1):
        row=native[tid]
        if kind=='detour':
            result=ns['example'](row)
            pairs=[] if result is None else [result]
        else:
            p=base/'tasks'/(tid+'.json')
            require(digest(p)==proof[tid],'receipt')
            info=read(p)['base']['old' if kind=='long' else 'new']
            records=[info['greedy'],*info['sampled']]
            require(len(records)==9,'1+8')
            if kind=='long':
                result=ns['paired'](row,records)
                pairs=[] if result is None else [result]
            else:
                if tid in previous:records.append(previous[tid]['record'])
                result=ns['choose'](row,records)
                pairs=result['pairs']
                stats['with_previous']+=int(tid in previous)
                stats['probed_hard']+=len(result['verified_hard'])
        sources[tid]=result
        if pairs:
            families[row['family']]+=1
            if kind=='service':index[tid]=[]
        for pair in pairs:
            chosen={}
            for k in keys:
                r=pair[k]['row' if kind=='detour' else 'task']
                require(r['fuel']==row['fuel'] and r['health']==row['health'] and shape(r['grid'])==row['geometry'] and
                        'train' in r['name'] and r['task_id']==identity(r),'physical origin')
                if kind=='detour':
                    require(course.locate(r['grid'],'B')==tuple(pair['new_goal']) and r['feasible_length']==pair['length'] and
                            (pair[k]['uphill']>0)==(k=='outward'),'detour')
                else:require(pair[k]['record']['success'] and pair[k]['record']['shortest']==r['feasible_length'],'reached')
                bank[k].append(r);chosen[k]=r['task_id']
            if kind=='service':
                require(pair['length_gap']<=2,'distance match')
                index[tid].append(chosen)
            else:index[tid]=chosen
            stats['pairs']+=1
        if i%120==0:print(utc(),kind,arm,i,len(index),stats['pairs'],flush=True)
    stats.update(parents=len(index),families=len(families),omitted=len(native)-len(index))
    gate=len(index)>={'detour':72,'long':100,'service':35}[kind] and len(families)>={'detour':4,'long':6,'service':4}[kind]
    file=save(root/'origins.z',zlib.compress(encode_material(sources),4))
    report=dict(counts=dict(stats),target=old_style(bank),families=families,training_support=gate,source=file,
        qualification='Fixed configurations. No held eligibility or re-selection claimed.')
    space=dict(detour={'parents':{'train':index}},long={'train':index},service={'train_pairs':index})[kind]
    return dict(pairs=space,rows={PATHS[kind]+k:rows for k,rows in bank.items()}),report
def make_queue(kind,add,maps,c,compact):
    ns=dict(Schedule=Schedule,OUT=X/'unused',random=random,read=lambda _:add['pairs'],ARMS=('interleaved','blocked','flat'))
    for k in (['detour',kind] if kind=='service' else [kind]):registered(SCRIPT[k]+'.py',GROUPS[k],ns)
    cls=ns[GROUPS[kind]]
    if compact and kind in ('detour','service'):
        class Wrapped(cls):
            @property
            def draw_rng(self):return {k:self.rng['aux-'+k] for k in self.draw_names}
            @draw_rng.setter
            def draw_rng(self,data):
                self.draw_names=sorted(data)
                for k,v in data.items():
                    require('aux-'+k not in self.rng,'collision')
                    self.rng['aux-'+k]=v
        cls=Wrapped
    pools={**maps['base'],**maps['family'],**add['rows']}
    return cls(pools,c['seed']),pools
def reload_queue(q,st):
    require(st.keys()==vars(q).keys() and st['rng'].keys()==q.rng.keys(),'queue schema')
    for k,v in st.items():
        if k=='weak':q.weak=set(v)
        elif k=='rng':
            for key,gen in q.rng.items():gen.setstate(v[key])
        elif isinstance(getattr(q,k),random.Random):getattr(q,k).setstate(v)
        else:setattr(q,k,copy.deepcopy(v))
    require(fingerprint(qstate(q))==fingerprint(st),'roundtrip')
def check_nested(kind,add,maps,cfgs,a):
    raw,pools=make_queue(kind,add,maps,cfgs[0],False)
    q,_=make_queue(kind,add,maps,cfgs[0],True)
    result={};batches=[]
    if kind!='long':
        import pickle
        st=qstate(raw)
        result['original_state_digest']=fingerprint(st)
        try:torch.load(io.BytesIO(encode(st)),map_location='cpu',weights_only=True)
        except pickle.UnpicklingError as exc:
            require('random.Random' in str(exc),'unexpected failure')
            result['unmodified_error']='weights_only cannot import random.Random'
        else:raise ValueError('missing reproduction')
    tape=historical_tape(a,cfgs[-1]['budget'])
    n=0
    for c in cfgs:
        raw.begin_block(c);q.begin_block(c)
        while n<c['budget']:
            r=next(tape);check_issue(q,r,c,kind);check_issue(raw,r,c,kind)
            require(q.i==raw.i==r['group'],'source ordering')
            if q.i in (13,155):
                queue=qstate(q);data=io.BytesIO()
                torch.save(queue,data)
                w=torch.load(io.BytesIO(data.getvalue()),weights_only=True,map_location='cpu')
                q,_=make_queue(kind,add,maps,cfgs[0],True)
                bad=copy.deepcopy(w)
                del bad['rng'][next(iter(bad['rng']))]
                before=fingerprint(qstate(q))
                try:reload_queue(q,bad)
                except ValueError:pass
                else:raise ValueError('generator omitted')
                require(fingerprint(qstate(q))==before,'mutated before validation')
                reload_queue(q,w)
                batches.append(dict(at=q.i,remaining=len(getattr(q,'batch',[])),checked=len(w['rng']),state=fingerprint(w)))
            n=r['commands']
    return dict(**result,groups=q.i,actual=n,final=fingerprint(qstate(q)),restored=batches)
def control_matched(kind,generated):
    cpu_only();root=X/'checks/matched'/kind/(digest(Path(__file__))[:10]+('-own' if generated else '-archive'))
    programs=schedules(kind)
    plan=dict(kind=kind,teacher='replayed CPU control' if generated else 'fixed archived inputs',programs=programs,screen=screening(kind))
    pin(root,plan,[*C_MATCH,CASES,X/'resolved.json',F/'train-pools.json'])
    add,out=build_matched(kind,'hist',root,generated)
    file=save(root/'bank.z',zlib.compress(encode_material(add),4))
    expected={cfg[TOKENS[kind]] for seq in programs.values() for cfg in seq}
    save(root/'report.json',dict(**out,expected=sorted(expected),bank=file))
    print(kind,out,expected,flush=True)
    require(expected=={out['target']},'train payload')
    maps=dict(base=read(F/'train-pools.json'),family=read(CASES))
    controls={a:check_nested(kind,add,maps,ls,a) for a,ls in programs.items()}
    save(root/'verified.json',dict(report=digest(root/'report.json'),registration=digest(root/'registration.json'),exposure=controls))
    print(name(root),sum(v['groups'] for v in controls.values()),flush=True)
if __name__=='__main__':control_matched(sys.argv[1],len(sys.argv)>2)
