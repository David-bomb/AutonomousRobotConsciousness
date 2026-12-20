"""M-67. Read an authenticated prefix; dry mode ends before the first missing training wave."""
from scope112 import *
import cutlist112,prefixvault112 as vault
import lockedseeds112 as prior
from lockedseeds112 import b,seed,s,adam,worker,once,runner,g,ct,emit,ready,gate,SEEDS,R0
from unittest.mock import patch
import copy,contextlib,subprocess
ENTRY=Path(__file__);BASE=X/'checks/resume-trials'/digest(ENTRY)[:10]
INVENTORY='6c82e9c992674e41ad91575e646321071507bd0a9e6b75a7a4919d70741ed384'
COPY='6c61bfe167faacc5e67e91b80b3718d0139d35196833ff46c4642bd66be3281c'
VAULT='04afe45c165c8e84d2dbe91eb234fec6b03d0b709618969e762936435d703e27'
LIMITS={'96101':19,'96102':20}
OLD_PLAN='1c868e8024a6a65dd2639e36ac71f38adf5f1d967f7f521d96f3647c22eff3ce'
OLD_CONTROL='1ee8eb9cec993cad6af9f62bfd69cc37f20762873a3d10ef88de06bd4673a82f'
def verified(first):
    require(digest(vault.ENTRY)==OLD_CONTROL and prior.R0==vault.R0 and prior.BASE==vault.BASE,'prior scope')
    if first:require(vault.initial()==read(vault.PLAN)['snapshot'],'interrupted work changed')
    require(vault.verify_vault(INVENTORY,'audit',COPY)==VAULT and prior.verified()==vault.REG and
            prior.checked(prior.PLAN)==OLD_PLAN,'archived inputs changed')
    x=read(vault.PLAN)
    require(set(x['subjects'])==set(LIMITS) and read(prior.PLAN)['registered']==prior.recorded(vault.REG)['registered']==vault.REG,'previous roster')
    return x
def first_log(n,v):
    c=v['low5'];r=c['log'];f=D/r['path']
    require(emit.identity(f,n)==r and digest(f)==c['source']and read(prior.PLAN)['logs'][n]==r,'changed first log')
    require(prior.checked(prior.BASE/(n+'-start.json'))==sha(pack(prior.identity(n,OLD_PLAN,r))),'first launch')
    return f
def previous(n,v,active=None):
    require(n in SEEDS and v['seed']==n and len(v['records'])==LIMITS[n],'seed')
    folder=R0/n;ctx=prior.ctx(n,vault.REG);old=first_log(n,v)
    snap=worker.read_all(ctx,active)
    order=worker.names(n);token=order[0]
    require(not snap['records'] and snap['sources']=={name(old):v['low5']['source']}and
            list(snap['owners'])==[token] and snap['where']=={token:old},'previous attempt')
    claims=g.preflight(once,ctx,{token},prior.signals(folder,ctx['targets']),evidence=snap['owners'])
    require(claims=={token:v['low5']['release']['start']}and
            not any(g.owner.present(g.booking(D/t))for t in order),'assignments')
    for tok in order[1:]:g.owner.absence(D/tok)
    who=seed.label('roots')[1]
    result=ready.all_prior(ctx,claims,who,seed.panel(),lambda p:v['records']['low5']['proof']['weights'])
    require(result[token]==v['low5']['release']and digest(g.owner.witness(D/token))==v['low5']['owner'],'previous low5')
    prior.no_command(prior.KEY+n)
    gate.precheck(R0,int(n))
    return ctx,claims
def boundaries(n,v):
    sequence=b.STAGES[:LIMITS[n]]
    require(set(v['records'])==set(sequence) and v['pending']['tag']==b.STAGES[len(sequence)],'sequence')
    return sequence
def confirmed(n,k,item,c,m,st,tape,extra,sync):
    gen=D/item['path']
    require(gen.parent==R0/n/'A'/k and item['contract']==sha(pack(c))and m['identity']==c and
        c['branch']==k and c['unit']=='commands'and item['parent']==c['parent'] and c['budget']==item['budget']and
        item['proof']==sync==s.wire.receipt(m) and item['end']==m['end']==st['counters'],'contract '+k)
    require(m['semantic']==sha(pack({a:y for a,y in m.items() if a not in ('state','semantic')}))and
        m['parts']=={a:b.fingerprint(y)for a,y in st.items()}and m['weights']==b.initial_weights(st['net'])and
        m['tape']==sha(tape)and m['extra']==sha(pack(extra))and
        all(m['end'][x]-c['start'][x]==item['work'][x]==extra[x]for x in ('commands','updates')),'body '+k)
    require(extra['commands']>=c['budget'] and extra['updates']>0 and
        len(st['adam']['state'])==10 and all(a['step'].item()==m['end']['updates']for a in st['adam']['state'].values()),'clocks')
    return m['semantic']
def check_generation(n,k,item,contents,c,archive):
    root=R0/n/'A'/k;gen=D/item['path'];f=archive['snapshot']
    require(set(root.glob('gen-*'))=={gen}and set(gen.iterdir())=={gen/w for w in ('COMMIT','receipt.json','state.pt','tape.bin','extra.json')},'new neighbor')
    stamp=R0/n/'sync/A'/(k+'.json')
    for path in [root/'contract.json',stamp,*gen.iterdir()]:
        require(name(path)in f and g.owner.present(path) and digest(path)==f[name(path)],'snapshot drift '+k)
    require(sha(pack(contents[0]))==digest(gen/'receipt.json')and
            (gen/'COMMIT').read_text('ascii')==digest(gen/'receipt.json'),'commit drift')
    return confirmed(n,k,item,c,*contents,read(stamp))
def inspect_prefix(n,archive,negative=False):
    v=archive['subjects'][n];root=R0/n/'A';seq=boundaries(n,v)
    previous_key='RANDOM';rejected=[];proof={}
    for k in seq:
        if k=='normal1':previous_key=v['records']['Lambda6']['proof']['key']
        item=v['records'][k];folder=root/k;c=read(folder/'contract.json')
        require(c['parent']==previous_key and c['registration']==v['registration'] and c['budget']==(65536 if k in seq[:5]else 8192),
                'registration or parent '+k)
        require(set(folder.glob('gen-*'))=={D/item['path']},'unexpected generation')
        record=b.load(folder,c)
        previous_key=check_generation(n,k,item,record,c,archive)
        proof[k]=dict(key=previous_key,start=c['initial'],end=b.fingerprint({q:record[1][q]for q in ('net','adam','rng','counters')}))
        if negative and k==seq[-2]:
            donor=record[1]
            donor_sha=b.fingerprint(donor)
        if negative and k==seq[-1]:
            m,st,tape,aux=record
            receiver_sha=b.fingerprint(st)
            for case in ('wrong-order','different-budget','missing-sync','mixed-net','mixed-adam','mixed-rng','mixed-queue','history','tape','extra','parent'):
                data=st.copy();contract=c.copy();point=item.copy();payload=tape;source=aux.copy();sync=item['proof'].copy()
                if case=='wrong-order':contract['branch']='wrong'
                if case=='different-budget':contract['budget']+=1
                if case=='missing-sync':sync.clear()
                if case.startswith('mixed-'):data[case[6:]]={}
                if case=='history':data['history']=[]
                if case=='tape':payload=tape[:-1]
                if case=='extra':source['updates']+=1
                if case=='parent':point['parent']='0'*64
                try:confirmed(n,k,point,contract,m,data,payload,source,sync)
                except ValueError:rejected.append(case)
                else:raise ValueError('accepted '+case)
            for component in ('net','adam','rng','queue'):
                require(b.fingerprint(donor[component])!=m['parts'][component],'identical components')
                swapped=st.copy()
                swapped[component]=donor[component]
                try:confirmed(n,k,item,c,m,swapped,tape,aux,item['proof'])
                except ValueError as err:
                    require(str(err)=='body '+k,'wrong failure on exchange')
                    rejected.append('exchange-'+component)
                else:raise ValueError('accepted exchange '+component)
            require(b.fingerprint(st)==receiver_sha and b.fingerprint(donor)==donor_sha,'mutated inputs')
    dest=root/v['pending']['tag'];contract=read(dest/'contract.json')
    require(digest(dest/'contract.json')==v['pending']['contract']==sha(pack(contract))and
            contract['initial']==proof[seq[-1]]['end']==v['pending']['initial']and
            contract['parent']==previous_key==v['pending']['parent']and contract['registration']==v['registration'],'boundary')
    return dict(records=proof,negative=rejected,pending=v['pending'])
class Boundary(Exception):
    pass
def readonly(archive,trial,n):
    protected={D/k for k in archive['files']}
    root=R0/n/'A';sync=R0/n/'sync/A'
    def enforce(event,args):
        if event not in ('open','os.mkdir','os.rename','os.remove','os.rmdir','os.link','os.symlink','os.truncate'):return
        if event=='open'and not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND):return
        for arg in args[:2]if event in ('os.rename','os.link','os.symlink')else args[:1]:
            if not isinstance(arg,(bytes,str)):continue
            p=Path(os.path.abspath(os.fsdecode(arg)))
            if not p.is_relative_to(D):continue
            if trial or p in protected or not(p.is_relative_to(root)or p.is_relative_to(sync)):
                raise PermissionError('write outside continuation '+name(p))
    sys.addaudithook(enforce)
def receipt_only(net,folder,owner,entry):
    require(name(folder/once_marker())==entry['marker']and digest(folder/'dev-published.json')==entry['published'],'unconfirmed request')
    weights=b.net_digest(net);require(weights==entry['weight'],'unexpected low5')
    panel=b.course.assess_rows('dev');request=once.key(folder,owner,weights,panel)
    require(sha(pack(request))==entry['release']['start'],'different request')
    net.eval()
    result=once.verify(folder,request,repair=False)
    require(read(folder/'dev-published.json')==entry['release'],'existing result changed')
    return result
def once_marker():return g.owner.EARLY
def execute(n,archive,active,channel=None):
    trial=channel is None
    v=archive['subjects'][n];home=R0/n;root=home/'A';order=boundaries(n,v)
    pending=v['pending']['tag'];ctx,issued=previous(n,v,active)
    full_order=[tag for tag in b.STAGES if tag not in ('elect','B00')]
    evidence=inspect_prefix(n,archive,trial)
    calls=[];transfers=[];applied=[];attempts=[];current=[];releases=[]
    fit=[];ready_input=read(prior.REG)['participants'][n]
    train=b.train;load=b.load;make=once.make
    def before_train(tag,learner,*args,**kwargs):
        require(not current and tag==full_order[len(attempts)] and kwargs['root']==root and
                kwargs['registration']==v['registration'] and kwargs['ab']=='A','wrong training position')
        require(not trial or tag in order or tag==pending,'unexpected fresh call')
        if tag in prior.DESTINATIONS:
            j=prior.DESTINATIONS.index(tag)
            require(len(transfers)==j and len(calls)==j+1,'unpaired transfer')
            prior.at_train(calls[j],tag,learner)
            transfers.append(tag)
        current.append(tag);attempts.append(tag)
        try:
            result=train(tag,learner,*args,**kwargs)
            if tag in order:
                require(applied[-1]['tag']==tag and result[0]==v['records'][tag]['proof']['key'],'missing restore')
            else:fit.append(tag)
            return result
        finally:current.pop()
    def guarded_load(dest,c,required=True):
        require(len(current)==1 and dest==root/current[0] and required is False and c['branch']==current[0],'unscoped read')
        tag=current[0]
        if tag in order:
            item=v['records'][tag]
            require(tag==order[len(applied)]and c['initial']==evidence['records'][tag]['start']
                    and sha(pack(c))==item['contract'] and set(dest.glob('gen-*'))=={D/item['path']},'prefix mismatch')
            record=load(dest,c,True)
            check_generation(n,tag,item,record,c,archive)
            return record
        require(applied and len(applied)==len(order)and not list(dest.glob('gen-*'))and
                not (home/'sync/A'/(tag+'.json')).exists(),'ambiguous restart')
        if tag==pending:
            require(sha(pack(c))==v['pending']['contract'] and c['initial']==applied[-1]['installed'] and
                    c['parent']==applied[-1]['key'] and len(calls)==3 and transfers==list(prior.DESTINATIONS[:3])and
                    releases==['low5'],'boundary drift')
            if trial:raise Boundary()
        require(not trial and load(dest,c,required) is None,'unregistered continuation')
        return None
    def apply(l,st,weights_only=False):
        if current:
            k=current[0]
            require(k in order and k==order[len(applied)]and not weights_only,'not a prefix state')
            p=v['records'][k]['proof']
            require(p['parts']=={a:b.fingerprint(y)for a,y in st.items()}and p['weights']==b.initial_weights(st['net']),
                    'wrong state before restoration')
            source=b.fingerprint(st)
            adam.checked(l,st,False)
            installed=b.fingerprint(b.capture(l))
            require(b.fingerprint(st)==source and installed==evidence['records'][k]['end'],'live restoration')
            applied.append(dict(tag=k,key=p['key'],installed=installed,source=source))
            return
        j=len(calls)
        require(j<4 and weights_only==(j in (1,2))and j==len(transfers),'transfer order')
        if j<3:tag=('U80','Lambda6','Lambda6')[j]
        else:
            t=read(root/'teacher.json')
            require(not trial and t==read(home/'sync/A/elect.json') and t['chosen']in ('normal','low'),'election')
            tag=t['chosen']+'5'
        calls.append(prior.apply_one(l,st,weights_only,tag,home,j,ready_input))
    def factory(owner,base,*args,**kwargs):
        require(base==home and not args and not kwargs,'evaluation path')
        normal=make(owner,base)
        def permitted_eval(net,folder):
            tag=folder.name
            require(len(releases)<3 and folder==root/('low5','normal5','B12')[len(releases)],'eval order')
            if tag=='low5':value=receipt_only(net,folder,owner,v['low5'])
            else:
                require(not trial and tag in fit and tag==fit[-1] and len(applied)==len(order),'new eval too early')
                value=normal(net,folder)
            releases.append(tag)
            return value
        return permitted_eval
    def send(p,request,context):
        require(channel is not None and context is ctx and name(p)in worker.names(n)[1:] and
                len(applied)==len(order),'unexpected reservation')
        channel.send(p,request,context)
    if not trial:channel.attach(ctx)
    readonly(archive,trial,n)
    stopped=False
    try:
        with adam.install(),patch.object(seed.loaders,'checked',apply),patch.object(once,'make',factory),(
                patch.multiple(b,train=before_train,load=guarded_load)),g.install(once,ctx,issued,emit=send):
            runner.invoke('seedguard112',['one','roots',n])
    except Boundary:
        require(trial,'unexpected trial stop')
        stopped=True
    require(stopped==trial and [a['tag']for a in applied]==order,'restore count')
    require(releases==(['low5']if trial else ['low5','normal5','B12'])and
            fit==([]if trial else full_order[len(order):])and
            transfers==list(prior.DESTINATIONS[:3 if trial else 4]),'unfinished transfer or participant')
    for f,h in archive['snapshot'].items():
        if (D/f).is_relative_to(root) or (D/f).is_relative_to(home/'sync/A'):
            require(digest(D/f)==h,'prefix changed')
    return dict(seed=n,restored=applied,transfers=calls,trained=fit,evaluations=releases[1:],
        reused=releases[:1],negative=evidence['negative'],boundary=v['pending'],evidence=sha(pack(evidence['records'])))
def child(n):
    archive=verified(True)
    require(n in SEEDS,'subject')
    entry=execute(n,archive,None)
    entry['worker_pid']=os.getpid()
    print('PREFIX67 '+pack(entry).decode('utf-8'),flush=True)
def simulate():
    require(not BASE.exists()and digest(ENTRY)==digest(X/'resumeprefix112.py'),'trial destination')
    old=verified(True)
    records={};before=utc()
    for n in SEEDS:
        with subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(ENTRY),'dry',n],
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT)as proc:
            data=proc.communicate()[0]
        lines=data.splitlines()
        if proc.returncode:
            print('\n'.join(s.decode('utf-8','replace')[:330] for s in lines[-22:]),flush=True)
            raise RuntimeError('dry '+n)
        require(len(lines)==2 and lines[1].startswith(b'PREFIX67 ') and
                data in (b'\n'.join(lines)+b'\n',b'\r\n'.join(lines)+b'\r\n'),'unexpected stdout')
        stamp=lines[0].split(b' ',1)[0].decode('ascii')
        at=datetime.datetime.fromisoformat(stamp)
        v=json.loads(lines[1][9:])
        require(lines[1]==b'PREFIX67 '+pack(v) and 'launcher_pid' not in v,'noncanonical trial output')
        pid=v['worker_pid']
        require(type(pid)is int and pid>0 and stamp.endswith('+00:00') and stamp==at.isoformat() and
                lines[0]==f'{stamp} A ready {pid}'.encode('ascii'),'unexpected process')
        v['launcher_pid']=proc.pid
        require(v['seed']==n and [r['tag']for r in v['restored']]==boundaries(n,old['subjects'][n])and
                v['boundary']==old['subjects'][n]['pending'] and len(v['negative'])==len(set(v['negative']))==15 and
                len(v['transfers'])==3 and v['reused']==['low5'] and not v['trained']and not v['evaluations'],'trial output')
        records[n]=v
        print(n,len(v['restored']),v['boundary']['tag'],len(v['negative']),'refusals',flush=True)
    require(verified(True)==old and not BASE.exists(),'input drift after dry run')
    vault.safe(BASE,False)
    print(name(BASE),prior.once_only(BASE/'verified.json',dict(driver=digest(ENTRY),vault=VAULT,inventory=INVENTORY,registered=vault.REG,
        started=before,completed=utc(),subjects=records,scope='Existing blocks only, no new training wave or evaluation. Prior transfers reconstructed on restoration.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['simulate']:simulate()
    elif len(sys.argv)==3 and sys.argv[1]=='dry':child(sys.argv[2])
    else:raise ValueError('mode')
