"""H-36. Keep the CPU endpoint probe separate from the CUDA parent probe.
No change to the original input selection, policy choices, geometry or thresholds.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import spread112 as s,contextlib,copy,guided112 as guided
from unittest.mock import patch
ENTRY=Path(__file__)
r=s.roads;torch=s.torch
ORIGINAL=s.roots_gate
BASE=X/'checks/training-pilots'/digest(ENTRY)[:10]
SEEDS=(96101,96102)
def tensors(net):
    return [*net.parameters(),*net.buffers()]
def memory(net):
    return {(x.device,x.untyped_storage().data_ptr()) for x in tensors(net) if x.numel()}
def independent(left,right):
    require(not memory(left)&memory(right),'shared tensors')
    for meth in ('named_parameters','named_buffers'):
        x,y=(dict(getattr(t,meth)()) for t in (left,right))
        require(list(x)==list(y) and s.early.initial_weights(x)==s.early.initial_weights(y),'copy structure')
def check(net,device,expected):
    require(not any(m.training for m in net.modules()) and torch.get_num_threads()==1 and
            all(p.device.type==device for p in tensors(net)),'network device or mode')
    require(expected==s.early.net_digest(net),'different policy on '+device)
def random_hash():
    return s.early.fingerprint(s.early.globals_rng())
@contextlib.contextmanager
def separate(tracker):
    cpu=[];gpu=[];expected=[]
    build=r.mknet;parent=r.newlevels;endpoint=r.endpoint_gate
    def create(net):
        require(not cpu and not gpu,'unexpected second input')
        p=build(net)
        ref=s.early.initial_weights(net)
        check(p,'cpu',ref)
        before=random_hash()
        clone=copy.deepcopy(p)
        check(clone,'cpu',ref)
        independent(p,clone)
        require(before==random_hash(),'copy changed randomness')
        cpu.append(clone);gpu.append(p);expected.append(ref)
        return p
    def live(net):
        require(len(expected)==1 and net is gpu[0] and net is not cpu[0],'different object')
        check(net,'cuda',expected[0]);check(cpu[0],'cpu',expected[0]);independent(cpu[0],net)
    def first(net,selected,rows):
        live(net)
        require(not tracker,'extra parent probe')
        source=[rows[tid]['name']for items in selected.values()for p in items for tid in p['tasks']]
        require(len(source)==len(set(source))==720,'parent order')
        before=random_hash()
        result=parent(net,selected,rows)
        require(random_hash()==before,'parent RNG')
        output=[x['name']for x in result['tape']]
        require(len(output)==720 and all(sorted(source[i:i+32])==sorted(output[i:i+32])
                for i in range(0,720,32)),'parent batches')
        live(net)
        tracker['parent']=dict(weights=expected[0],placement='cuda',rng=before,source=sha(pack(source)),completion=sha(pack(output)),
                               tape=sha(pack(result['tape'])),batches=[len(source[i:i+32])for i in range(0,720,32)])
        return result
    def second(net,add,native,prior):
        live(net)
        require(set(tracker)=={'parent'} and sha(pack(prior))==tracker['parent']['tape'],'wrong parent labels')
        expected_names={k:[a['name']for a in rows]for k,rows in add['bank'].items()}
        require(set(expected_names)=={'prefix','suffix'}and all(len(arr)==len(set(arr))==550 for arr in expected_names.values()),'side count')
        before=random_hash()
        gate,tapes=endpoint(cpu[0],add,native,prior)
        require(random_hash()==before,'endpoint RNG')
        require({k:[x['name']for x in v]for k,v in tapes.items()}==expected_names,'pair order')
        live(net)
        tracker['endpoint']=dict(weights=expected[0],placement='cpu',rng=before,source=sha(pack(expected_names)),tape=sha(pack(tapes)),
                                batches={k:[len(v[i:i+32])for i in range(0,550,32)]for k,v in expected_names.items()})
        return gate,tapes
    with patch.multiple(r,mknet=create,newlevels=first,endpoint_gate=second):yield
    require(set(tracker)=={'parent','endpoint'},'missing gate')
def files(root,seed):
    require(root==s.data('roots')and seed in SEEDS,'wrong cohort')
    here=root/str(seed)
    return (here/'training-pilot.json',here/'pilot-proof.json',here/'pilot-start.json',
            BASE/f'{seed}-start.json',BASE/f'{seed}-done.json')
def required(path):
    require(guided.owner.present(path),'missing pilot material '+name(path))
    return digest(path)
def reserve(path,document):
    require(not guided.owner.present(path),'previous receipt')
    path.parent.mkdir(parents=True,exist_ok=True)
    require(not guided.owner.present(path),'reservation appeared')
    b=pack(document)
    with path.open('xb')as handle:
        require(handle.write(b)==len(b),'short pilot')
        handle.flush();os.fsync(handle.fileno())
    require(required(path)==sha(b),'pilot request')
    return sha(b)
def precheck(root,seed):
    traces=list(files(root,seed))
    here=root/str(seed)
    traces.extend([here/'observed.json',here/'paired.json'])
    for j in range(1,12):
        marker=here/'A'/f'B{j:02}'/guided.owner.EARLY
        guided.owner.absence(marker)
        traces.append(guided.booking(marker))
    require(not any(guided.owner.present(p)for p in traces),'prior pilot or assessment')
def checked_json(p):
    require(guided.owner.present(p),'missing input')
    raw=p.read_bytes()
    require(required(p)==sha(raw),'input changed')
    return sha(raw),json.loads(raw)
def request(root,report,seed,declaration):
    files(root,seed)
    require(re.fullmatch('[a-f0-9]{64}',declaration)and tuple(report['seeds'])==SEEDS,'pilot authority')
    here=root/str(seed);reg=root/'registration.json';proof=here/'A/done.json'
    version,spec=checked_json(reg)
    require(spec['spec']==report,'different cohort')
    output,initial=checked_json(proof)
    return dict(declaration=declaration,setup=digest(ENTRY),cohort=version,teacher=output,
                parent=initial['semantic'],weights=initial['dev']['weights'],seed=seed,inputs=report['maps'])
def signed(root,report,seed,declaration,addresses):
    require(set(addresses)=={str(n)for n in SEEDS},'incomplete pilot manifest')
    result=request(root,report,seed,declaration)
    require(addresses[str(seed)]==sha(pack(result)),'changed pilot subject')
    return result
def verify(root,report,seed,declaration,addresses):
    pilot,support,lock,start,end=files(root,seed)
    doc=signed(root,report,seed,declaration,addresses)
    require(required(start)==required(lock)==sha(pack(doc)),'wrong pilot start')
    expected=dict(request=required(start),pilot=required(pilot),proof=required(support))
    require(required(end)==sha(pack(expected)),'wrong pilot close')
    sig,saved=checked_json(support);control,data=checked_json(pilot)
    require(expected['proof']==sig and expected['pilot']==control,'pilot changed')
    evidence=saved['devices']
    require(saved==dict(pilot=expected['pilot'],devices=evidence,request=expected['request']) and
            data['parent']==doc['weights']==evidence['parent']['weights']==evidence['endpoint']['weights']
            and evidence['parent']['placement']=='cuda'and evidence['endpoint']['placement']=='cpu'
            and sha(pack(data['tapes']))==evidence['endpoint']['tape']
            and sha(pack(data['levels']['tape']))==evidence['parent']['tape'],'pilot material')
    return dict(parent=data['parent'],gate=data['result'],control=expected['pilot'])
def install_for(root,report,seed,*,declaration,addresses):
    require(pin.verify()==PRE,'source drift')
    pilot,support,lock,start,end=files(root,seed)
    metadata=signed(root,report,seed,declaration,addresses)
    precheck(root,seed)
    key=reserve(start,metadata)
    require(reserve(lock,metadata)==key==required(start),'pilot reservation')
    devices={}
    with separate(devices):res=ORIGINAL(root,report,seed)
    require(res['control']==required(pilot)and devices['parent']['weights']==res['parent']==metadata['weights']and
            required(start)==required(lock)==key and pin.verify()==PRE,'reviewed pilot')
    proof=reserve(support,dict(pilot=res['control'],devices=devices,request=key))
    reserve(end,dict(pilot=res['control'],proof=proof,request=key))
    require(res==verify(root,report,seed,declaration,addresses),'end-to-end pilot')
    return res
@contextlib.contextmanager
def install(declaration,addresses):
    require(s.roots_gate is ORIGINAL,'unexpected evaluator')
    directory=s.data('roots')
    addresses=dict(addresses)
    report=checked_json(directory/'registration.json')[1]['spec']
    for seed in SEEDS:
        precheck(directory,seed)
        signed(directory,report,seed,declaration,addresses)
    used=[]
    def guarded(root,report,seed):
        require(len(used)<len(SEEDS)and seed==SEEDS[len(used)],'out of order')
        used.append(seed)
        return install_for(root,report,seed,declaration=declaration,addresses=addresses)
    with patch.object(s,'roots_gate',guarded):yield
    require(tuple(used)==SEEDS,'incomplete pilots')
