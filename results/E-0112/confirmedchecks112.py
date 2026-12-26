"""M-55/M-63. Faults only on isolated copies, each written once. Never rerun policy code."""
from scope112 import *
import cutlist112,confirmedstates112 as new,proofsources112 as legacy
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/confirmed-controls'/digest(ENTRY)[:10]
SIGNED={
    "confirmedstates112.py": "a2f2de002a1f3555dc6144ffe5295fe2565102e06cfb0fc73002ceee77e95e21",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/frozen.json": "ca44eb2c4531f1bee5250424759ab4f978d1dd12cb307ad72409717bccf1ee92",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/registration.json": "00f73fb314c0721e39af23978cc76135571586cad7c991fb1fe34c8fd817691b",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/receipt.json": "ae0d2e2afa79c2ef91584954db8c4356578ad76c3378c08f284350f58c1291cb",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/independent/M1-1024/contract.json": "0b895257f987f8334accade2555ec23fcdfbe8a351ffbe4bff01f046eaa64652",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/independent/M1-1024/gen-e0887c8eabce409e8bfa7a8c6f6fde0b/state.pt": "b20befe9e1d3858f8877cf898be54e36140999c117c6e5d5c73a15e86e30b134",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/independent/M1-1024/gen-e0887c8eabce409e8bfa7a8c6f6fde0b/tape.bin": "720c6af3c9e8c31930f7248e6be703fee75f86d7b80b04092a94c9a16176de01",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/independent/M1-1024/gen-e0887c8eabce409e8bfa7a8c6f6fde0b/extra.json": "8a24a56641d818d292884671f5a1b7b2e6a9411a0106875c62f5002fd1579b2d",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/independent/M1-1024/gen-e0887c8eabce409e8bfa7a8c6f6fde0b/receipt.json": "b7f4eb874be71e804af8cfa100942a356a267b95ef98fd2a4d603fa36b59c4d9",
    "checks/dispersion/fcd9cbfbda/local/archive/96001/independent/M1-1024/gen-e0887c8eabce409e8bfa7a8c6f6fde0b/COMMIT": "2e834fdca109379228aac7da512a4ac404bc339470dd981139cb505e7e997658",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/frozen.json": "ce6761ae76b75f750d3670b58709c6a0006156b522f3b1cfca57f08ab9b7ed0d",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/registration.json": "200579ec8606c401aea4b8b71f5667555da1773721cffff966120c4821bc34f4",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/receipt.json": "7717b1f6e562da0efeec392c983098a59342349b97d72b5093305ecc7841238a",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/independent/M1-1024/contract.json": "59c67085cf7e5574c31fec0b1c1d2bd3e0fb5159da1a4034610c77db5612f66c",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/independent/M1-1024/gen-27cba5305d5f4cf7892d7f35a247ae59/state.pt": "c1ee92d5f01a327c69db43986a8dc013cb26c14899ef2b48a48f30e7c9bae972",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/independent/M1-1024/gen-27cba5305d5f4cf7892d7f35a247ae59/tape.bin": "d3966361e21b8602d76efb67989b9cbf2fb88ad3557a5aed07c49287a56bd2e5",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/independent/M1-1024/gen-27cba5305d5f4cf7892d7f35a247ae59/extra.json": "973e54f646e9eb69c131eba8130ab84238cd75db810e4e64f1de171c7254befa",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/independent/M1-1024/gen-27cba5305d5f4cf7892d7f35a247ae59/receipt.json": "1223327f056e503af0055395136f4ab17d8699af9262711724b862ee9b77a389",
    "checks/dispersion/fcd9cbfbda/local/archive/96002/independent/M1-1024/gen-27cba5305d5f4cf7892d7f35a247ae59/COMMIT": "7318b255fce87df63326fb217b4673a172d5ef7abb4bb800fb11ab5fdc5db829"
}
N=96001;ARM='archive';TAG=new.TAG
CASES=('clean','partial','broken','duplicate','distinct','weights','state')
def pins():
    s=new.fixed()
    require(all(new.file(X/k)==v for k,v in SIGNED.items()),'control input changed')
    return dict(control=digest(ENTRY),snapshot=SIGNED,**s)
def put(p,b):
    require(p.is_relative_to(BASE)and '..'not in p.parts and not p.exists(),'control output')
    p.parent.mkdir(parents=True,exist_ok=True)
    require(new.canonical(p.parent)==p.parent,'unsafe destination')
    with p.open('xb')as f:
        require(f.write(b)==len(b),'short write')
        f.flush();os.fsync(f.fileno())
    require(new.file(p)==sha(b),'output')
def create(case,src,other):
    root=BASE/case/'local'
    source=new.LOCAL/ARM/str(N);home=root/ARM/str(N)
    for k in ('registration.json','frozen.json'):put(root/k,(new.LOCAL/k).read_bytes())
    for k in ('registration.json','frozen.json','receipt.json'):put(home/k,(source/k).read_bytes())
    # Adapt the independent receipt to the paired reader's expected directory.
    put(home/'sync/independent'/(TAG+'.json'),(source/'receipt.json').read_bytes())
    d=home/'independent'/TAG
    put(d/'contract.json',(source/'independent'/TAG/'contract.json').read_bytes())
    files={k:(src/k).read_bytes()for k in new.FILES}
    if case in ('weights','state'):
        m=json.loads(files['receipt.json'])
        if case=='weights':m['weights']=read(other/'receipt.json')['weights']
        else:
            files['state.pt']=(other/'state.pt').read_bytes()
            m['state']=sha(files['state.pt'])
        files['receipt.json']=pack(m)
        files['COMMIT']=sha(files['receipt.json']).encode('ascii')
    if case in ('duplicate','distinct','broken','partial'):
        more=dict(files)
        if case=='partial':
            more={'extra.json':pack({'partial':True})}
        if case=='broken':
            more['state.pt']=files['state.pt'][:128]
            more['extra.json']=pack({'stale':True})
        if case=='distinct':
            extra=json.loads(more['extra.json'])
            more['extra.json']=pack(dict(extra,another=True))
            m=json.loads(more['receipt.json']);m['extra']=sha(more['extra.json'])
            m['semantic']=sha(pack({k:v for k,v in m.items()if k not in ('state','semantic')}))
            more['receipt.json']=pack(m);more['COMMIT']=sha(more['receipt.json']).encode('ascii')
        for k,b in sorted(more.items(),key=lambda z:z[0]=='COMMIT'):put(d/'gen-000'/k,b)
    for k,b in sorted(files.items(),key=lambda z:z[0]=='COMMIT'):put(d/'gen-111'/k,b)
    return root,home,d
def attempt(f):
    try:v=f()
    except (ValueError,TypeError,KeyError,OSError)as e:return dict(ok=False,error=type(e).__name__+': '+str(e)[:128])
    return dict(ok=True,value=v)
def check(case,entry,other):
    m=entry[1][0];want=m['weights'];foreign=other[1][0]['weights']
    root,home,d=create(case,entry[2],other[2])
    before=new.snapshot(d)
    def earlier():
        with patch.object(new.cost,'ROOT',root):
            return new.cost.analyze(ARM,N,digest(root/'registration.json'),read(root/'registration.json')['spec'],read(root/'frozen.json'))['final']
    old=attempt(earlier)
    second=attempt(lambda:legacy.checked(home,'independent',TAG)[1]['weights'])
    def full():
        proof,data,p=new.participant(root,ARM,N)
        require(data[0]==m and p==d/'gen-111'and data[2]==entry[1][2] and data[3]==entry[1][3],'bad candidate')
        return proof
    checked=attempt(full)
    accepted,rejected=new.sealed.candidates(d,m['identity'])
    expected_active={'partial':1,'broken':1,'clean':1,'duplicate':2,'distinct':2,'weights':0,'state':0}[case]
    require(len(accepted)==expected_active and len(rejected)==len(before)-1-expected_active,'invalid candidate count')
    require(checked['ok']==(expected_active==1)and new.snapshot(d)==before,'selection or mutation '+case)
    require(old['ok']==(case in ('clean','weights','state'))and second['ok']==(case in ('clean','partial','state')),'historical outcome '+case)
    if old['ok']:require(old['value']==(foreign if case=='weights'else want),'unexpected result')
    if second['ok']:require(second['value']==want,'reported value')
    if case=='weights':require('binding'in rejected['gen-111'],'semantic check')
    if case=='state':require('component digest'in rejected['gen-111'],'parts check')
    keys=[x[0]['semantic']for x,p in accepted]
    if case in ('duplicate','distinct'):require(len(set(keys))==(1 if case=='duplicate'else 2),'tie control')
    return dict(previous_cost=old,previous_paired=second,checked=checked,keys=keys,rejected=rejected,files=before)
def main():
    require(not BASE.exists(),'already exercised')
    new.sealed.storage.torch.set_num_threads(1)
    originals=pins()
    a,b=[new.participant(new.LOCAL,ARM,n)for n in (N,N+1)]
    require(a[1][0]['weights']!=b[1][0]['weights']and a[2]!=b[2],'distinct sources')
    put(BASE/'before.json',pack(originals))
    out={case:check(case,a,b)for case in CASES}
    require(pins()==originals,'source mutation')
    answer=dict(controls=out,before=digest(BASE/'before.json'),after=sha(pack(pins())),
           scope='Two M1 local sources and synthetic neighbors. Paired reader uses a mirrored independent receipt. No new evaluation.')
    put(BASE/'verified.json',pack(answer))
    print(name(BASE),digest(BASE/'verified.json'),flush=True)
if __name__=='__main__':main()
