"""Independent U46 continuous comparator + T46 continuation from an immutable 128-update cut."""
from phasefit112 import *
TREF=X/'checks/start-fit/65cfc4f07a'
RESULT=X/'checks/continue-fit'/digest(Path(__file__))[:10]
def align(t,ab,old,new,b):
    token=t+'-'+str(b);a=old/'hist'/token;w=new/'hist'/token
    left=obtain(a,read(a/'contract.json'));right=obtain(w,read(w/'contract.json'))
    equal=dict(proof=receipt(left[0])==receipt(right[0]),net=initial_weights(left[1]['net'])==initial_weights(right[1]['net']),
           tape=left[2]==right[2],details=left[3]==right[3],parts={k:fingerprint(left[1][k])==fingerprint(right[1][k]) for k in STATE})
    require(all(equal.values()) and all(equal['parts'].values()),'continuation differed '+token)
    return dict(comparison=ab,proof=equal,source=receipt(left[0]),end=left[0]['end'])
def reproduce(kind):
    setup();old=TREF if kind=='T46' else uref()
    url=RESULT/kind
    reg=digest(old/'registration.json');base=read(old/'verified.json')
    require(base['registration']==reg,'old reference')
    arm='resume after 128 vs continuous' if kind=='T46' else 'continuous vs resume after 64'
    audit=pin(url,dict(stage=kind,reference=reg,comparison=arm,scope='same contracts under separate registration',device=profile(torch)),
              [Path(__file__),Path(teach112.__file__),X/'turnfit112.py',*EXTRA,old/'registration.json',old/'verified.json'])
    if (url/'verified.json').is_file():
        require(read(url/'verified.json')['registration']==audit,'experiment')
        print('already done',kind);return
    work=url/'attempts'/uuid.uuid4().hex;work.mkdir(parents=True)
    save(work/'registration.json',(old/'registration.json').read_bytes())
    thresholds=schedule()[kind]['thresholds']
    if kind=='T46':
        d=old/'hist/T46-128';out=work/'hist/T46-128'
        current=obtain(d,read(d/'contract.json'))
        save(out/'contract.json',(d/'contract.json').read_bytes())
        g,=[q for q in d.glob('gen-*') if (q/'COMMIT').is_file() and read(q/'receipt.json')==current[0]]
        for k in ('state.pt','tape.bin','extra.json','receipt.json','COMMIT'):save(out/g.name/k,(g/k).read_bytes())
        start,src=start_train('hist');panel,tr,stats=view_data(kind,'hist')
        res,report=fit_start(work,'hist',reg,history_parent('R45'),(start,src,panel['head'],stats),schedule()[kind])
    else:
        z,tr,native=canonical('W48','hist')
        raw,sample,proof=service_data('R48','hist')
        start=history_parent('R48')
        re,m=compile_teacher(start[1]['net'],raw,sample,True)
        with context_fit():res,report=teach112.fit_teacher(work,'hist',reg,start,teaching_settings(),thresholds,re,m,z,native)
    values={str(b):align(kind,arm,old,work,b) for b in thresholds}
    require(report==base['track'],'whole sequence')
    save(url/'verified.json',dict(registration=audit,destination=name(work),end=receipt(res[0]),comparisons=values))
    print(kind,name(url),res[0]['semantic'],flush=True)
if __name__=='__main__':
    for k in sys.argv[1].split(','):reproduce(k)
