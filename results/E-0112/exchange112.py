"""H-02. Check atomic local publication plus independent peer commitments on disposable copies."""
from scope112 import *
import torn112 as test,bridge112 as exchange
import tempfile
from unittest.mock import patch
ROOT=X/'checks/exchange'/digest(Path(__file__))[:10]
START=[
 ('early','B12'),('ppo','fam4'),('extra-coverage','last-missing'),
 ('providers/mean22','llds-g32-mean22-s95002-leader-transfer-65536'),
 ('roads/decision','grpo-g32-grpo-s95002-decision-eight-131072'),
 ('preparations/return-mc','return-mc-512'),('cross/W0','W0-128'),('cross/A00','A00-12288'),
 ('online/A01','grpo-g4-own-achieved-more-s95002-achieved-elite-transfer-4096')]
def probes(key,tag):
    folder=X/key
    reg=(folder/'registration.json').read_bytes()
    require(read(folder/'verified.json')['registration']==sha(reg),'registration')
    arm='A'
    a=folder/arm/tag
    t=read(a/'contract.json')
    require(t['branch']==tag and t['registration']==sha(reg),'origin')
    mode=t['unit'];n=t['budget']
    def fetch(at):
        if mode=='commands':
            s,v=exchange.early_source(arm,tag,at);return s,exchange.fingerprint(v)
        m,v,_,_=exchange.fetch(at,arm,tag,mode,n)
        return m['semantic'],exchange.fingerprint(v)
    anchor=fetch(folder)
    mark=read(folder/'sync/A'/(tag+'.json'))
    require(anchor[0]==mark['key']and mark==read(folder/'sync/B'/(tag+'.json')),'peer')
    body,=[p for p in a.glob('gen-*') if (p/'COMMIT').is_file() and read(p/'receipt.json')['semantic']==anchor[0]]
    pieces={f:(body/f).read_bytes() for f in ('state.pt','tape.bin','extra.json','receipt.json','COMMIT')}
    items={}
    dest=ROOT/key/tag
    parent=test.pin(dest,dict(branch=tag,unit=mode,budget=n,source=name(a),anchor=anchor,registration=sha(reg),
          choose='published exact budget with same parent and both matching receipts',role='read-only'),
          [Path(__file__),Path(test.__file__),Path(exchange.__file__),X/'engine112.py',*[(folder/'sync'/s/(tag+'.json'))for s in 'AB']])
    with patch.object(test,'BASE_TORN',dest):
        basic=test.case('generation',a)
    with tempfile.TemporaryDirectory(dir=dest)as tmp:
        base=Path(tmp)
        for k in ('no-second','no-first','cut','disagree','stale-both','common-wrong-component','registration',
                  'budget','old-parent','uncommitted','torn-neighbour','clean'):
            trial=base/k
            save(trial/'registration.json',b'{}'if k=='registration'else reg)
            sub=trial/arm/tag
            q=t if k not in ('budget','old-parent')else (dict(t,budget=n+1) if k=='budget'else dict(t,parent='other'))
            save(sub/'contract.json',q)
            for s in 'AB':
                if (s=='A'and k=='no-first')or(s=='B'and k=='no-second'):continue
                receipt=mark
                if k=='stale-both' or (s=='B' and k=='disagree'):receipt=dict(mark,key='0'*64)
                if k=='common-wrong-component':receipt=dict(mark,parts=dict(mark['parts'],rng='0'*64))
                save(trial/'sync'/s/(tag+'.json'),pack(receipt)[:-1]if k=='cut'and s=='A'else receipt)
            for name_,v in pieces.items():
                if k=='uncommitted' and name_=='COMMIT':continue
                save(sub/'gen-local'/name_,v)
            if k=='torn-neighbour':
                save(sub/'gen-tail'/'COMMIT',pieces['COMMIT'])
                save(sub/'gen-tail'/'receipt.json',pieces['receipt.json'][:-7])
            if k in ('clean','torn-neighbour'):
                require(fetch(trial)==anchor,'wrong recovery')
                items[k]='same state'
            else:items[k]=test.fails(lambda:fetch(trial))
    require(fetch(folder)==anchor,'input changed')
    return save(dest/'verified.json',dict(registration=parent,initial=anchor,source=key,tag=tag,components=basic,peer=items))
def run(args):
    test.cpu_only()
    if args==['initial']:pairs=START
    else:
        require(args and all(re.fullmatch(r'[A-Za-z0-9_/-]+@[A-Za-z0-9_-]+',v)for v in args),'worker@tag')
        pairs=[v.split('@')for v in args]
    out={}
    for k,t in pairs:
        h=probes(k,t);entry=read(ROOT/k/t/'verified.json')
        out[k+'/'+t]=dict(proof=h,basic=len(entry['components']['cases']),peer=len(entry['peer']))
    report=dict(check=digest(Path(__file__)),rows=out,total=sum(i['basic']+i['peer']for i in out.values()))
    dest=ROOT/('initial.json' if args==['initial']else sha(pack(report))[:12]+'.json')
    save(dest,report);print(name(dest),report['total'],flush=True)
if __name__=='__main__':run(sys.argv[1:])
