"""M-13. Validate transaction contents, not counts of markers. Read only. No model is installed."""
from bridge112 import *
import proofsources112 as legacy
import tempfile,zipfile,collections
MARK=X/'checks/usable'/digest(Path(__file__))[:10]
def candidates(base,t):
    ok=[]; refused={}
    for d in sorted(base.glob('gen-*')):
        if not (d/'COMMIT').is_file():refused[d.name]='incomplete';continue
        try:
            with codec():record=storage.load_one(d,t)
        except (ValueError,OSError,EOFError,KeyError,TypeError,RuntimeError,zipfile.BadZipFile) as err:
            refused[d.name]=type(err).__name__+': '+str(err).split(str(base))[-1][:190]
            continue
        ok.append((record,d))
    return ok,refused
def checked(folder,s,tag,audit=None):
    t,r=contract_of(folder,s,tag)
    require(t['branch']==tag,'branch')
    base=folder/s/tag
    good,bad=candidates(base,t)
    if audit is not None:audit.update(accepted=[d.name for v,d in good],rejected=bad)
    require(len(good)==1,'need one usable state')
    (m,st,tape,info),where=good[0]
    require(r==receipt(m),'paired digest')
    if t.get('codec')=='zlib':tape=zlib.decompress(tape)
    return r,m,tape,where
def example_ok(fn):
    try:v=fn()
    except (ValueError,OSError)as ex:return dict(verified=False,why=str(ex).split('C:')[0][:130])
    return dict(verified=True,key=v)
def fixtures(source,t,base):
    reg=source/'registration.json';m,md,tape,g=legacy.checked(source,'A',t)
    require(m==legacy.checked(source,'B',t)[0],'origin')
    contract=md['identity'];blob={f:(g/f).read_bytes() for f in ('state.pt','extra.json','tape.bin','receipt.json','COMMIT')}
    tag=pin(base,dict(protocol='Read selected generation, reject ambiguous, require paired evidence and contract',original=m,
            branch=t,source=name(source),simulated=True),[Path(__file__),Path(legacy.__file__),X/'bridge112.py',X/'engine112.py',reg,*[g/k for k in blob]])
    results={}
    for case in ('one','partial','mixed','duplicate','none','peer','bad-only','foreign'):
        with tempfile.TemporaryDirectory(dir=base)as tmp:
            root=Path(tmp);home=root/'A'/t
            save(root/'registration.json',reg.read_bytes())
            save(home/'contract.json',contract)
            for s in 'AB':save(root/'sync'/s/(t+'.json'),m if s=='A'or case!='peer' else dict(m,key='f'*64))
            if case not in ('none','bad-only'):
                for k,v in blob.items():save(home/'gen-ok'/k,v)
            if case not in ('one','peer'):
                for k,v in blob.items():
                    if case in ('none','partial')and k=='COMMIT':continue
                    if case in ('mixed','bad-only')and k=='tape.bin':v=v[:-1]
                    if case=='foreign':
                        altered=dict(md,identity=dict(contract,budget=contract['budget']+1))
                        altered['semantic']=sha(pack({k:v for k,v in altered.items()if k not in ('state','semantic')}))
                        if k=='receipt.json':v=pack(altered)
                        if k=='COMMIT':v=sha(pack(altered)).encode()
                    save(home/'gen-bad'/k,v)
            audit={}
            def original():
                with codec():return storage.load(home,contract)[0]['semantic']
            x=example_ok(original);y=example_ok(lambda:legacy.checked(root,'A',t)[0]['key'])
            z=example_ok(lambda:checked(root,'A',t,audit)[0]['key'])
            positive=case in ('one','partial','mixed','foreign')
            require(z['verified']==positive and x['verified']==(positive or case=='peer'),'resolution '+case)
            if positive:require(x['key']==z['key']==m['key'],'accepted wrong record')
            if case in ('mixed','foreign'):require(not y['verified'],'marker count risk not present')
            if case=='peer':require(y['verified'] and not z['verified'],'isolated witness')
            results[case]=dict(physical=x,old_single_read=y,paired=z,**audit)
    save(base/'verified.json',dict(registration=tag,proof=results))
    print(t,'verified',len(results),'old false refusals',[k for k,v in results.items()if v['paired']['verified'] and not v['old_single_read']['verified']])
def audit_series(folders):
    import re
    info={}
    for folder in folders:
        require(re.fullmatch('[a-zA-Z0-9_/-]+',folder)and not folder.startswith('/'),'bad folder')
        root=X/folder;require(root.resolve().is_relative_to(X),'root')
        stats=collections.Counter();records=[]
        tags=set.intersection(*[{p.stem for p in (root/'sync'/s).glob('*.json') if (root/s/p.stem/'contract.json').is_file()}for s in 'AB'])
        for t in sorted(tags):
            signal=read(root/'sync/A'/(t+'.json'))
            if not isinstance(signal,dict) or 'parts'not in signal:continue
            outputs=[]
            for arm in 'AB':
                values={}
                out=checked(root,arm,t,values)
                outputs.append((out[0],sha(out[2])))
                records.append(dict(arm=arm,stage=t,key=out[0]['key'],file_hash=out[1]['state'],**values))
                stats['accepted']+=1
                stats['other_candidates']+=len(values['rejected'])
            require(outputs[0]==outputs[1],'paired tape')
        require(stats['accepted']>0,'empty')
        entry=dict(reg=digest(root/'registration.json'),entries=records,stats=stats)
        info[folder]=entry
        print(folder,stats,flush=True)
    save(MARK/'observed'/(sha(pack(info))[:12]+'.json'),info)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='control':
        fixtures(X/'early','B06',MARK/'early')
        fixtures(X/'head','grpo-g4-grpo-s95002-family-fixed-r2-65536',MARK/'groups')
        print(name(MARK))
    elif sys.argv[1]=='proof':
        with patch.object(legacy,'checked',checked):legacy.run(sys.argv[2],'partial'in sys.argv)
    elif sys.argv[1]=='observe':audit_series(sys.argv[2:])
    else:raise ValueError('mode')
