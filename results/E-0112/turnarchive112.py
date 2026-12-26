"""H-33. Freeze both signed refusals and the S37, teacher and input witnesses before the new branch."""
from scope112 import *
import cutlist112
import side112 as std, guide112 as alt
import collections
ENTRY=Path(__file__);BASE=X/'checks/turn-admission'/digest(ENTRY)[:10]
PANEL=X/'checks/pilot-register/95feef932f'
REGISTER=BASE/'before.json'
def refusal(p):
    require(p in (std.SIDESET,alt.SAFE_SIDE)and (p/'STOP').is_file()and not (p/'verified.json').exists(),'not a refusal')
    message='insufficient supervision'if p==std.SIDESET else 'insufficient direct supervision'
    require(read(p/'STOP')['returncode']!=0,'stop')
    info=read(p/'A/done.json')
    require(info['registration']==digest(p/'registration.json')and not info['gate'],'wrong decision')
    for s in 'AB':
        require(read(p/s/'done.json')==info==read(p/'sync'/s/'complete.json')and digest(p/s/'result.json')==info['result'],'both receipts')
        v=read(p/s/'result.json')
        require(digest(p/s/'native-states.npz')==v['file']and len(v['cases'])==720,'refused payload')
        require(any('ValueError: '+message in f.read_text('utf-8',errors='replace')for f in p.glob(s+'-*.log')),'missing diagnosis')
        for k,h in v['cases'].items():
            f=p/s/'tasks'/(k+'.json');require(digest(f)==h,'changed label')
            d=read(f)
            if 'file'in d:require(digest(f.with_suffix('.npz'))==d['file'],'changed orientations')
    return info
def paths():
    p=std.own_graduate('S37')
    files=[ENTRY,Path(cutlist112.__file__),*alt.GCODE,Path(std.__file__),Path(alt.__file__),
        X/'lengths112.py',X/'walkproof112.py',X/'servicerules112.py',X/'supportlist112.py',X/'corridor112.py',
        *std.raw_inputs(),std.shelf()/'eligibility.json',std.shelf()/'verified.json',PANEL/'registered.json',
        PANEL/'live.json',PANEL/'direct.json',PANEL/'panel.json',PANEL/'pilot.md',A/'seal.json']
    for home in (std.INVENTORY,std.LAYOUT,p[0],std.PAIRS/'second'):
        file=home/'registration.json';proof=home/'verified.json'
        require(digest(file)==read(proof)['registration'],'registration')
        files.extend([file,proof])
        files.extend(D/k for k in read(file)['source']if k.endswith('.py'))
    for arm in 'AB':
        files.extend(std.packed_parent(p,arm));files.extend(std.layout_files(arm))
        files.extend(std.layout_files(arm,std.INVENTORY));files.extend(std.teacher_files(std.PAIRS/'second',arm))
    for home in (std.SIDESET,alt.SAFE_SIDE):
        files.extend([home/'registration.json',home/'STOP',*home.glob('*.log')])
        for s in 'AB':
            files.extend([home/s/x for x in ('result.json','native-states.npz','read-set.json','done.json')])
            files.append(home/'sync'/s/'complete.json')
            files.extend(x for x in (home/s/'tasks').iterdir()if x.suffix in ('.npz','.json'))
    return sorted(set(files),key=name)
def reason():
    original=read(std.shelf()/'hist/result.json')
    prior={q['task']for q in original['parents']if not q['helpful']}
    require(len(prior)==12 and read(std.shelf()/'verified.json')['result']==digest(std.shelf()/'hist/result.json'),'historical protective')
    src=read(PANEL/'panel.json');direct=read(alt.SAFE_SIDE/'A/result.json')
    transition={};tally=collections.defaultdict(collections.Counter)
    for k,item in src.items():
        state=item['state'];role='absent'
        if k in direct['cases']:
            p=alt.SAFE_SIDE/'A/tasks'/(k+'.json')
            require(digest(p)==direct['cases'][k],'bound row')
            d=read(p)
            is_native=d.get('method')=='native-first-only'
            require(is_native==(state=='withheld'),'provenance')
            v=d['original']['success'];w=d.get('counterfactual')
            role=str(int(v))+'->'+('same'if w is None else str(int(w['success'])))
            tally[state][role]+=1
        if k in prior:transition[k]=dict(name=item['name'],state=state,result=role)
    require(set(transition)==prior,'prior coverage')
    return dict(matrix=tally,previous=transition)
def verify(copy):
    std.cpu_only()
    for folder in (std.SIDESET,alt.SAFE_SIDE):refusal(folder)
    p=std.own_graduate('S37');meta=std.pair_input(p)
    require(p[1:]==('S37-128','updates',128)and read(std.SIDESET/'registration.json')['spec']['teacher']==std.binding('A'),'training conditions')
    results={};seen=set();n=0;z=0
    for f in paths():
        require(permitted(f)and not cutlist112.forbidden(f)and f.is_file()and not f.is_symlink(),'scope '+name(f))
        key=digest(f);out=BASE/'files'/key
        if key not in seen:
            if copy:save(out,f.read_bytes())
            require(digest(out)==key,'archive copy')
            seen.add(key);z+=out.stat().st_size
        size=f.stat().st_size;n+=size
        results[name(f)]=dict(sha256=key,bytes=size)
    record=dict(code=digest(ENTRY),evidence=reason(),inputs=results,parent=meta,seed=95002,budget=128,
        count=len(results),bytes=n,stored=z,unique=len(seen),layout='Each files/<sha256> contains the exact bytes; no compression or reference to original path.',
        protocol='Two refusals retained, 340 certified tasks unchanged. Direct and half-turn diagnostics for every other task. Take direct if decisive, otherwise rotation if decisive. Require 45 positive, 6 families, 15 outside the pilot, 8 protective. No dev selection.')
    if copy:save(REGISTER,record)
    require(read(REGISTER)==record,'pre-existing snapshot')
    print(name(REGISTER),digest(REGISTER),len(results),n,z,record['evidence']['matrix'])
    print(dict(collections.Counter((r['state'],r['result'])for r in record['evidence']['previous'].values())))
if __name__=='__main__':
    require(sys.argv[1]in ('before','check'),'mode')
    verify(sys.argv[1]=='before')
