"""Verify every settled state and per-branch read receipt after the interruption.
No training or recovery by search. During resume compare all prior evidence by SHA.
"""
from scope112 import *
import bridge112 as b
from pathlib import Path
import sys
HERE=Path(__file__)
OUT=X/'checks/interruption'/digest(HERE)[:10]
def run(label,when):
    b.torch.set_num_threads(1)
    require(label.isalnum() and when in ['before','after'],'mode')
    base=OUT/label
    if when=='after':
        prior=read(base/'before.json')
        for path,h in prior['preserved'].items():
            require(digest(D/path)==h,'changed historical result '+path)
        nxt=prior['next'];root=X/'first'
        for side in 'AB':
            require(digest(root/side/nxt/'contract.json')==prior['contracts'][side],'changed attempt')
        c=read(root/'A'/nxt/'contract.json')
        a,r=[b.receipt(b.fetch(root,s,nxt,'groups',c['budget'])[0])for s in 'AB']
        require(a==r,'resume mismatch')
        save(base/'after.json',dict(before=digest(base/'before.json'),preserved=len(prior['preserved']),first=nxt,paired=a))
        print(name(base),'unchanged',len(prior['preserved']),nxt,a['key']);return
    root=X/'first'
    for k in ('verified.json','STOP'):
        require(not (root/k).exists(),'already ended')
    b.setup()
    reg,spec=b.registered_spec(root)
    ordered=spec['order'];paired={};cuts=0;paired_steps=0;count=0
    for key in ordered:
        facts=[root/s/'reports'/(key+'.json')for s in 'AB']
        if not any(p.exists()for p in facts):break
        x,y=[read(p)for p in facts]
        require(x==y and len(x)==len(spec['programs'][key]),'reports')
        for s in 'AB':
            records=read(root/s/'reads'/(key+'.json'))
            require(len(records)==len(set(records))>0,'read records')
        prev=None
        for line,c in zip(x,spec['programs'][key],strict=True):
            tag=key+'-'+str(c['budget'])
            require(line['stage']==tag,'stage')
            a,m=[b.fetch(root,s,tag,'groups',c['budget'])[0]for s in 'AB']
            require(b.receipt(a)==b.receipt(m) and a['semantic']==line['key'],'checkpoint')
            require(a['identity']['config']==c and all(a['end'][k]==line[k] for k in ('commands','updates','groups')),'config')
            if prev is not None:require(a['identity']['parent']==prev,'continuation parent')
            prev=a['semantic'];cuts+=1
        paired[key]=x;count+=1;paired_steps+=x[-1]['commands']
    require(0<count<len(ordered),'proper prefix')
    nxt=ordered[count]+'-'+str(spec['programs'][ordered[count]][0]['budget'])
    for side in 'AB':
        require(len(list((root/side/'reports').glob('*.json')))==count,'noncontiguous')
        require([p.name for p in (root/side/nxt).iterdir()]==['contract.json'],'unexpected partial record')
    require(not list(root.rglob('*.part')),'partial write')
    sha_all={name(p):digest(p) for p in root.rglob('*') if p.is_file()}
    save(base/'before.json',dict(registration=reg,next=nxt,contracts={s:digest(root/s/nxt/'contract.json')for s in 'AB'},preserved=sha_all,
        complete=paired,commands=paired_steps,branches=count,cuts=cuts,code=digest(HERE),resume='same registration, consume confirmed generations, restart uncommitted block from its own original seed'))
    print(name(base),count,cuts,paired_steps,nxt,len(sha_all),reg)
if __name__=='__main__':run(*sys.argv[1:])
