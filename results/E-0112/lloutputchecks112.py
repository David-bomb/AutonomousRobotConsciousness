"""M-61. No training. The real peer check uses prepared receipts, never a sibling model."""
from scope112 import *
import cutlist112,lloutputs112 as tool,llproofchecks112 as q,early112 as peer
from unittest.mock import patch
from types import SimpleNamespace
ENTRY=Path(__file__);BASE=q.fix.BASE/digest(ENTRY)[:10];fix=q.fix
ORIGINAL={'A':'7fcc9c971da2ea20516cd0d235e90752b383d88195a42df88de7708f2c0b1654',
          'B':'34519d8dba52ddf0d55e9b51e65cf9a5ea4e96980c2ca77b9e8231b46c5f224e'}
def reference(base,label):
    p=fix.OLD/label/'reads'/(q.KEY+'.json')
    require(digest(p)==ORIGINAL[label],'input list moved')
    rows=read(p)
    inside=label=='A'and'B'or'A'
    previous=name(fix.OLD/'sync'/inside/(q.TAG+'.json'))
    require(sorted(set(rows))==rows and len(rows)==48 and [v for v in rows if v.startswith(name(fix.OLD)+'/')]==[previous],'old paths')
    return sorted(x if x!=previous else name(base/'sync'/inside/(q.TAG+'.json'))for x in rows)
def scenario(src,label,mode,hardened):
    root=BASE/('locked'if hardened else'former')/(mode+'-'+label)
    fixture=q.prepare(root,src)
    spec=fixture[0]
    _,state,tape,extra,events=src
    m=fix.committed(root/label/q.TAG,spec,state,tape,extra,events)[0]
    reads=reference(root,label);sig=sha(pack(reads))
    out=tool.reports(root,label,spec['registration'],m,reads)
    for k,(p,data) in out.items():
        if mode=='ready'or k=='peer' or k==mode:
            save(p,data if k!=mode else dict(conflict=True))
    start=q.tree(root);actions=[];real_attempts=[]
    delay=mode=='delayed'
    def supervisor(d,side,reg,*,restore):
        require(restore is True,'restore only')
        def sync(root_,side_,tag,entry):
            real_attempts.append('peer')
            peer.wait_peer(root_,side_,tag,entry)
            actions.append('sync')
            if delay:
                p=out['peer'][0]
                p.rename(p.with_name('before-late-change.json'))
                save(p,dict(conflict=True))
        with patch.object(fix.runner,'wait_peer',sync):
            if hardened:return tool.resume(d,side,reg,reads,sig)
            return fix.work(d,side,reg,restore=True)
    def write(path,body):
        if path==out['done'][0]:save(out['reads'][0],reads)
        return save(path,body)
    def exercise():
        with patch.object(q,'save',write),patch.object(q,'fix',SimpleNamespace(work=supervisor)):
            return q.worker_path(root,label,fixture,actions)
    if mode in ('ready','missing'):
        require(exercise()==q.PROOF and actions==['sync','apply'],'lost restore')
        require(mode!='ready'or set(q.tree(root))-set(start)=={name(root/label/'proof.json')},'changed files')
        end=q.tree(root)
        require(all(end.get(p)==v for p,v in start.items()),'modified existing publication')
        actions.clear()
        require(exercise()==q.PROOF and actions==['sync','apply']and q.tree(root)==end,'idempotence')
        return dict(proof=q.PROOF,peer=len(real_attempts),inputs=sig)
    if hardened:
        expected='peer' if delay else mode
        err=q.denied(exercise,'foreign LLDS '+expected)
        require(actions==(['sync']if delay else [])and len(real_attempts)==int(delay),'late reject')
        if not delay:require(q.tree(root)==start,'modified output')
    elif mode=='delayed':
        require(exercise()==q.PROOF and actions==['sync','apply'],'old late peer')
        err='accepted after peer change'
    else:
        err=q.denied(exercise,'first mismatch'if mode=='peer'else'conflict')
        require(actions==([]if mode in ('local','peer')else['sync','apply']),'baseline order')
    return dict(actions=actions,peer=len(real_attempts),reason=err.replace(str(root),'copy'))
def run():
    require(not BASE.exists()and q.pin.verify()==q.PRE,'already issued or code drift')
    src={k:q.source(k)[0]for k in 'AB'}
    positive={mode+'-'+label:scenario(src[label],label,mode,True)for mode in ('ready','missing')for label in 'AB'}
    comparisons={mode:[scenario(src['A'],'A',mode,v)for v in (False,True)]for mode in
                 ('report','done','reads','local','peer','delayed')}
    require(q.pin.verify()==q.PRE,'source selection')
    return dict(code=digest(ENTRY),kernel=digest(tool.ENTRY),original=ORIGINAL,accepted=positive,compared=comparisons,
        limits='Mock learner state transfer and reads publication, real generation validation and early.wait_peer. No model execution.')
if __name__=='__main__':
    data=run()
    print(name(BASE),save(BASE/'verified.json',data))
