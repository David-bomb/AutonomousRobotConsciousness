from align110 import *
from history110 import oldstate
def state_archive():
    t=setup()
    table={}
    for k in ('R40','M1','D43','L38'):
        hist=oldstate(oldfile(d(k).parent/'state.pt'))
        home=BR/(k+'-hist')
        b=thresholds(k)[-1]
        point=read(home/'closed.json')['points'][str(b)]
        if online(k):
            frame=next(f for f in (home/'generations').iterdir()if (f/'COMMIT').read_text()==point['key'])
            check(digest(frame/'receipt.json')==point['key'],k)
            st=decode((frame/'state.pt').read_bytes(),read(frame/'receipt.json'))
            old=dict(adam=hist['adam'],rng=hist['rng'],cpu=hist['cpu'],cuda=hist['cuda'],queue=normalized(hist['schedule']),history=hist['history'],
                     counters={n:hist[n]for n in ('groups','commands','updates')},net=dict(hist['net']))
            new=dict(adam=st['adam'],rng=st['rng']['shuffle'],cpu=st['rng']['cpu'],cuda=st['rng']['gpu'],queue=st['queue'],history=st['history'],
                     counters=st['counters'],net=dict(st['net']))
        else:
            st=frozen(filesame(home/str(b)/'state.pt',point['files']['state.pt']))
            old=dict(adam=hist.get('adam',hist.get('optim')),rng=hist['rng'],net=dict(frozen(w(k))['state']))
            new=dict(adam=st['adam'],rng=st['rng']['sampler'],net=dict(st['net']))
        table[k]={key:dict(old=fingerprint(old[key]),strict=fingerprint(new[key]),same=fingerprint(old[key])==fingerprint(new[key])) for key in old}
        print(k,{key:v['same'] for key,v in table[k].items()})
    return table
def interruption():
    folder=Z/'interrupted/000001-733a7e3589fe'
    m=read(Z/'interrupted/files.json')
    h=read(next(folder.glob('*.part')))
    for p in folder.iterdir():filesame(p,m['files'][name(BR/'R40-oldg/generations'/folder.name/p.name)])
    check(not (folder/'COMMIT').exists() and digest(folder/'groups.jsonl')==h['segment'],'Orphan')
    body=decode((folder/'state.pt').read_bytes(),h)
    path=BR/'R40-oldg/generations'
    fresh=next(path.glob('000001-*'))
    v=read(filesame(fresh/'receipt.json',(fresh/'COMMIT').read_text()))
    saved=decode((fresh/'state.pt').read_bytes(),v)
    same={k:h[k]==v[k]for k in ('parts','segment','prefix','end','registration','parent','budget','budgets')}
    check(all(same.values())and parts(saved)==parts(body),'R40 recovery')
    result=dict(files=digest(Z/'interrupted/files.json'),archive=digest(filesame(Z/'interrupted/R40-oldg.zip',m['archive'])),before=name(folder),after=name(fresh),end=h['end'],same=same,
                rolled_back_to=0,source='Part file was compared only after the clean repeat. No state was applied from it.',parts=v['parts'])
    print('interrupted',same,flush=True)
    return result
def r45():
    old=oldstate(oldfile(d('R45').parent/'state.pt'))
    state=old['adam']['state']
    h=read(Z/'verified/R45-hist.json')['points']['1024']
    check(all(int(v['step'])==10 and not v['exp_avg'].count_nonzero() and not v['exp_avg_sq'].count_nonzero() for k,v in state.items()if k!=6),'R45')
    return dict(archive_full=old['updates'],archive_wall=int(state[6]['step']),archive_frozen=10,selected=h['updates'],selected_frozen=h['counters']['flat'],
           earlier_attempt='Full-counter check aborted before first post-update receipt. Confirmed zero step reused. Exact per-parameter counters recomputed from registered minibatches.')
if __name__=='__main__':
    table=state_archive()
    r=interruption()
    bind(Z/'evidence.json',dict(states=table,interrupted=r,R45=r45(),code=digest(Z/'evidence110.py')))
