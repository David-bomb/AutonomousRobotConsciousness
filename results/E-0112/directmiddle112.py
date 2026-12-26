"""H-04. Direct intermediate greedy actions on native training tasks only. No optimizer or dev access."""
from scope112 import *
import cutlist112
import freshcopy112 as disk, middle112 as mid, shape112 as src, walkproof112 as rules
import numpy as np, torch
from unittest.mock import patch
from collections import Counter
import io
ENTRY=Path(__file__);BASE=X/'checks/training-middle'/digest(ENTRY)[:10]
def change(x,y):
    return next((j+1 for j,(a,b) in enumerate(zip(x,y))if a!=b),None)
def blocks(p,registration,rows):
    # A complete 96-ride block and all associated inputs are immutable. Reuse only the signed common generation.
    play=src.act.train_play()
    pos=0
    def segment(net,rr):
        nonlocal pos
        require(rr==rows[pos:pos+96]and len(rr)==96,'wrong order')
        area=p/'blocks'/('%04d'%pos);pos+=96
        index=area/'receipt.json';t=area/'trips.json';v=area/'values.npz'
        key=dict(registration=registration,grid=sha(pack(rr)),block=pos-96)
        if not index.is_file():
            native,data=play(net,rr)
            flat=[u for row in data for u in row]
            buf=io.BytesIO()
            np.savez(buf,n=np.array([len(row)for row in data]),x=torch.stack([r[0]for r in flat]).numpy(),
                    q=torch.stack([r[1]for r in flat]).numpy(),a=np.array([r[2]for r in flat]))
            save(index,dict(key=key,trips=save(t,native),vectors=save(v,buf.getvalue())))
        meta=read(index)
        require(meta['key']==key and meta['trips']==digest(t),'block generation')
        raw=src.read_probe(v,meta['vectors']);trips=read(t)
        x,q,a,n=[torch.from_numpy(raw[k])for k in ('x','q','a','n')]
        require(len(trips)==len(n)==96 and len(x)==len(q)==len(a)==int(n.sum()) and int(n.min())>=1 and
             torch.equal(net.head(x).argmax(1),a) and torch.equal(q.argmax(1),a),'block actions')
        offset=0;data=[]
        for r,m in zip(trips,n.tolist(),strict=True):
            group=[(x[i],q[i],int(a[i]))for i in range(offset,offset+m)]
            require(r['commands'].startswith(''.join(str(u[2])for u in group)),'command ledger')
            data.append(group);offset+=m
        return trips,data
    return lambda:segment
def link(p):
    z=read(p/'verified.json')
    require(z['registration']==digest(p/'registration.json'),'registration '+name(p))
    return z
def generation(archive,m):
    require(archive['level']=='M1'and archive['graph']==digest(disk.CHAIN/'M1.json')and
            archive['count']==len(archive['files']),'archive cut')
    early=disk.BASE/'S38.json'
    require(archive['files'][name(early)]['sha256']==digest(early),'early manifest')
    history=read(early)
    require(history['level']=='S38'and history['graph']==digest(disk.CHAIN/'S38.json'),'early cut')
    for f in m:
        book=history if f==src.LAYOUT/'verified.json'else archive
        row=book['files'][name(f)];h=row['sha256']
        require(f.stat().st_size==row['bytes']and digest(f)==h==digest(disk.DATA/h),'before '+name(f))
def original(k):
    root=src.profile_base(k,False)
    a,b=[src.view_data(k,arm)for arm in 'AB']
    require(a[1:]==b[1:]and src.act.summary_tensor(a[0])==src.act.summary_tensor(b[0]),'lane views')
    return a[1],a[2]
def paired(x,y):
    s=Counter();turns={}
    for l,r in zip(x,y,strict=True):
        t=l['name'];require(t==r['name'] and t not in turns and 'train'in t,'pair order')
        a=l['success'];b=r['success'];first=change(l['commands'],r['commands'])
        require((first is None)==(l==r),'deterministic trajectory')
        s.update(left=a,right=b,gain=int(b>a),lost=int(b<a),same=int(l==r),common=a*b,
                 changed_first=int(first==1),changed_return=l['actual_return']!=r['actual_return'],
                 commands_left=l['steps'],commands_right=r['steps'])
        turns[t]=dict(left=l['status'],right=r['status'],first=first,delta=b-a)
    require(len(turns)==960 and s['left']+s['gain']-s['lost']==s['right'],'paired totals')
    return s,turns
def replay(p,actor,meta,net,rows,reg):
    if actor=='W48':
        tape,stats=original('continuations')
        save(p/'trips.json',tape);save(p/'panel.json',stats)
    else:
        def deny(*a,**kw):raise RuntimeError('No optimizer')
        with patch.object(src.act,'train_play',blocks(p,reg,rows)),patch.object(torch.optim.Adam,'step',deny):
            _,stats=src.act.live_panel(net,rows,p)
        tape=read(p/'trips.json')
    require(stats['inputs']==sha(pack(rows))and stats['tape']==digest(p/'trips.json')and
          stats['parent']==src.initial_weights(net)==meta['source'][actor],'actor')
    return tape,stats
def physical(tape,rows):
    check=read(rules.CHECK/'verified.json')
    require(check['delta']==0 and check['identity']==digest(rules.CHECK/'ids.json')and
            check['lengths']==digest(rules.CHECK/'lengths.json'),'minimum lengths')
    index=read(rules.CHECK/'ids.json');dist=read(rules.CHECK/'lengths.json')
    c=Counter()
    for r,t in zip(rows,tape,strict=True):
        key=index[r['task_id']];require(rules.geometry(r)==key and t['name']==r['name'],'grid')
        c.update(rules.audit(rules.Arena(r),t,dist[key]))
    require(c['rides']==960,'physical')
    return c
def check_prefix(x,y,tape,records):
    d=Counter();detail={};conflicts={}
    for a,b,w in zip(x,y,tape,strict=True):
        t=a['name'];require(t==b['name']==w['name'],'order')
        info=records.get(t);kind=info['kind']if info else 'both'
        if not info:require(a==b,'baseline')
        seen='both'if a==b==w else 'before'if a==w else 'after'if b==w else 'neither'
        d[kind+'/'+seen]+=1
        errors=[]
        for field,l in [('before',a),('after',b)]:
            j=change(l['commands'],w['commands'])
            if info:
                q=info[field];target=q['first']
                if j!=target or (target is not None and (len(w['commands'])<target or int(w['commands'][target-1])!=q['prediction'])):
                    errors.append([field,j,target])
            elif j is not None:errors.append([field,j,None])
        if errors or kind!=seen:conflicts[t]=dict(kind=kind,seen=seen,disagreement=errors)
        path=''.join(str(r['success'])for r in (a,w,b))
        d['wins/'+path]+=1
        if w!=a or w!=b or info:
            detail[t]=dict(kind=kind,seen=seen,path=path,end=w['status'],count=w['steps'],
                       from_before=change(a['commands'],w['commands']),from_after=change(b['commands'],w['commands']))
    return d,detail,conflicts
def report(k):
    src.cpu_only()
    case=k if k!='W48'else'N49'
    left,right=mid.CASES[case];p=BASE/k
    snapshot=disk.BASE/'M1.json';archive=read(snapshot)
    base=mid.BASE/case;meta=link(base)
    require(meta['data']==digest(base/'by-map.json') and meta['scope']==[left,right],'prefix evidence')
    records=read(base/'by-map.json')[k];n=src.pathspec(k)
    parents=[src.source_receipt(n,s)for s in 'AB']
    require(all(src.receipt(m[0])==src.pair_input(n) and src.initial_weights(m[1]['net'])==meta['source'][k] for m in parents),'parents')
    fixed=[n[0]/'verified.json',n[0]/'registration.json',src.LAYOUT/'verified.json',X/'late/M1/durable.json',
           X/'late/terminal.json',src.act.T111/'panels111.py']
    signed=read(disk.CHAIN/'M1.json')['actors'][k]
    require(signed['home']=='late/'+k and signed['tag']==n[1],'generation key')
    for arm,parent in zip('AB',parents,strict=True):
        m=D/signed['signatures'][arm]['marker']
        require(m.parent.parent==n[0]/arm/n[1] and m.name=='COMMIT' and
                m.read_text('ascii').strip()==sha(pack(parent[0]))==digest(m.parent/'receipt.json')and
                digest(m.parent/'state.pt')==parent[0]['state'],'generation marker')
        fixed+=[m,m.parent/'state.pt',m.parent/'receipt.json',m.parent.parent/'contract.json']
    fixed+=[src.profile_base(s,False)/f for s in (left,right)for f in ('registration.json','verified.json','A/trips.json','B/trips.json')]
    generation(archive,fixed)
    files=fixed+[ENTRY,Path(src.__file__),Path(disk.__file__),Path(rules.__file__),Path(cutlist112.__file__),Path(src.act.__file__),
           Path(mid.__file__),X/'liveviews112.py',base/'verified.json',base/'by-map.json',rules.CHECK/'verified.json',snapshot]
    if k=='W48':
        fresh=src.profile_base('continuations',False);files+=[fresh/'verified.json',fresh/'registration.json']
    x,f=original(left);y,g=original(right)
    rows=src.bundle(src.LAYOUT,'A')[0]['family']['native']
    require(rows==src.bundle(src.LAYOUT,'B')[0]['family']['native']==rules.curriculum()['family']['native'] and
            f['inputs']==g['inputs']==sha(pack(rows))and f['parent']==meta['source'][src.PV[left]] and
            g['parent']==meta['source'][src.PV[right]],'task binding')
    reg=src.pin(p,dict(policy=k,cases=[src.PV[left],k,src.PV[right]],source=meta['source'][k],actors='identical A and B',
            seed=95002,device='cpu',batch=96,rows=960,rule='single native greedy ride train only' if k!='W48'else'use sealed continuations'),files)
    tape,stats=replay(p,k,meta,parents[0][1]['net'],rows,reg)
    physics=physical(tape,rows)
    require(stats['commands']==physics['steps'] and stats['wins']==physics['success'],'physics')
    summary,detail,conflicts=check_prefix(x,y,tape,records)
    first,u=paired(x,tape);second,v=paired(tape,y)
    transitions={'before':first,'after':second}
    table=dict(before=u,after=v,classification=detail)
    h=save(p/'by-map.json',table)
    blocks_hash=[digest(p/'blocks'/('%04d'%j)/'receipt.json')for j in range(0,960,96)]if k!='W48'else []
    evidence=dict(registration=reg,data=h,actor=k,physics=physics,scores=transitions,discrepancies=conflicts,seen=summary,
                  stats=stats,panel=digest(p/'panel.json'),blocks=blocks_hash)
    if conflicts:save(p/'discordance.json',evidence)
    require(not conflicts,'unexplained first actions')
    print(name(p),save(p/'verified.json',evidence),summary,transitions,flush=True)
def chain():
    rows={};files=[ENTRY];parts={}
    for k in ['T46','A47','S47','W48','N49']:
        p=BASE/k;v=link(p)
        require(v['data']==digest(p/'by-map.json')and v['stats']['tape']==digest(p/'trips.json')and
                not v['discrepancies'] and v['actor']==k,'report')
        files+=[p/'verified.json']
        rows[k]=read(p/'trips.json')
        case='N49'if k=='W48'else k
        for x in mid.CASES[case]:
            old=original(x)[0]
            require(rows.setdefault(src.PV[x],old)==old,'same neighbor')
    order='R45 T46 R46 A47 R47 S47 R48 W48 N49 RN49'.split()
    reg=src.pin(BASE,dict(order=order,maps='training'),files)
    transitions={};detail={}
    for a,b in zip(order,order[1:]):
        z=a+'-'+b;transitions[z],detail[z]=paired(rows[a],rows[b])
    patterns=Counter(''.join(str(rows[k][j]['success'])for k in order)for j in range(960))
    scores={k:[v['left'],v['right'],v['gain'],v['lost'],v['same']]for k,v in transitions.items()}
    h=save(BASE/'by-map.json',detail)
    print(name(BASE),save(BASE/'verified.json',dict(registration=reg,patterns=patterns,data=h,transitions=transitions)),scores)
if __name__=='__main__':
    for k in sys.argv[1:]:
        require(k in ('T46','A47','S47','W48','N49','chain'),'stage')
        report(k) if k!='chain' else chain()
