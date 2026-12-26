"""M-28. Training-only necessary conditions under the four registered identities, with all 228 inputs.
No access to original external summaries. No model selection for the main experiment.
"""
from scope112 import *
import collections,zlib,ast
import nominate112 as panels,walkproof112 as phy
HERE=Path(__file__);OUT=X/'checks/service-donors'/digest(HERE)[:10]
ORIGINAL=X/'checks/panels'/digest(X/'panels112.py')[:10]
ACT=['leader34','candidate1','candidate2','candidate3']
POLICY=X/'policies'
def scores(v):
    return [sum(x['success'] for x in v),sum(x['actual_return']for x in v),-sum(x['steps']for x in v)]
def match(a,b,ids):
    x={i for i in ids if a[i]['success']};y={i for i in ids if b[i]['success']}
    return dict(n=len(ids),before=len(x),after=len(y),common=len(x&y),gain=sorted(y-x),loss=sorted(x-y),
            exact=sum(a[i]['commands']==b[i]['commands']for i in ids))
def threshold(a,b,base,base_hard):
    return b>=base_hard+3 and a>=base-10
def board(mode,rows,dist,hard,split):
    hist=mode=='archive'
    root=ORIGINAL if hist else POLICY;phases=['hist']if hist else['A','B']
    p=panels.panel(root,mode);spec=read(root/'registration.json')['spec']
    require(spec['split']==digest(ORIGINAL/'partition.json')and spec['top']==2,'partition')
    if not hist:
        sig=X/'checks/panel-exchange'/digest(X/'panelclose112.py')[:10]/'verified.json'
        require(read(sig)['publication']==digest(root/'verified.json'),'missing H-28 proof')
    stats=collections.Counter();frozen={};batches=set()
    def receive(actor,phase):
        train=phase=='train';ids=list(rows)if train else split[phase];out={}
        sub='service-specialists/'+actor+'/train/'if train else'service-source-transfer/candidates/'+actor+'/'+phase+'/'
        for offset in range(0,len(ids),20):
            k=sub+format(offset,'04d'if train else'03d')+'.json'
            q=[root/s/k for s in phases]
            require(k not in batches and all(digest(f)==p['files'][k]for f in q),'issue')
            batches.add(k)
            for tid,r in zip(ids[offset:offset+20],read(q[0]),strict=True):
                stats.update(phy.audit(phy.Arena(rows[tid]),r,dist[tid]))
                out[tid]=r;frozen.setdefault(actor+'/'+phase,{})[tid]=sha(pack(r))
        require(list(out)==ids,'repeated id')
        return out
    raw={k:receive(k,'train')for k in ACT};anchor=raw['leader34'];record={}
    for k,r in raw.items():
        require(scores(list(r.values()))==p['totals'][k],'actor scores')
        parts={g:match(anchor,r,t)for g,t in [('all',list(rows)),('hard',hard),('other',set(rows)-set(hard))]}
        a,b=parts['all'],parts['hard']
        parts['can_pass_train']=threshold(a['after'],b['after'],a['before'],b['before'])
        record[k]=parts
    maxfit=max(q['all']['after']for q in record.values())
    broad=[k for k,r in record.items()if r['all']['after']==maxfit]
    spec_possible=[k for k in ACT if record[k]['can_pass_train']]
    mixes=spec['order'];fit={k:scores(list(receive(k,'fit').values()))for k in mixes}
    top=sorted(mixes,key=fit.get,reverse=True)[:2]
    test={k:scores(list(receive(k,'selection').values()))for k in top}
    for label,actor in spec['roles'].items():
        for block,arr in [('fit',fit),('selection',test)]:
            arr[label]=scores([raw[actor][i]for i in split[block]])
    require(fit==p['fit']and test==p['selection']and top==p['chosen']and len(batches)==228 and batches==set(p['files']),'panels')
    f,e=(max(t[k][0] for k in spec['roles'])for t in (fit,test))
    usable=[k for k in top if fit[k][0]>=f and test[k][0]>=e and(fit[k][0]>f or test[k][0]>e)]
    nominee=max(usable,key=lambda k:(test[k],fit[k]))if usable else None
    if hist:require('candidate2'in spec_possible and 'candidate1'in broad,'archive role contradiction')
    require(stats['rides']==4560,'physical')
    return dict(positions=record,necessary=spec_possible,broad=broad,broad_unique=len(broad)==1,transfer=dict(
        registered=spec['roles'],fit=fit,top=top,selection=test,reference=[f,e],eligible=usable,nominee=nominee),
        read_files=sha(pack(p['files'])),evidence=digest(root/'verified.json'),checks=stats,
        trials=save(OUT/(mode+'-records.json'),frozen)),raw
def review():
    require(threshold(269,8,279,5)and not threshold(268,8,279,5)and not threshold(269,7,279,5),'threshold')
    _,lengths=phy.materials();rows={r['task_id']:r for r in phy.curriculum()['family']['native']}
    hard=sorted(i for i in rows if lengths[i][1]>lengths[i][0])
    part=read(ORIGINAL/'partition.json')
    require(len(hard)==62 and len(rows)==960 and all(lengths[i][0]==r['shortest']and lengths[i][1]==r['feasible_length']for i,r in rows.items()),'minimum lengths')
    split=part['split']
    require(len(set(split['fit']+split['selection']))==240 and len(split['fit'])==len(split['selection'])==120 and
            set(part['used']).isdisjoint(split['fit']+split['selection']),'disjoint')
    files=[F/'service_specialists.py',F/'service_source_transfer.py',F/'geodesic_risk.py',Path(phy.__file__),Path(panels.__file__),HERE]
    reg=save(OUT/'registration.json',dict(code={name(p):digest(p)for p in files},hard=hard,roles=ACT,limits=[3,-10],uses_external=False,
        split=digest(ORIGINAL/'partition.json'),physics=digest(phy.CHECK/'verified.json'),archives=digest(ORIGINAL/'verified.json'),current=digest(POLICY/'verified.json')))
    a,x=board('archive',rows,lengths,hard,split);b,y=board('live',rows,lengths,hard,split)
    pairs={k:dict(all=match(x[k],y[k],rows),hard=match(x[k],y[k],hard))for k in ACT}
    for g in [a,b]:
        print([(k,v['all']['after'],v['hard']['after'],v['can_pass_train'])for k,v in g['positions'].items()],
                  g['broad'],g['transfer']['top'],g['transfer']['reference'],g['transfer']['nominee'])
    save(OUT/'verified.json',dict(registration=reg,archive=a,current=b,changes=pairs,
        scope='Passing two necessary conditions is not full qualification. Hard means no feasible geodesic. Ranking among four fixed identities only.'))
    print(name(OUT))
def trace():
    import sideorigin112 as origin
    proof=read(OUT/'verified.json')
    previously=origin.old()
    arm=origin.stock.bundle(origin.stock.INVENTORY,'A')
    require(arm==origin.stock.bundle(origin.stock.INVENTORY,'B'),'joint inventory')
    folder=origin.BASE/'live';signed=read(folder/'verified.json')
    addresses=origin.stu.OUT/'S38-addresses.json'
    require(read(origin.stu.OUT/'S38.json')['evidence']==digest(addresses),'unbound stream')
    table={}
    for k,stock,draws,base in [('archive',previously[0],previously[2],ORIGINAL/'hist'),
       ('current',arm[0]['best'],read(addresses)['side'],POLICY/'A')]:
        data=read(OUT/('archive-records.json'if k=='archive'else'live-records.json'))
        require(sha(pack(data))==proof[k]['trials'],'data changed')
        used={};tally=collections.Counter();present=collections.Counter()
        for t,r in stock.items():
            v=r['source']
            if not(v.startswith('greedy-')or v=='mixture'):continue
            role=v.removeprefix('greedy-')+'/train'if v!='mixture'else'/'.join(r['locator'].split('/')[2:4])
            require(t in data[role],'proposal')
            file=base/r['locator']
            entry,=[j for j in read(file)if j['name']==r['record']['name']]
            require(sha(pack(entry))==data[role][t] and entry['commands']==r['record']['commands'],'observed proposal')
            used[t]=dict(role=role,hits=draws.get(t,0),locator=r['locator']);present[role]+=1;tally[role]+=draws.get(t,0)
        table[k]=dict(selected=used,winners=present,draws=tally)
    save(OUT/'consumption.json',dict(roles=digest(OUT/'verified.json'),input=digest(folder/'verified.json'),stream=digest(addresses),reports=table))
    print(name(OUT),[(k,q['winners'],q['draws'])for k,q in table.items()])
if __name__=='__main__':
    require(sys.argv[1]in ('check','trace'),'action')
    review()if sys.argv[1]=='check'else trace()
