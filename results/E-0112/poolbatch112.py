"""M-25. Count applications of the optimizer over the full tape before attributing a subset.
An application block shared with other groups is not an individual gradient.
"""
import reissue112 as prior,proofsources112 as old
from scope112 import *
import collections
HERE=Path(__file__);DEST=X/'checks/subset-batches'/digest(HERE)[:10]
def identify(rows,selected):
    pending=[];links={};batches={};participants=0;steps=0
    for i,r in enumerate(rows,1):
        require(r['group']==i and r['applied']>=0,'cursor')
        if r['accepted']:
            pending.append(i);participants+=len(r['rides'])
        elif i in selected:links[i]=None
        if r['applied']:
            steps+=r['applied'];which=sorted(selected.intersection(pending))
            require(pending and r['max_grad']>=0 and r['pending']==0,'flush')
            if which:
                batches[i]=dict(members=sorted(pending),subset=which,steps=r['applied'],maximum=r['max_grad'])
                for n in which:links[n]=i
            pending=[];participants=0
        else:require(r['max_grad']==0,'gradient without an application')
        require(participants==r['pending'] and steps==r['updates'],'counters')
    require(not pending and set(links)==selected,'unfinished batch')
    evidence={i:dict(flush=j,accepted=rows[i-1]['accepted'],advantage=any(rows[i-1]['adv']),
                  max_norm=batches[j]['maximum']if j else None,shared=len(batches[j]['members'])>1 if j else False)
              for i,j in links.items()}
    return dict(picked=evidence,batches=batches,exposure=dict(groups=len(links),accepted=sum(bool(j)for j in links.values()),
             own_advantage=sum(v['advantage']for v in evidence.values()),with_live_batch=sum(bool(v['max_norm'])for v in evidence.values()),
             blocks=len(batches),shared=sum(len(v['members'])>1 for v in batches.values()),
             live_blocks=sum(v['maximum']>0 for v in batches.values()),steps_in_blocks=sum(v['steps']for v in batches.values())))
def fixture():
    rows=[dict(group=i,applied=3 if i==4 else 0,max_grad=2. if i==4 else 0.,accepted=i!=2,
         pending=n,rides=[0],adv=[float(i==3)]if i!=2 else [],updates=3 if i==4 else 0)for i,n in enumerate([1,1,2,0],1)]
    chk=identify(rows,{1,2,3})
    require(chk['exposure']==dict(groups=3,accepted=2,own_advantage=1,with_live_batch=2,blocks=1,shared=1,live_blocks=1,
            steps_in_blocks=3) and chk['picked'][2]['max_norm'] is None,'filtered/rejected/dedup')
    try:identify(rows[:-1],{1})
    except ValueError as ex:require(str(ex)=='unfinished batch','wrong rejection')
    else:require(False,'accepted incomplete receipt')
    return chk
def run():
    control=fixture();t=prior.ROOT/'total.json';oldref=read(t)
    path=X/'resolved.json';index=read(path)['registrations']
    require(oldref['index']==digest(path) and oldref['script']==digest(Path(prior.__file__)) and len(oldref['reports'])==79,'cohort')
    _,added=old.pools();total=collections.Counter();samples={};legacy=collections.Counter();different=[]
    for label,check in oldref['reports'].items():
        p=prior.ROOT/'actual'/(label+'.json')
        require(digest(p)==check,'previous measurement')
        doc=read(p);idx=index[label];origin=idx['contracts'][-1][-1]['origin']
        root=X/'first'if idx['early']else X/'providers'/origin
        tag=label+'-'+str(idx['cutoff'])
        m,r,tape=prior.paired_read(root,tag)
        require(m['key']==doc['cuts'][str(idx['cutoff'])]['semantic'],'same endpoint')
        rows=[json.loads(line)for line in tape.splitlines()]
        picks={i for i,g in enumerate(rows,1)if g['task']in added}
        previous=old.measured([rows[i-1]for i in sorted(picks)])
        require(previous==doc['added_stats'],'historical subtotal')
        cleaned=identify(rows,picks)
        for i in picks:
            attr=old.attribution(rows,i-1);v=cleaned['picked'][i]
            require(v['max_norm']==attr.get('gradient_at_flush') and v['flush']==attr.get('flush'),'individual')
            if (bool(rows[i-1]['max_grad'])!=bool(v['max_norm']) or
                    v['flush']and rows[i-1]['applied']!=cleaned['batches'][v['flush']]['steps']):
                different.append([label,i,v['flush']])
        samples[label]=dict(endpoint=m['key'],previous_file=digest(p),previous=previous,**cleaned)
        legacy.update(previous);total.update(cleaned['exposure'])
    require(legacy['groups']==total['groups'] and legacy['accepted']==total['accepted'] and legacy['nonzero_advantage']==total['own_advantage'],'changed signal')
    require(['grpo-g16-grpo-s95003-eight-starts',147,152]in different,'reproduction')
    save(DEST/'verified.json',dict(script=digest(HERE),dependency=digest(Path(old.__file__)),reference=digest(t),prior=legacy,totals=total,
         scenario=control,branches=samples,changed=different,
         scope='joint batch exposure, not per-task gradients or an instruction to assign all updates to each member'))
    print(name(DEST),legacy,total,different)
if __name__=='__main__':run()
