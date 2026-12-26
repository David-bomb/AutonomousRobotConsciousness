"""H-08. Distinguish changing a boundary, a sampled action, an outcome, and an issued problem."""
from scope112 import *
import courses112 as proof
import collections
HERE=Path(__file__);OUT=X/'checks/rate-deltas'/digest(HERE)[:10]
FULL=X/'supply/peak';LOCAL=X/'local-offset/supply/peak'
REF=X/'checks/rate-offset/1e11342ba5/verified.json'
def checked(root,k,seq):
    b=seq[-1]['budget'];reg=digest(root/'registration.json')
    tag=k+'-'+str(b)
    m,t,tape=proof.paired_read(root,tag)
    require(t['identity']['registration']==reg==read(root/'verified.json')['registration'] and t['identity']['budget']==b,'registration')
    v=[json.loads(z)for z in tape.splitlines()]
    require(v[-1]['commands']==t['end']['commands'] and v[-2]['commands']<b<=v[-1]['commands'],'command terminal')
    require(all(q['group']==i and len(q['rides'])==4 for i,q in enumerate(v,1)),'group schema')
    return v,dict(terminal=m['key'],tape=sha(tape),groups=len(v),commands=v[-1]['commands'],updates=v[-1]['updates'])
def main():
    r=read(REF);u,v=[read(p/'registration.json')['spec']for p in [FULL,LOCAL]]
    require(r['primary']==digest(FULL/'verified.json') and r['local']==digest(LOCAL/'verified.json') and u['start']==v['start'],'control')
    report={}
    for k,x in u['active'].items():
        y=v['active'][k]
        require(len(x)==len(y) and all({i:q for i,q in a.items() if i not in ('budget','total')}=={i:q for i,q in b.items()if i not in ('budget','total')}for a,b in zip(x,y)),'only cutoffs')
        pairs=[checked(home,k,seq)for home,seq in [(FULL,x),(LOCAL,y)]]
        (a,ma),(b,mb)=pairs
        cfg=r['cuts'][k+'#'+str(y[-1]['budget'])]
        i=next(n for n,(l,t)in enumerate(zip(a,b)) if l!=t)
        different=[p for p in a[i]if a[i][p]!=b[i][p]]
        keep=('commands','applied','updates','pending','max_grad')
        repeated=('group','task','kind','rides','adv','accepted','wins')
        require(i+1==cfg['first_record']and all(a[i][z]==b[i][z]for z in repeated)and a[i]['applied']and not b[i]['applied']and
                not a[i]['pending']and b[i]['pending']>0,'partial batch')
        require(a[i-1]['commands']<x[0]['budget']<=a[i]['commands']<y[0]['budget'],'first closure')
        first={};counts=collections.Counter()
        for g,(l,t)in enumerate(zip(a,b),1):
            def log(flag,used):
                if flag:counts[used]+=1;first.setdefault(used,g)
            log((l['task'],l['kind'])!=(t['task'],t['kind']),'task_or_category')
            log(l['rides']!=t['rides'],'trips')
            log(l['wins']!=t['wins'],'success_count')
            for z,(o,p)in enumerate(zip(l['rides'],t['rides'])):
                if o['commands']!=p['commands'] and 'sample' not in first:
                    require(l['task']==t['task'],'first action not on a shared map')
                    step=next(m for m,(aa,bb) in enumerate(zip(o['commands'],p['commands'])) if aa!=bb)
                    first['sample']=dict(group=g,task=l['task'],slot=z,step=step+1,full=o['commands'][step],local=p['commands'][step],
                          full_result=o['status'],local_result=p['status'])
        require(min(first.get(k,10**8)for k in ['trips','task_or_category'])==cfg['first_draw_or_ride'],'divergence')
        report[k]=dict(first=first,closure=i+1,differences=different,counts=counts,aligned_groups=min(len(a),len(b)),terminal=[ma,mb],
            comparison=[{z:seq[i][z]for z in keep}for seq in (a,b)])
        print(k,i+1,report[k]['comparison'],first,counts,flush=True)
    save(OUT/'verified.json',dict(code=digest(HERE),references=digest(REF),branches=report,
          scope='The first change is forced by the training cutoff. Counts after action divergence describe aligned group indices, not the same decision state.'))
    print(name(OUT))
if __name__=='__main__':main()
