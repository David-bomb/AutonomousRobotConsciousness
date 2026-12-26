"""M-18. Separate objective support from actual nonzero gradients and Adam motion."""
from scope112 import *
import collections,math,ast
import proofsources112 as evidence
ROOT=X/'checks/preservation'/digest(Path(__file__))[:10]
SOURCE=F/'objectives.py'
COHORT=['return-mc','conservative-mc','mean22','modules']
INDEX=X/'checks/issued-census'/digest(X/'census112.py')[:10]/'scope.json'
def contract():
    a=read(X/'archive-v1/manifest.json')['files'][name(SOURCE)]
    require(a['sha256']==digest(SOURCE),'changed loss')
    import torch
    spec=ast.parse(SOURCE.read_text('utf-8-sig'))
    one,=[x for x in spec.body if getattr(x,'name','')=='token_loss']
    env={'torch':torch};exec(compile(ast.Module([one],type_ignores=[]),str(SOURCE),'exec'),env)
    fn=env['token_loss']
    cases={}
    for m in ['grpo','llds']:
        old=torch.tensor([-1.],dtype=torch.float32)
        for label,target in [('lower',torch.nextafter(old,old-1)),('same',old),('higher',torch.nextafter(old,old+1))]:
            x=target.detach().clone().requires_grad_()
            loss,_=fn(m,x,old,old*0,old*0+1,1.)
            grad=torch.autograd.grad(loss,x)[0].item()
            expected=-.2 if m=='llds'and label=='lower'else 0.
            require(grad==torch.tensor(expected).item(),'wrong preservation gradient')
            cases[m+'-'+label]=dict(delta=(x.detach()-old).item(),loss=loss.detach().item(),grad=grad)
    return cases
def count(a,job):
    base=X/job['folder'];n=job['budget'];tag=a+'-'+str(n)
    sig,meta,data,where=evidence.tandem(base,tag)
    cfg=meta['identity']['config'];method=cfg['method']
    require(method in ('grpo','llds')and cfg.get('starts_per_batch',1)==1 and meta['identity']['width']==cfg['group'],'no pooling')
    stats=collections.Counter();detail=[];prev=0;cmd=0
    for i,line in enumerate(data.splitlines(),1):
        g=json.loads(line);adv=g['adv'];norms=g['norms']
        require(g['group']==i and g['accepted']and not g['pending']and len(adv)==len(g['rides'])==cfg['group'],'complete')
        require(g['updates']==prev+len(norms)and g['max_grad']==max(norms),'norm accounting')
        require(all(math.isfinite(x)and x>=0 for x in norms),'finite norm')
        targets=[r['actual_return']for r in g['rides']]
        mean=sum(targets)/len(targets);sd=math.sqrt(sum((r-mean)**2 for r in targets)/len(targets))
        require(adv==[(r-mean)/(sd+1e-4) for r in targets],'advantage')
        zero=not any(adv);tied=max(targets)==min(targets)
        hot=sum(x>0 for x in norms);failed=g['wins']==0
        stats.update(groups=1,updates=len(norms),nonzero_updates=hot,tied=tied,all_zero=zero,tied_small_nonzero=tied and not zero,
                     no_reward=failed,no_reward_with_gradient=failed and bool(hot),zero_with_gradient=zero and bool(hot),
                     zero_first_gradient=zero and norms[0]>0,nonzero_updates_at_zero=hot if zero else 0,
                     zero_with_gradient_success=zero and bool(hot)and not failed)
        require(not(zero and hot and method=='grpo'),'unexpected vanilla GRPO gradient')
        prev=g['updates'];cmd=g['commands']
        if i==6 or(zero and hot):
            detail.append(dict(group=i,wins=g['wins'],varying=g['varying'],max_adv=max(map(abs,adv)),first=norms[0],max=g['max_grad'],nonzero=hot))
    require(i==meta['end']['groups']and cmd==meta['end']['commands']and prev==meta['end']['updates'],'end')
    record=dict(branch=a,checkpoint=sig['key'],method=method,statistics=stats,examples=detail)
    h=save(ROOT/'runs'/(a+'.json'),record)
    return method,stats,h
def audit(stage):
    index=read(INDEX);out={};totals=collections.defaultdict(collections.Counter)
    proof=contract()
    for a,c in index['candidates'].items():
        if stage=='providers':
            if c['folder'] not in ['providers/'+t for t in COHORT]:continue
        elif stage=='all':
            if c['folder']in ['providers/'+t for t in COHORT]:pass
            elif not a.startswith('llds-'):continue
        else:raise ValueError(stage)
        m,r,h=count(a,c);out[a]=h;totals[m].update(r)
    require(len(out)>=8,'incomplete sample')
    save(ROOT/(stage+'.json'),dict(index=digest(INDEX),check=digest(Path(__file__)),loss=digest(SOURCE),
      reports=out,totals=totals,threshold=proof,limits='Individual, unpooled groups only. A gradient at zero advantage is not evidence that a map was solved. Movement from Adam requires direct inspection.'))
    print(name(ROOT),stage,len(out),dict(totals))
if __name__=='__main__':audit(sys.argv[1])
