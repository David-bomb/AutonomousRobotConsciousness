"""M-14. Rebuild the decision loss at the logged old policy, plus a clipped perturbation.
The test is local to differentiable log probabilities. Never update a model or claim to
recover unobserved values of the distribution in the sampled protocol."""
from engine112 import *
import proofsources112 as logs,ast,collections,zlib
ROOT=X/'roads/decision'
POINT=X/'checks/choice-loss'/digest(X/'decisioncheck112.py')[:10]
PUB=X/'checks/choice-gradient'/digest(Path(__file__))[:10]
def load_loss():
    source=F/'decision_course.py';tree=ast.parse(source.read_bytes())
    pieces={f.name:f for f in tree.body if isinstance(f,ast.FunctionDef)}
    require('ignored' in [a.arg for a in pieces['fit'].args.args] and
        not any(isinstance(v,ast.Name)and v.id=='ignored' for v in ast.walk(pieces['fit'])),'generic arg no longer ignored')
    require(any(isinstance(v,ast.Call)and isinstance(v.func,ast.Name) and v.func.id=='decision_loss'
        for v in ast.walk(pieces['fit'])),'no decision loss')
    ns=dict(torch=torch);exec(compile(ast.Module([pieces['decision_loss']],[]),str(source),'exec'),ns)
    return ns['decision_loss']
def inspect(tag):
    signature,m,data,f=logs.tandem(ROOT,tag)
    test=read(POINT/(tag+'.json'))
    require(test['key']==signature['key'] and digest(POINT/(tag+'.z'))==test['effective'],'trajectory audit')
    enum=m['identity']['config']['course']=='decision-eight'
    fn=load_loss();all_groups=[json.loads(line)for line in data.splitlines()]
    detail=[];summary=collections.Counter();peak=0.;peak_w=0.;peak_adv=0.
    # No gradient or loss calculation uses unselected entries of the historical distribution.
    for i in range(0,len(all_groups),4):
        items=all_groups[i:i+4]
        shape=(len(items),8)
        probs=torch.zeros(shape,device='cuda')
        entries=[r['decision']for g in items for r in g['rides']]
        actions=torch.tensor([v['action']for v in entries],device='cuda').view(-1,32)
        old=torch.tensor([v['logp']for v in entries],device='cuda').view(-1,32)
        costs=torch.tensor([r['actual_return']for g in items for r in g['rides']],device='cuda').view(-1,32)
        w=torch.tensor([v['weight']for v in entries],device='cuda').view(-1,32)
        effective=torch.tensor([v['advantage']for v in entries],device='cuda').view(-1,32)
        generic=torch.tensor([v for g in items for v in g['adv']],device='cuda').view(-1,32)
        for j in range(len(items)):
            for a in range(8):
                idx=actions[j]==a
                if idx.any():
                    z=old[j][idx];require(torch.equal(z,z[0].expand_as(z)),'stored probability')
                    probs[j,a]=z[0]
                else:require(not enum,'all eight reached')
        require(torch.equal(probs.gather(1,actions),old),'policy reconstruction')
        calc_w=8*old.exp() if enum else torch.ones_like(costs)
        calc_w=calc_w/calc_w.sum(1,keepdim=True)
        shifted=costs-costs[:,:1];center=shifted-(calc_w*shifted).sum(1,keepdim=True)
        adv=center/((calc_w*center.square()).sum(1,keepdim=True).sqrt()+1.e-4)
        peak_w=max(peak_w,float((w-calc_w).abs().max()));peak_adv=max(peak_adv,float((effective-adv).abs().max()))
        require(torch.equal(w,calc_w) and torch.equal(effective,adv),'fit vs stored weighted signal')
        summary.update(rows=len(items),trials=actions.numel(),active=int(effective.ne(0).any(1).sum()),
            nonidentical=int((effective!=generic).any(1).sum()),gap_gt_1e5=int(((effective-generic).abs()>1.e-5).any(1).sum()))
        ref=[];probe=[]
        for perturb in (False,True):
            delta=old.new_tensor([-.5,.1,.25,-.11,.45,-.26,-.04,.02]) if perturb else 0
            x=(probs+delta).requires_grad_(True)
            loss,clip=fn(x,probs,actions,costs,enum)
            grad,=torch.autograd.grad(loss,x)
            ref.append(fingerprint([loss,clip,grad]))
            ratio=(x.gather(1,actions)-old).exp()
            # Independent analytic derivative for the direct input of loss.
            taken=((effective>=0)&(ratio<=1.2))|((effective<0)&(ratio>=.8))
            tokens=-(w*effective*ratio*taken)/len(items)
            analytic=torch.stack([(tokens*(actions==c)).sum(1)for c in range(8)],dim=1)
            err=float((grad-analytic).abs().max().detach());peak=max(peak,err)
            require(torch.isfinite(loss) and err<2e-6,'decision derivative')
            probe.append(dict(derivative_error=err,loss=float(loss.detach()),clip=float(clip)))
            if not perturb:
                unweighted=-generic/32/len(items)
                naive=torch.stack([(unweighted*(actions==c)).sum(1)for c in range(8)],1)
                summary.update(changed_grad_gt_1e6=int(((naive-grad).abs()>1.e-6).any(1).sum()))
        detail.append(dict(begin=i,hashes=ref,checks=probe))
    return dict(proof=signature['key'],counts=summary,peak=peak,weight_error=peak_w,advantage_error=peak_adv,checks=detail)
def audit(budget,needle):
    setup()
    p=read(ROOT/'registration.json');require(p['source'][name(F/'decision_course.py')]==digest(F/'decision_course.py'),'rules')
    tags=[a+'-'+str(budget) for a in p['spec']['order']if needle in a]
    d=PUB/(str(budget)+'-'+needle)
    reg=pin(d,dict(stage='M-14',policy='float32 evidence direct weighted advantages and frozen loss derivatives; diagnostic batches in recorded order. No optimizer state replay.',
        tags=tags,device=profile(torch)),[Path(__file__),X/'proofsources112.py',X/'decisioncheck112.py',F/'decision_course.py',ROOT/'registration.json',*[POINT/(t+'.json')for t in tags]])
    out={}
    for t in tags:
        out[t]=inspect(t)
        print(t,out[t]['counts'],out[t]['peak'],flush=True)
    require(tags,'selection')
    save(d/'verified.json',dict(registration=reg,data=out))
    print(name(d))
if __name__=='__main__':audit(int(sys.argv[1]),sys.argv[2]if len(sys.argv)>2 else '')
