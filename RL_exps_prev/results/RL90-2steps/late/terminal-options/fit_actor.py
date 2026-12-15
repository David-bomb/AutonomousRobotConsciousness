"""Credit terminal rewards to competing moves and to the subsequent successful route."""
import json
from banks import HERE,save
from common import Status,np,torch,prefix,clone,advance,parent_action
from trials import maps
from option_actor import features,Head
from route_policy import region
from torch.nn import functional as F

def collect():
    xs=[];ms=[];ys=[];ws=[];ids=[];events=[]
    for fname in ('pilot','reward-fit','advanced'):
        src=HERE/(fname+'.jsonl')
        if not src.exists():continue
        for line in src.read_bytes().splitlines():
            row=json.loads(line);geom=row['geometry'];rr=maps(row['split'])[row['index']]
            unique={bytes.fromhex(r['actions']):float(r['outcome']=='SUCCESS') for r in row['runs'].values()}
            paths=list(unique);outcomes=list(unique.values());e,h=prefix(rr,bytes.fromhex(row['prefix']))
            def visit(e,h,k,ix,credit):
                while e.status is Status.RUNNING:
                    by={}
                    for i in ix:by.setdefault(paths[i][k],[]).append(i)
                    posactions={a for a,t in by.items() if any(outcomes[i] for i in t)}
                    negactions={a for a,t in by.items() if not any(outcomes[i] for i in t)}
                    divergence=bool(posactions and negactions);keep=bool(posactions and credit>0 and (credit>=35 or credit%3==0))
                    if (divergence or keep) and (reg:=region(e.view)) is not None and not reg[0]:
                        b=parent_action(e.view,h);x,m=features(e.view,h,b)
                        if m.sum()>=2:
                            y=np.zeros(8,np.float32);w=np.zeros(8,np.float32)
                            # A successful continuation proves the observed action can finish under a tried route.
                            # Failure constrains only the tested continuations and receives lower weight.
                            for a in posactions:y[a]=1;w[a]=1 if divergence else .25
                            for a in negactions:w[a]=.8 if divergence else 0
                            if divergence:
                                for a in posactions:
                                    if all(outcomes[i] for i in by[a]):w[a]=1.6
                            xs.append(x);ms.append(m);ys.append(y);ws.append(w);ids.append(geom);events.append(divergence)
                    if len(by)>1:
                        for a,t in by.items():
                            if not any(outcomes[i] for i in t):continue
                            child=clone(e);hh=advance(child,a);visit(child,hh,k+1,t,40 if divergence else max(0,credit-1))
                        return
                    if len(ix)==1 and credit<=0:return
                    h=advance(e,next(iter(by)));k+=1;credit=max(0,credit-1)
            visit(e,h,0,list(range(len(paths))),0)
    np.savez_compressed(HERE/'hybrid-data.npz',x=np.asarray(xs),m=np.array(ms),y=np.array(ys),w=np.array(ws),geom=ids,branch=events)

def fit():
    d=np.load(HERE/'hybrid-data.npz');x=torch.from_numpy(d['x']);m=torch.from_numpy(d['m']);y=torch.from_numpy(d['y']);w=torch.from_numpy(d['w'])
    groups=d['geom'];g=sorted(set(groups));rng=np.random.default_rng(791128147);rng.shuffle(g);valid=np.isin(groups,g[:max(8,len(g)//6)])
    train=np.flatnonzero(~valid);test=np.flatnonzero(valid);torch.manual_seed(791128147)
    pack=torch.load(HERE/'teacher-head.pt',map_location='cpu',weights_only=True);model=Head(x.shape[-1],3);model.load_state_dict(pack['weights'])
    aux=np.load(HERE/'teacher-data.npz');ax=torch.from_numpy(aux['x']);am=torch.from_numpy(aux['m']);ay=torch.from_numpy(aux['y'])
    auxiliary=np.flatnonzero(~np.isin(aux['groups'],g[:max(8,len(g)//6)]));opt=torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=.018)
    for _ in range(16):
        for ii in np.array_split(rng.permutation(train),max(1,len(train)//90)):
            pred=model(x[ii],m[ii])[:,:,0];weight=w[ii];loss=(F.binary_cross_entropy_with_logits(pred,y[ii],reduction='none')*weight).sum()/weight.sum().clamp_min(1)
            jj=rng.choice(auxiliary,64);z=model(ax[jj],am[jj]);reg=(F.binary_cross_entropy_with_logits(z,ay[jj],reduction='none')*am[jj][:,:,None]).sum()/(am[jj].sum()*3)
            opt.zero_grad();(loss+.33*reg).backward();opt.step()
    with torch.no_grad():
        pp=model(x[test],m[test])[:,:,0].sigmoid();ww=w[test];brier=float((((pp-y[test])**2)*ww).sum()/ww.sum())
    torch.save(dict(weights=model.state_dict(),dim=x.shape[-1],outputs=3),HERE/'hybrid-head.pt')
    save(HERE/'hybrid-fit.json',dict(geometries=len(g),states=len(x),contrasting_moves=int(sum(d['branch'])),hold=len(test),brier=brier,seed=791128147));print(len(x),int(sum(d['branch'])),brier,flush=True)

if __name__=='__main__':collect();fit()
