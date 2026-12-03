"""Matched secondary supervised assessment, trained solely on previously recorded interventions."""
import argparse,hashlib,json
import numpy as np
import analysis as A
def design(rows,k,pub):
    feats=[];labels=[]
    for r in rows:
        c=pub[r['id']];v=c['obs'];mem=''.join(v['memory']);f=v['fuel_distance'];d=v['repair_distance'];pf,pr=v['pair']
        oo=r['arms'][0][k];aa=r['arms'][1][k];n=len(A.read('predictions/'+r['id']+'.json')['worlds'])
        feats.append([v['fuel'],v['health'],v['fuel']-f,2*v['health']-d,0 if pf is None else pf-f,
                      0 if pr is None else pr-d,1.-mem.count('?')/len(mem),n,c['own']>=4,c['alternative']>=4,oo,aa,aa-oo,aa*oo])
        labels.append(r['actual']+1)
    return np.array(feats,float),np.eye(3)[labels]
def fit(X,Y):
    mean=X.mean(0);scale=X.std(0).clip(.05);M=(X-mean)/scale;bias=Y.mean(0)
    coef=np.linalg.solve(M.T@M+20*np.eye(M.shape[1]),M.T@(Y-bias))
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),bias=bias.tolist())
def scores(X,p):
    q=(X-p['mean'])/p['scale']@p['coef']+p['bias']
    return q[:,2]-q[:,0]
def apply(rows,out):
    return [dict(r,signed=[float(x)]) for r,x in zip(rows,out)]
def main(mode):
    pub={c['id']:c for c in A.read('public.json')}
    if mode=='fit':
        rows=A.load('train');fold=np.array([int(hashlib.sha256(('fold'+r['geometry']).encode()).hexdigest()[:8],16)%5 for r in rows]);rules=[]
        for k in (0,3):
            X,Y=design(rows,k,pub);oof=np.zeros(len(rows))
            for j in range(5):oof[fold==j]=scores(X[fold==j],fit(X[fold!=j],Y[fold!=j]))
            scored=apply(rows,oof);grid=[.001,.025,.05,.10,.15,.20,.3,.5,2.]
            values=[(A.metric(A.chosen(scored,0,t)),t) for t in grid]
            win,t=max(values,key=lambda z:(z[0]['net'],-z[0]['interventions'],z[1]))
            rules.append(dict(k=k,threshold=t,oof=win,coefficients=fit(X,Y)))
        A.write('matched-rule.json',rules)
    else:
        rows=A.load('held');out=[]
        for rule in A.read('matched-rule.json'):
            X,_=design(rows,rule['k'],pub);score=scores(X,rule['coefficients']);rr=apply(rows,score)
            w=[r['signed'][0] for r in rr if r['actual']>0];l=[r['signed'][0] for r in rr if r['actual']<0]
            out.append(dict(h=A.HORIZONS[rule['k']],threshold=rule['threshold'],map_paired=A.metric(A.chosen(rr,0,rule['threshold'])),gain_vs_loss_auc=A.auc(w,l)))
        A.write('matched-assessment.json',out);print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','assess']);main(p.parse_args().mode)
