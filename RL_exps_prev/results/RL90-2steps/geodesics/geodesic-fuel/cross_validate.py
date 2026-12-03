from collections import Counter,defaultdict
from common import HERE,read,write
from ranking import fit_head,predict

def main():
    raw=[read(p) for p in sorted((HERE/'supervision').glob('*.json'))];results=defaultdict(Counter)
    for fold in range(4):
        test=[r for r in raw if int(r['geometry'][:8],16)%4==fold];train=[r for r in raw if int(r['geometry'][:8],16)%4!=fold]
        for label,extra in [('walk',False),('joint',True)]:
            model=fit_head(train,extra,21819+extra)
            for rec in test:
                for r in rec['rows']:
                    possible=r[label];own=r['wave9'];truth=set(r['true'])
                    if not possible:continue
                    scores={}
                    for a in possible:
                        base,x=r['x'][str(a)];scores[a]=predict(base+x if extra else base,model)
                    best=max(possible,key=scores.get)
                    for gate in (.04,.16,.34):
                        take=best if own not in possible or scores[best]-scores[own]>=gate else own
                        c=results[f'{label}/{gate}'];c['states']+=1;c['changes']+=take!=own;c['correct']+=take in truth
                        c['gains']+=take in truth and own not in truth;c['losses']+=take not in truth and own in truth
    write(HERE/'gradient-cv.json',dict(folds=4,criterion='native next F is smaller',results=results));print('gradient CV',dict(results),flush=True)
if __name__=='__main__':main()
