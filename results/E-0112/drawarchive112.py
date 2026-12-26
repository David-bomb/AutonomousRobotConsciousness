"""Independent draw checks W-old and A-old-old. No training, no opening policies."""
from scope112 import *
import drawproof112 as witness
import numpy as np
where=X/'checks/draw-archive'/digest(Path(__file__))[:10]
def run():
    parent=read(witness.train.OLD/'verified.json')
    tags={'W0':'W-old','A00':'A-old-old'}
    documents={k:e(107)/(k[0]+'-checked.json')for k in tags}
    plan=dict(sampler=digest(Path(witness.__file__)),references={k:digest(f) for k,f in documents.items()},bank=digest(witness.train.OLD/'verified.json'),
              binding='E107 legacy negative and positive controls on all stored thresholds. The generator is never reset on W8192 -> A.')
    reg=save(where/'registration.json',plan)
    reports={};previous=None;position=0
    for key,label in tags.items():
        w=read(documents[key])['branches'][label]['budgets']
        goals=key=='A00'
        t=dict(seed=95002,inputs=[parent['native']['file'],parent['goal']['file']if goals else None])
        g,draw,dim=witness.streams(None,'A',key,t)
        if previous:g['pcg'].bit_generator.state=previous
        total=hashlib.sha256();zero=None
        for n in sorted(map(int,w)):
            ref=w[str(n)]
            for j in range(position,n):
                b=draw().astype('<i8')
                if j==8192:zero=b
                total.update(b.tobytes())
            require(total.hexdigest()==ref['draws'],'ordered draw '+label+' '+str(n))
            require(ref['examples']==(n-(8192 if goals else 0))*96,'count')
            previous=g['pcg'].bit_generator.state
            require(witness.fingerprint(previous)==ref['parts']['rng'],'state')
            position=n
            reports[key+str(n)]=dict(pc=ref['parts']['rng'],indices=total.hexdigest(),draws=ref['examples'],dimensions=dim)
            print(label,n,ref['examples'],total.hexdigest()[:10],flush=True)
        if goals:
            wrong=witness.streams(None,'A',key,t)[1]()
            require((wrong!=zero).any(),'reset identical')
            negative=int((wrong!=zero).sum())
    save(where/'verified.json',dict(registration=reg,reports=reports,reset_mismatch=negative))
    print(name(where),negative)
if __name__=='__main__':run()
