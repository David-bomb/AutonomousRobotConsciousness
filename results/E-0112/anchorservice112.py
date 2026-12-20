"""H-31. Compare the exact service exercises emitted by the two isolated candidate sets."""
from scope112 import *
import cutlist112
import anchortrace112 as a,matched112 as m
from unittest.mock import patch
import io,contextlib
HERE=Path(__file__);BASE=X/'checks/anchor-service'/digest(HERE)[:10]
OLD=m.MATCH/'service-bank'
ACTIVE=a.BASE/'verified.json'
def run(stage):
    require(stage in ('before','after'),'phase')
    m.torch.set_num_threads(1)
    actual=stage=='after';folder=BASE/stage
    selected=read(ACTIVE)['comparison'] if actual else None
    if actual:
        require(digest(m.REFRESH/'verified.json')==read(ACTIVE)['bank'] and read(ACTIVE)['sources']==digest(a.program.DEST/'verified.json'),'new service source')
        require(read(BASE/'before/verified.json')['trial']['equal'],'no baseline')
    reg=m.pin(folder,dict(protocol='change two KL streams and nothing else in 134 winners. No training. Check all 960 parents for both arms.',matched=stage),
       [HERE,Path(m.__file__),Path(a.__file__),Path(cutlist112.__file__),X/'drive_matched112.py',OLD/'verified.json',OLD/'registration.json',
        m.REFRESH/'verified.json',a.program.DEST/'registration.json',*([ACTIVE,BASE/'before/verified.json'] if actual else [])])
    inventory=read(a.INDEX/'scope.json')['candidates']
    require(all(inventory[k]['budget']==262144 and a.limits.limits()[k]==262144 for k in a.TAGS),'different later horizon')
    evidence=[]
    for arm in 'AB':
        d=folder/arm
        native,teacher,base,hashes=m.source_bank('service',arm,True)
        require(len(native)==960 and sha(pack(base))==read(m.REFRESH/'verified.json')['detail']['best'],'original 600')
        inputs=dict(base)
        if actual:
            require(sha(pack(base))==selected['old'],'initial')
            for k,(before,after) in selected['cases'].items():
                require(inputs.get(k)==before,'case')
                if after is None:del inputs[k]
                else:inputs[k]=after
            require(sha(pack(inputs))==selected['new'],'unrecorded change to selection')
        original,signed=m.bundle(OLD,arm)
        with patch.object(m,'source_bank',lambda *args:(native,teacher,inputs,hashes)),contextlib.redirect_stdout(io.StringIO()):
            made,report=m.build_matched('service',arm,d,True)
        if not actual:require(original==made and report==signed['detail'],'baseline')
        def ids(data):return {k:[r['task_id']for r in seq]for k,seq in data['rows'].items()}
        x,y=ids(original),ids(made)
        diff={k:dict(lost=sorted(set(x[k])-set(y[k])),gained=sorted(set(y[k])-set(x[k])),same_order=x[k]==y[k])for k in x}
        evidence.append(dict(before=signed['detail'],after=report,equal=original==made,rows_equal=original['rows']==made['rows'],
            origin_equal=report['source']==signed['detail']['source'],changes=diff,data=save(d/'bank.json',made),
            changed_native=sorted(k for k in set(base)|set(inputs) if (base[k]['record'] if k in base else None)!=(inputs[k]['record']if k in inputs else None))))
    require(evidence[0]==evidence[1],'arm mismatch')
    rec=dict(registration=reg,trial=evidence[0],rollover={k:'no later excess under registered threshold' for k in a.TAGS})
    save(folder/'verified.json',rec)
    print(name(folder),rec['trial']['equal'],rec['trial']['origin_equal'],rec['trial']['changed_native'],rec['trial']['changes'])
if __name__=='__main__':run(sys.argv[1])
