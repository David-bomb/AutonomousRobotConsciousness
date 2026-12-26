"""H-03 / H-19. Separate missing maps, changed targets and changed action sequences."""
from scope112 import *
import gatecheck112 as ge,collections,zlib
HERE=X/'checks/training-diff'/digest(Path(__file__))[:10]
OLD=X/'historical-experience'
def compare(folder,a,b,goal=False):
    key=['parent','group','ride']if goal else ['source_branch','source_group','source_ride']
    common=sorted(set(a)&set(b))
    new=sorted(set(b)-set(a));removed=sorted(set(a)-set(b))
    changes={};counts=collections.Counter()
    for t in common:
        s,q=a[t],b[t]
        if goal:require(s['parent']==q['parent'],'moved parent')
        else:require(s['name']==q['name'] and s['geometry']==q['geometry'],'profile')
        oc,nc=s['commands'],q['commands']
        equal=oc==nc
        if equal:require(s['actual_return']==q['actual_return'],'same route reward')
        assignments=[s[k]for k in key],[q[k]for k in key]
        counts.update(equal=equal,different=not equal,origin_change=assignments[0]!=assignments[1],
                      different_actor=assignments[0][0]!=assignments[1][0],identical_with_new_source=equal and assignments[0]!=assignments[1],
                      shorter=len(nc)<len(oc),longer=len(nc)>len(oc))
        early=next((i for i,(l,r)in enumerate(zip(oc,nc),1)if l!=r),None)
        require(equal==(early is None),'proper prefix should end at goal')
        if not equal or assignments[0]!=assignments[1]:
            changes[t]=dict(first=early,length=[len(oc),len(nc)],sources=assignments)
    def census(bank):
        return dict(tasks=len(bank),parents=len({r['parent']for r in bank.values()})if goal else len(bank),
             steps=sum(len(r['commands'])for r in bank.values()),states=8*sum(len(r['commands'])for r in bank.values()))
    evidence=save(HERE/(folder+'.json'),dict(added=new,removed=removed,changed=changes,common=common))
    return dict(left=census(a),right=census(b),shared=len(common),gained=len(new),lost=len(removed),**counts,maps=evidence)
def main(phase):
    meta=read(OLD/'verified.json')
    require(digest(OLD/'selected.z')==meta['data'] and digest(OLD/'registration.json')==meta['registration'],'frozen inventory')
    old=json.loads(zlib.decompress((OLD/'selected.z').read_bytes()))
    output=dict(archive=meta['data'],script=digest(Path(__file__)))
    if phase=='targets':
        pair,rec=ge.paired(X/'nominal-goals')
        require(rec==read(X/'nominal-goals/verified.json'),'receipt')
        output['paired']=rec['raw']
        h=old['goals'];p=pair['nominal'];q=pair['complete']
        require(len(h['best'])==1865 and h['first']==q['first'] and all(h['first'][t]==n for t,n in p['first'].items()),'matched parent order')
        matched={t:r for t,r in h['best'].items()if r['parent']in p['first']}
        output['same_parents']=compare('850-parents',matched,p['best'],True)
        output['additional']=compare('110-parents',{t:r for t,r in h['best'].items()if t not in matched},
                     {t:r for t,r in q['best'].items()if t not in p['best']},True)
        output['complete']=compare('all-parents',h['best'],q['best'],True)
        require(output['same_parents']['right']['states']==rec['detail']['before']['states'] and
                output['complete']['left']['states']==meta['goal']['states'],'packed size')
        for k in ('gained','lost','shared','equal','different'):
            require(output['complete'][k]==output['same_parents'][k]+output['additional'][k],'decomposition')
        output['off_path']=[sum(r['off_geodesic']for r in m['sources'].values()) for m in (h,p,q)]
    elif phase=='native':
        data,info=ge.paired(X/'native-cut');nom=data['source']['native']
        require(info==read(X/'native-cut/verified.json'),'nominal bank')
        new=read(X/'experience/verified.json');sig=new['detail']['data']
        for s in 'AB':require(digest(X/'experience'/s/'selected.z')==sig,'bank')
        full=json.loads(zlib.decompress((X/'experience/A/selected.z').read_bytes()))['native']
        require(all(full[k]==v for k,v in nom.items()) and set(full)-set(nom)<=set(info['detail']['missing']),'supplement')
        output.update(paired=sig,nominal=compare('native-nominal',old['native'],nom),complete=compare('native-full',old['native'],full))
        require(output['complete']['left']['states']==meta['native']['states'] and
          output['complete']['right']['states']==new['detail']['native']['states'],'packed size')
    else:raise ValueError(phase)
    save(HERE/(phase+'-verified.json'),output)
    print(name(HERE),phase,output['complete'])
if __name__=='__main__':main(sys.argv[1])
