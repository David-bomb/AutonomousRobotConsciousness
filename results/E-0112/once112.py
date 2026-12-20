"""M-42. Preserve the existing greedy evaluator, seal before publishing the two derived files."""
from scope112 import *
import cutlist112
import early112 as original
from unittest.mock import patch
ENTRY=Path(__file__);EVAL=original.action_dev
def metrics(rows,w):
    require(len(rows)==len({r['name']for r in rows})==100 and all(r['steps']==len(r['commands'])and
          r['steps']>0 and r['success'] in (0,1) and 0<=r['bumps']<=r['steps']for r in rows),'bad ledger')
    return dict(wins=sum(r['success']for r in rows),steps=sum(r['steps']for r in rows),
               bumps=sum(r['bumps']for r in rows),weights=w,tape=sha(pack(rows)))
def key(folder,owner,weights,panel):
    ids=sorted(r['name']for r in panel)
    require(len(set(ids))==len(ids)==100,'duplicates')
    return dict(folder=name(folder),owner=owner,weights=weights,panel=sha(pack(panel)),names=sha(pack(ids)),
        driver=digest(ENTRY),kernel=digest(Path(original.__file__)))
def seal(folder,binding,rows):
    require(binding['names']==sha(pack(sorted(r['name']for r in rows))),'cohort changed')
    body=dict(binding=sha(pack(binding)),rows=rows,score=metrics(rows,binding['weights']))
    return save(folder/'dev-capsule.json',dict(body=body,sha256=sha(pack(body))))
def verify(folder,binding,repair=False):
    started=folder/'dev-start.json';bundle=folder/'dev-capsule.json'
    require(started.is_file()and read(started)==binding and name(folder)==binding['folder'],'dev generation')
    require(bundle.is_file(),'uncertain partial measurement')
    obj=read(bundle);body=obj['body']
    require(set(obj)=={'body','sha256'} and obj['sha256']==sha(pack(body))and
        body['binding']==digest(started)==sha(pack(binding))and
        body['score']==metrics(body['rows'],binding['weights'])and
        binding['names']==sha(pack(sorted(r['name']for r in body['rows']))),'bad generation')
    files=[(folder/'dev.json',body['rows']),(folder/'score.json',body['score'])]
    marker=dict(start=digest(started),capsule=digest(bundle),score=sha(pack(body['score'])),ledger=body['score']['tape'])
    if (folder/'dev-published.json').exists():
        require(read(folder/'dev-published.json')==marker,'torn publication')
    for p,r in files:
        if p.is_file():require(digest(p)==sha(pack(r)),'foreign derived file '+p.name)
        else:require(repair,'missing derived file')
    for p,r in files:
        if repair:save(p,r)
        require(digest(p)==sha(pack(r)),'derived')
    if repair:save(folder/'dev-published.json',marker)
    require(read(folder/'dev-published.json')==marker,'torn publication')
    return body['score']
def make(owner,root,trial=False,hook=None):
    def once(net,folder):
        require(folder.is_relative_to(root)and '..'not in folder.parts and permitted(folder),'path')
        panel=original.course.assess_rows('dev')
        if not trial:require(all(r['name'].startswith('e18-dev-')for r in panel),'only E-0018 dev')
        else:require(all(r['name'].startswith('synthetic-')for r in panel),'synthetic only')
        weights=original.net_digest(net);binding=key(folder,owner,weights,panel)
        net.eval()
        files=['dev-start.json','dev-capsule.json','dev.json','score.json','dev-published.json']
        if any((folder/f).exists()for f in files):
            return verify(folder,binding,repair=True)
        save(folder/'dev-start.json',binding)
        def record(p,x):
            require(p in (folder/'dev.json',folder/'score.json'),'unexpected output')
            if p==folder/'dev.json':
                require(original.net_digest(net)==weights,'actor changed')
                seal(folder,binding,x)
                if hook is not None:hook()
            return save(p,x)
        with patch.object(original,'save',record):
            result=EVAL(net,folder)
        require(result==verify(folder,binding,repair=True),'wrong dev')
        return result
    return once
