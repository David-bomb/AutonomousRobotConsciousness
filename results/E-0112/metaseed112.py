"""M-31. Run registration-only code with fake seed, fake folder and fake engine. No learner is created."""
from scope112 import *
import ast,types,copy
from unittest.mock import patch
OLD='0d7bbba32e3617a44927766cb621e92ed6ac9ff16e4ea982101f396b7f11345e'
PRE=X/'checks/retained-source'/OLD/'spread112.py'
FILE=X/'spread112.py'
HERE=Path(__file__)
OUT=X/'checks/model-seed'/digest(HERE)[:10]
PROTO=X/'early/registration.json'
def run(file,alternate,broken=False):
    captured={};base=read(PROTO)
    def note(s):captured.setdefault('effective',[]).append(s)
    def stub(*ar):
        mock.setup();mock.setup(captured['spec']['seed'])
        return 0
    mock=types.SimpleNamespace(ROOT=X/'early',setup=note,run=stub,wait_peer=None,learning=types.SimpleNamespace(SEED=None))
    def init(s):mock.learning.SEED=s;note(s)
    mock.setup=init
    def record(target,spec):
        require(target==Path('NOFILE')/str(alternate)/'registration.json','unexpected mock path')
        captured['spec']=copy.deepcopy(spec)
    def get(job):
        require(job=='roots','input')
        return Path('NOFILE'),'not-a-registration',dict(prototype=digest(PROTO),seeds=[alternate])
    ns=dict(early=mock,config=get,require=require,patch=patch,read=read,digest=digest,save=record,name=name,HERE=file)
    tree=ast.parse(file.read_text('utf-8-sig'))
    keep=[z for z in tree.body if isinstance(z,ast.FunctionDef) and z.name in ('new_teacher','check_subject','subject_spec')]
    exec(compile(ast.Module(keep,type_ignores=[]),str(file),'exec'),ns)
    ns['new_teacher'](alternate)
    s=captured['spec']
    require(s['seed']==alternate and s['roots']==captured['effective']==[alternate]*2,'wrong root')
    mismatches=[]
    for i,(before,after) in enumerate(zip(base['base'],s['base'],strict=True)):
        if after['model_seed']!=alternate:mismatches.append(i)
        require(dict(after,model_seed=before['model_seed'])==before,'other metadata altered')
    require(len(mismatches)==(5 if broken and alternate!=base['seed']else 0),'stale count '+str(mismatches))
    errors=[]
    if not broken:
        ns['check_subject'](s,base,alternate)
        for k in ('seed','roots','model_seed','deck_seed','seed_of_deck','budget','rows_sha256','missing'):
            d=copy.deepcopy(s)
            if k=='seed':d[k]+=1
            elif k=='roots':d[k][1]+=1
            elif k=='missing':d['base'].pop()
            elif k=='rows_sha256':d['base'][1][k]='invalid'
            else:d['base'][1]['seed'if k=='seed_of_deck'else k]+=1
            try:ns['check_subject'](d,base,alternate)
            except ValueError:errors.append(k)
            else:raise ValueError('accepted '+k)
    return dict(model=[t['model_seed']for t in s['base']],deck=[t['deck_seed']for t in s['base']],
        effective=captured['effective'],stale=mismatches,rejected=errors)
def main(mode):
    require(digest(PRE)==OLD,'source')
    prev={str(j):run(PRE,j,True) for j in (95002,101)}
    save(OUT/'original.json',dict(before=OLD,mock=prev,code=digest(HERE),plan=digest(PROTO)))
    if mode=='before':print(name(OUT),prev);return
    require(mode=='after' and digest(FILE)!=OLD,'mode')
    post={str(j):run(FILE,j,False) for j in (95002,101)}
    require(all(post[k]['effective']==prev[k]['effective'] and post[k]['deck']==prev[k]['deck']for k in post),'unchanged')
    save(OUT/'verified.json',dict(previous=digest(OUT/'original.json'),after=digest(FILE),checks=post,
        scope='Isolated registration and setup calls with an inert test double. No model, map, actual new seed experiment or derived score.'))
    print(name(OUT),post)
if __name__=='__main__':main(sys.argv[1])
