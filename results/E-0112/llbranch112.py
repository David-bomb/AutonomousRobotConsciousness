"""M-33. Same first protocol for its only consumed LLDS producer. Match just the reference layout."""
from scope112 import *
import cutlist112
import llcopy112 as frozen,reference112 as fixed,drive_sources112 as drive
import stream112 as stream,seedtrack112,safeexec112 as guards
from unittest.mock import patch
ENTRY=Path(__file__);DEST=X/'checks/llds-ppo-policy'/digest(ENTRY)[:10]
KEY=frozen.KEY;TAG=frozen.TAG
s=drive.s
OLD_COLLECT=s.collector
OLD_BLOCK=s.block
def register():
    frozen.check('check')
    r=s.FIRST/'registration.json';old=read(r)
    old_spec=old['spec']
    require(read(fixed.WORK/'verified.json')['registration']==digest(fixed.WORK/'registration.json'),'method')
    spec={k:old_spec[k]for k in ('basis','choice','dev','inputs','selection','speed','fixed')}
    bound=read(frozen.BASE/'manifest.json')
    original=bound['experiments'][KEY]
    for arm in 'AB':
        require(drive.full_payload(s.FIRST,arm)[-1]==spec['basis'],'parent')
        for p in drive.full_inputs(s.FIRST,arm):require(digest(p)==bound['files'][name(p)]['sha256'],'unarchived')
    require(not spec['dev'] and not s.actual_selector(original['config']['config'])and not s.version(original['config']['config']),'configuration')
    spec.update(stage='M-33',order=[KEY],programs={KEY:old_spec['programs'][KEY]},original=digest(r),
       initial=original['config'],boundary='training only on own PPO fam4. Same two shuffles and LLDS loss. Recompute log p on each training batch from the frozen rollout policy.',
       limit='One group per fit. 262144-command threshold, finish full group. Compare old and replacement maps only. Do not select or change primary results.')
    files=[ENTRY,frozen.ENTRY,frozen.BASE/'manifest.json',r,Path(cutlist112.__file__),fixed.HERE,fixed.WORK/'verified.json',
           Path(fixed.witness.__file__),Path(fixed.exp.__file__),*[D/p for p in old['source']]]
    with guards.install():s.paired_register(DEST,spec,files)
    print(name(DEST),digest(DEST/'registration.json'),KEY)
def work(arm):
    cfg=read(DEST/'registration.json')['spec']['initial']
    capture={};notes=[]
    def assert_initial(folder,side,title,settings,reg,parent,l,q,h,rows,tape,**kw):
        require((folder,side,title,settings,parent,tape)==(DEST,arm,KEY,cfg['config'],cfg['parent'],b''),'wrong stream')
        require(s.fingerprint(stream.full(l,q,h))==cfg['before'] and sha(pack(rows))==cfg['tasks'] and
                kw['options']==cfg['options'],'same starting state, input tasks and options')
        return OLD_BLOCK(folder,side,title,settings,reg,parent,l,q,h,rows,tape,**kw)
    def collect(l,config):
        orig=OLD_COLLECT(l,config)
        def record(learner,row,group):
            require(not capture and learner is l and group==32,'single collected group')
            capture['weights']=s.net_digest(l.net)
            return orig(learner,row,group)
        return record
    def fitted(settings,weights):
        require(settings==cfg['config'] and s.initial_weights(weights)==cfg['options']['initial'],'configuration')
        def one(l,paths,a,method):
            require(len(paths)==32 and method=='llds' and len(a)==32,'method or update unit')
            issued=capture.pop('weights')
            stats,proof=fixed.train_group(l,paths,a,issued,loss=method)
            require(proof['aligned']['zero']==proof['aligned']['n'] and (any(a) or not stats[0][2]),'alignment')
            notes.append(dict(group=len(notes)+1,issued=issued,adv=sha(pack(a)),**proof))
            return stats
        return one
    with guards.install(),patch.object(stream,'seed_policy',seedtrack112.seeded),patch.multiple(s,
          block=assert_initial,collector=collect,fitter=fitted,inputs=lambda r,a:drive.full_inputs(s.FIRST,a),
          payload=lambda r,a:drive.full_payload(s.FIRST,a)):
        s.work(DEST,arm)
    group=read(DEST/arm/'reports'/(KEY+'.json'))[0]['groups']
    require(group==len(notes) and not capture,'one LLDS call per group')
    save(DEST/arm/'proof.json',notes)
def done():
    h=[digest(DEST/a/'proof.json')for a in 'AB']
    require(h[0]==h[1] and read(DEST/'verified.json')['registration']==digest(DEST/'registration.json'),'step agreement')
    save(DEST/'matched.json',dict(steps=h[0],source=digest(DEST/'verified.json')))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='register':register()
    elif mode=='run':register();guards.PAIR(ENTRY,DEST,[]);done()
    else:require(mode in ('A','B'),'worker');work(mode)
