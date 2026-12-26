"""H-33: admission of one separately signed teacher, retaining earlier rejections and the original S38 curriculum."""
from scope112 import *
import cutlist112
import turnreview112 as review, turnguide112 as lab,turnarchive112 as cap
import admit112 as prior,graduate112 as driver, guide112 as guide
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/turn-consumer'/digest(ENTRY)[:10];AUTH=BASE/'ready.json'
TARGET=lab.ROOT;CHECK=review.BASE/'verified.json';BRANCH='H-33-native-rotation';STUDENT=X/'students/S38'
def requirement(t):
    return {'families':len(set(t['families']))>=6,'outside':t['outside']>=15,'helpful':t['helpful']>=45,'protective':t['protective']>=8}
def release(v,seal,reg):
    require(v['status']=='admitted' and v['teacher']==seal and seal['registration']==reg and seal['gate']is True,'unapproved report')
    require(seal['diagnostic']is True and seal['withheld']==380,'wrong mode')
    t=v['counts']['combined'];raw=seal['stats']
    require(t['gate']is True and all(requirement(t).values()) and len(t['families'])==len(set(t['families'])),'gate')
    require(not any(v['counts'][key]['gate']for key in ('direct','corridor')),'refusals')
    require(len(t['families'])==seal['families'] and t['outside']==seal['extension'] and
        (raw['helpful'],raw['protective'])==(t['helpful'],t['protective']) and
        0<=t['outside']<=t['helpful'] and v['rows']==8*(raw['helpful']+raw['protective']),'certificate')
def precheck():
    require(not STUDENT.exists(),'before S38')
    v=read(CHECK);a=read(TARGET/'verified.json');r=TARGET/'registration.json';reg=digest(r)
    release(v,a,reg);p=review.BASE/'registration.json'
    require(v['registration']==digest(p) and read(p)['candidate']==a and
        digest(review.BASE/'sources.json')==v['proof']and digest(review.BASE/'turned.json')==v['diagnostics'],'review')
    require(all(digest(D/key)==h for key,h in read(p)['inputs'].items()),'stale verification')
    sig=read(r)
    require(sig['spec']['before']==digest(cap.REGISTER) and sig['spec']['teacher']==lab.side.binding('A')==lab.side.binding('B')
        and sig['spec']['cert']==digest(lab.side.shelf()/'eligibility.json') and
        all(digest(D/key)==h for key,h in sig['source'].items()),'protocol')
    for s in 'AB':
        require(read(TARGET/s/'done.json')==a==read(TARGET/'sync'/s/'complete.json')and
           all(digest(TARGET/s/filename)==a[field]for filename,field in [('native-states.npz','file'),('result.json','result'),('comparison.json','comparison')]),'material')
    controls={name(home):cap.refusal(home)for home in (lab.side.SIDESET,guide.SAFE_SIDE)}
    permits=prior.authorized('S38')
    rejections={}
    for key in ('families','helpful','outside','protective','gate','integrity','side','status','approval','geometry','source'):
        h=dict(a);w=dict(v);z=dict(v['counts']['combined']);w['counts']=dict(v['counts'],combined=z)
        if key=='families':z[key]=z[key][:5]+z[key][:1]
        elif key in ('helpful','outside','protective'):z[key]={'helpful':44,'outside':14,'protective':7}[key]
        elif key=='gate':z['gate']=False
        elif key=='integrity':w['rows']-=8
        elif key=='side':h['result']='0'*64
        elif key=='status':w['status']='refused'
        elif key=='approval':h['gate']=False;w['teacher']=h
        elif key=='geometry':h['withheld']-=1;w['teacher']=h
        elif key=='source':h['registration']='0'*64;w['teacher']=h
        try:release(w,h,reg)
        except ValueError as e:rejections[key]=str(e)
        else:raise ValueError('false admission '+key)
    require(len(rejections)==11,'control')
    inputs=[ENTRY,lab.ENTRY,review.ENTRY,cap.ENTRY,cap.REGISTER,CHECK,p,r,Path(driver.__file__),Path(prior.__file__),*permits]
    info=dict(branch=BRANCH,code=digest(ENTRY),prerequisites={name(f):digest(f)for f in inputs},
              previous=controls,teacher=digest(TARGET/'verified.json'),material=a['result'],proof=digest(CHECK),negative=rejections,
              decision=v['counts']['combined'],student='S38 at 2048 updates from own S37-128. No change in batch composition or optimizer.')
    print(name(AUTH),save(AUTH,info),len(rejections),info['decision'])
def train(mode):
    require(mode in ('A','B','run'),'arm')
    a=read(AUTH);v=read(CHECK);cert=read(TARGET/'verified.json')
    require(a['code']==digest(ENTRY)and a['branch']==BRANCH and a['proof']==digest(CHECK)
        and a['teacher']==digest(TARGET/'verified.json')and a['material']==cert['result'],'preflight')
    release(v,cert,digest(TARGET/'registration.json'))
    require(all(digest(D/p)==h for p,h in a['prerequisites'].items()),'changed prerequisites')
    binding=dict(id=BRANCH,proof=digest(CHECK),approval=digest(AUTH),teacher=a['teacher'],rejections=2)
    verified=prior.authorized('S38')
    extension=[ENTRY,lab.ENTRY,cap.ENTRY,review.ENTRY,AUTH,CHECK,Path(cutlist112.__file__),Path(prior.__file__),*verified]
    orig=driver.student.paired_register
    def pin(root,spec,files):
        require(root==STUDENT and spec['ancestor']==lab.side.pair_input(lab.side.own_graduate('S37'))and
            spec['side']==a['material']and spec['passed']==2048 and spec['seed']==95002 and
            spec['batch']==96 and spec['transfer']=='weights-only; new Adam','fixed registration')
        return orig(root,dict(spec,turn_diagnostic=binding),files)
    if mode!='run':
        r=read(STUDENT/'registration.json')
        require(r['spec']['turn_diagnostic']==binding and all(r['source'][name(p)]==digest(p)for p in extension),'worker')
    with patch.object(guide,'SAFE_SIDE',TARGET),patch.object(driver.student,'paired_register',pin),patch.object(driver,'ENTRY',ENTRY),patch.object(driver,'CODE',driver.CODE+extension):
        driver.run('S38',mode,True)
    if mode=='run':
        r=read(STUDENT/'registration.json')
        require(r['spec']['turn_diagnostic']==binding and read(STUDENT/'verified.json')['registration']==digest(STUDENT/'registration.json'),'sealed')
        save(BASE/'student.json',dict(approved=digest(AUTH),registration=digest(STUDENT/'registration.json'),signed=digest(STUDENT/'verified.json'),branch=BRANCH))
if __name__=='__main__':
    if sys.argv[1:] == ['preflight']:precheck()
    else:
        require(sys.argv[1:3]==['S38','direct']and len(sys.argv)==4,'only admitted S38')
        train(sys.argv[3])
