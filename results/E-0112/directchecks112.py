from scope112 import *
import cutlist112
from directmiddle112 import *
def run():
    require((disk.BASE/'S38.json').exists(),'missing first snapshot')
    src.cpu_only()
    root=mid.BASE/'A47'
    a=original('A47')[0];b=original('S47')[0]
    proof=read(root/'by-map.json')['A47'];d,_,conflicts=check_prefix(a,b,a,proof)
    require(paired(a,b)[0]['gain']==12 and len(conflicts)>0,'negative control')
    s=src.bundle(src.LAYOUT,'A')[0]['family']['native']
    require(physical(a,s)['success']==312,'old re-check')
    x=src.act.cpu_policy(src.source_receipt(src.pathspec('A47'),'A')[1]['net'])
    p=BASE/'checks';v=torch.zeros((96,x.head[0].in_features));q=x.head(v);a=q.argmax(1)
    def mock(net,rr):
     return [dict(commands=str(t))for t in a.tolist()],[[(v[i],q[i],int(a[i]))]for i in range(96)]
    def deny(*a,**kw):raise ValueError('bad resume')
    reg='dummy';rr=s[:96]
    with patch.object(src.act,'train_play',lambda:mock):
     u,ps=blocks(p,reg,rr)()(x,rr)
    with patch.object(src.act,'train_play',lambda:deny):
     v,qs=blocks(p,reg,rr)()(x,rr)
     require(u==v and all(all(torch.equal(t,r)if torch.is_tensor(t)else t==r for t,r in zip(i[0],j[0]))for i,j in zip(ps,qs)),'resume')
     for reg2,rows in [('other',rr),(reg,rr[::-1])]:
        try:blocks(p,reg2,rr)()(x,rows)
        except ValueError as ex:print('refused',ex)
        else:raise ValueError('unsafe')
    require(len(conflicts)==90,'prefix probe')
    print(name(p),len(conflicts),'prefix sub rejected',d)
    print(save(p/'selftest.json',dict(driver=digest(ENTRY),evidence=digest(root/'by-map.json'),substitute='R46 in lieu of A47 only on stored predictions',rejections=len(conflicts),rereads=96,wrong_source_and_order=2)))
if __name__=='__main__':run()
