"""E-0112. Named, uncompressed inference files after independent runs.
Export each point once; check every tensor against both signed sources and compare the historical file offline.
"""
from scope112 import *
import io,torch,zipfile
import chainbook112 as book,portable112 as old
HERE=Path(__file__)
DIR=X/'replicated-weights'
OUT=X/'checks/plain-models'/digest(HERE)[:10]
PIN={'chainbook112.py':'5bc225cec4010d386d5e85f28fd1abae21a90ef05092e2d698a02da1edd3fe58',
     'engine112.py':'4a36189ec62609a96b2d1cc35c0185f43c247592cc7d04858176d95eadaf36fe',
     'bridge112.py':'93ba49d3da6ff1af63f9d619e8b2afeab8e43c5e53bed7a299b858fe585dccea',
     'portable112.py':'0ba2588bbcbb94d0c7f680a6a116f8ec8fa8600c3692bdeb0ff1a9daeba20749',
     'portable-v1/seal.json':'5fe27abad6ef4a10b4e96e34b82261949e099f8c81ec30be24b138e54ab0ff58',
     'portable-v1/policies-M1.zip':'c8e543fbe0024921b8e3f925e07fc1f7858d89f2799bc6c674995ad1522431c2'}
NOTE="""# Политики повторной проверки E-0112

Копии для инференса от B01 до M1. Содержат сеть CNN и словарь state.
Две линии построены с одинаковыми seed. В файл попадает одна копия после сравнения всех тензоров обеих линий.
B00 зафиксирован в описи по хешу инициализации. Родители, бюджеты и исходные поколения приведены в manifest.json.
Учителя, банки примеров, Adam, внешняя память и генераторы не входят в переносимые файлы.
Для продолжения обучения нужны исходные подтверждённые поколения.
Параметры получены по протоколу с зарегистрированными отклонениями от исторического.
Архивный чемпион хранится отдельно в portable-v1. Эти политики его не заменяют.
"""
def compare(a,b):
    require(set(a)==set(b)and len(a)==10,'ten tensors')
    out={};absolute=0;size=0
    for k,x in a.items():
        y=b[k]
        require(x.shape==y.shape and x.dtype==y.dtype==torch.float32 and torch.isfinite(x).all().item()and torch.isfinite(y).all().item(),'tensor format')
        d=(x.double()-y.double()).abs()
        n=int((x!=y).sum().item())
        # A changed signed zero must not silently pass an exact comparison.
        raw=int((x.contiguous().view(torch.int32)!=y.contiguous().view(torch.int32)).sum().item())
        out[k]=dict(numeric=n,bits=raw,maximum=d.max().item(),l2=torch.linalg.vector_norm(d).item())
        absolute+=raw;size+=x.numel()
    require(size==93152,'architecture')
    return dict(total=absolute,parameters=size,per_tensor=out)
def source(a,s,key):
    home=X/a['home'];folder=home/s/a['tag']
    require(key in book.PROG and re.fullmatch('[A-Z]+[0-9]+',key),'name')
    rec=a['signatures'][s]
    mark=D/rec['marker']
    require(mark.parent.parent==folder and mark.name=='COMMIT' and mark.resolve()==mark and
            re.fullmatch('gen-[0-9a-f]{32}',mark.parent.name),'origin')
    require(mark.read_text('ascii')==rec['receipt']==digest(mark.parent/'receipt.json'),'publication')
    require(digest(mark.parent/'state.pt')==rec['state_bytes']and digest(folder/'contract.json')==a['contract'],'body')
    ident=read(folder/'contract.json')
    require(ident['registration']==digest(home/'registration.json')==read(home/'verified.json')['registration'],'source signature')
    require(ident['parent']==a['parent'] and ident['budget']==a['budget'] and ident['unit']==a['unit'] and ident['branch']==a['tag'],'contract')
    if home==X/'early':
        m,state,tape,_=book.loader.load(folder,ident)
    else:
        m,state,tape,_=book.loader.fetch(home,s,a['tag'],a['unit'],a['budget'])
    require(sha(pack(m))==rec['receipt'] and m['semantic']==a['key'] and m['parts']==a['parts'] and m['weights']==a['weights'] and
            sha(tape)==a['content']and book.loader.fingerprint(state)==a['state']and m['end']==a['end'],'wrong state')
    require(book.loader.receipt(m)==read(home/'sync'/s/(a['tag']+'.json')),'peer')
    return state['net']
def encoded(net):
    out=io.BytesIO()
    torch.save({'encoder':'cnn','state':{k:t.detach().clone().contiguous()for k,t in net.items()}},out)
    return out.getvalue()
def unpack(b,layout,w):
    with zipfile.ZipFile(io.BytesIO(b))as z:
        require(z.testzip()is None and all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist()),'plain PyTorch storage')
    require(old.safe_tensor(b)==(layout,93152),'architecture')
    net=torch.load(io.BytesIO(b),weights_only=True,map_location='cpu')['state']
    require(book.loader.initial_weights(net)==w,'round-trip')
    return net
def negatives(net,layout,w):
    failures={}
    for k in ['short','wrong hash','changed coefficient','format','nonfinite','signed zero']:
        data=encoded(net);target=w
        if k=='wrong hash':target='e'*64
        if k=='short':data=data[:-120]
        p={n:v.clone()for n,v in net.items()}
        f=next(iter(p));v=p[f].flatten()
        if k=='changed coefficient':v[0]+=1;data=encoded(p)
        if k=='nonfinite':v[0]=float('nan');data=encoded(p)
        if k=='format':p[f]=p[f].double();data=encoded(p)
        if k=='signed zero':
            v[0]=-0.;q={n:t.clone()for n,t in p.items()};q[f].flatten()[0]=0.
            test=compare(p,q)
            require(test['total']==1 and test['per_tensor'][f]['numeric']==0,'signed zero')
            failures[k]='bit difference';continue
        try:unpack(data,layout,target)
        except (ValueError,zipfile.BadZipFile,RuntimeError)as ex:failures[k]=str(ex)
        else:raise ValueError('accepted '+k)
    return failures
def run(cmd):
    require(cmd in ('check','save','verify'),'mode')
    torch.set_num_threads(1)
    for f,h in PIN.items():require(digest(X/f)==h,f)
    sample=cmd=='check'
    limit='X32'if sample else'M1'
    graph=book.OUT/(limit+'.json')
    plans=read(graph);nodes=plans['actors'];init=nodes['B00']
    require(plans['through']==limit and plans['historical']==digest(X/'dependencies.json')==old.GRAPH,'graph')
    require(digest(X/'early/A/B00.json')==digest(X/'early/B/B00.json')==init['key'],'initialization')
    names=[f'B{i:02}'for i in range(1,13)]+book.PLAN[:book.PLAN.index(limit)+1]
    require(set(nodes)==set(names)|{'B00'},'points')
    manifest=dict(check=digest(HERE),source=digest(graph),references=PIN,initial=init,actors={})
    nets={};stats={};meta=manifest['actors']
    with zipfile.ZipFile(old.OUT)as z:
        index=z.read('manifest.json')
        require(sha(index)==read(old.BASE/'seal.json')['index'],'old catalog')
        listing=json.loads(index);layout=listing['layout']
        def former(k):
            v=listing['policies'][k];b=z.read(v['file'])
            require(sha(b)==v['sha256']==book.PROG[k]['weight'] and old.safe_tensor(b)==(layout,93152),'archived weight')
            return torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)['state']
        h0=book.loader.initial_weights(former('B00'))
        manifest['historical_initial_same']=h0==init['weights']
        for k in names:
            a=nodes[k];parent=a['parent_name']
            require(parent==book.PROG[k]['parent']and a.get('origin',a['parent'])==nodes[parent]['key'],'parent '+k)
            x,y=[source(a,s,k)for s in 'AB']
            require(not compare(x,y)['total'],'different paired networks')
            f=DIR/'weights'/(k+'.pt')
            if cmd=='save'and not f.exists():save(f,encoded(x))
            b=encoded(x)if sample else f.read_bytes()
            cur=unpack(b,layout,a['weights'])
            require(not compare(x,cur)['total'],'serialized output')
            if k=='B01':manifest['tests']=negatives(cur,layout,a['weights'])
            match=compare(cur,former(k))
            prior=nets.get(parent)
            delta=compare(cur,prior) if prior is not None else None
            if k=='M1':
                require(set(l for l,v in delta['per_tensor'].items()if v['bits'])<={'head.0.weight'},'M1 layer')
                u='head.0.weight';cols=[j for j in range(cur[u].shape[1])if j!=623]
                require(torch.equal(cur[u][:,cols].contiguous().view(torch.int32),prior[u][:,cols].contiguous().view(torch.int32)),'M1 column')
            nets[k]=cur
            stats[k]=[match['total'],None if delta is None else delta['total']]
            meta[k]=dict(file='weights/'+k+'.pt',bytes=len(b),sha256=sha(b),tensors=a['weights'],parent=parent,parent_key=nodes[parent]['key'],
                         stage=a['tag'],seed=a['seed'],key=a['key'],budget=a['budget'],unit=a['unit'],end=a['end'],signed=a['signatures'],
                         contract=a['contract'],teacher=a.get('teacher'),change_from_parent=delta,change_from_archive=match)
    if sample:
        save(OUT/'control.json',dict(source=digest(graph),samples=stats,signature=sha(pack(manifest)),negatives=manifest['tests']))
    else:
        require(read(OUT/'control.json')['negatives']==manifest['tests'],'fixtures')
        if cmd=='save':
            save(DIR/'manifest.json',manifest);save(DIR/'README.md',NOTE.encode('utf-8'))
        require(read(DIR/'manifest.json')==manifest and raw_check(DIR/'README.md',NOTE),'catalog')
        require(set(p.name for p in (DIR/'weights').iterdir())==set(k+'.pt'for k in names),'inventory')
        report=dict(catalog=digest(DIR/'manifest.json'),notes=digest(DIR/'README.md'),proof=digest(graph),
            test=digest(OUT/'control.json'),n=len(names),bytes=sum(t['bytes']for t in meta.values()),same_initial=manifest['historical_initial_same'],
            identical=[k for k in stats if stats[k][0]==0],changes=stats,M1=meta['M1']['sha256'])
        if cmd=='save':save(DIR/'seal.json',report)
        require(read(DIR/'seal.json')==report,'seal')
        if cmd=='verify':save(OUT/'verified.json',dict(seal=digest(DIR/'seal.json'),evidence=report))
    print(cmd,name(OUT),len(names),manifest['historical_initial_same'],stats)
def raw_check(p,expected):return p.read_bytes()==expected.encode('utf-8')
if __name__=='__main__':run(sys.argv[1])
