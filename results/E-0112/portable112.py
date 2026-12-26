"""Materialize convenient named copies from the original sealed archive.
No new training state or user directory is used as a source of parameters.
"""
from scope112 import *
import zipfile,io,torch
HERE=Path(__file__)
BASE=X/'portable-v1'
OUT=BASE/'policies-M1.zip'
ARCHIVE='c145d9317401617720eb80ad4edd493e13ef8980c7fd5f56c28fd5d3fb0bf239'
GRAPH='c4515d77413f368f1f795ffd3e0a87263c28fda8a32200a9894db8e045f795e9'
WINNER='f1c97fbc299a2cb9c4553d0198368715c24dc5893050fb12cd06dce41fa630e5'
INFO="""# Архивные политики до повтора E-0112

Чемпион — weights/M1.pt. SHA-256 файла указан в manifest.json.
Оценка на dev E-0018 по сохранённой политике составила 50/100 и 2/8 обязательных объездов.

Включены 55 снимков графа экспериментов, в том числе альтернативные ветви.
Каждый файл взят побайтно из резервной копии на начало аудита.
Каждый файл содержит encoder="cnn" и словарь state с 10 тензорами сети.
Внешняя память, состояние Adam, очереди, генераторы,
банки примеров и симулятор в этот переносимый комплект не включены.
Для восстановления обучения нужен полный архив и утверждённые границы поколений.
Поле parent в описи прослеживает передачу весов. Оно не перечисляет учителей и источники карт.
Сохранение снимка и повторная оценка его поведения сами по себе не подтверждают обучение с нуля.

Распаковывать в новый каталог. Перед чтением сверить SHA-256 ZIP по seal.json рядом с ним,
затем длину и SHA-256 нужного файла. PyTorch загружать с weights_only=True и map_location="cpu".
"""
def safe_tensor(data):
    obj=torch.load(io.BytesIO(data),weights_only=True,map_location='cpu')
    require(isinstance(obj,dict) and set(obj)=={'encoder','state'} and obj['encoder']=='cnn','encoder')
    net=obj['state']
    require(isinstance(net,dict) and len(net)>0 and all(isinstance(k,str) and torch.is_tensor(v) and v.is_floating_point()
              and v.device.type=='cpu'and torch.isfinite(v).all().item() for k,v in net.items()),'unrecognized weight format')
    shapes={k:[list(v.shape),str(v.dtype)]for k,v in net.items()}
    return shapes,sum(v.numel()for v in net.values())
def catalog():
    require(digest(X/'dependencies.json')==GRAPH,'graph')
    nodes=read(X/'dependencies.json')['main'];seal=read(A/'seal.json')
    require(seal['zip']==ARCHIVE and digest(A/'manifest.json')==seal['manifest'],'authority')
    require(len(nodes)==len(set(v['weight']for v in nodes.values()))==55 and nodes['M1']['weight']==WINNER,'scope')
    files=read(A/'manifest.json')['files']
    meta={};schema=None
    with zipfile.ZipFile(A/'before.zip')as original:
        require(sha(original.read('manifest.json'))==seal['manifest'],'wrong index')
        for k,r in sorted(nodes.items()):
            require(re.fullmatch('[A-Z]+[0-9]+',k) and permitted(D/r['path']),'weight label')
            f=files[r['path']];h=f['sha256']
            require(r['weight']==h and r.get('parent_sha256')==nodes.get(r.get('parent'),{}).get('weight'),'chain')
            blob=original.read('b/'+h)
            require(len(blob)==f['size'] and sha(blob)==h,'weight body')
            s,n=safe_tensor(blob)
            if schema is None:schema=s
            require(schema==s and n==93152,'architecture '+k)
            meta[k]=dict(file='weights/'+k+'.pt',source=r['path'],bytes=len(blob),sha256=h,parent=r.get('parent'),parent_sha256=r.get('parent_sha256'),parameters=n)
    return dict(graph=GRAPH,original_zip=ARCHIVE,manifest=seal['manifest'],policies=meta,layout=schema,champion='M1',contents='archived encoder and model state dictionary')
def put(z,key,data):
    r=zipfile.ZipInfo(key,date_time=(2026,12,17,0,0,0));r.compress_type=zipfile.ZIP_DEFLATED
    z.writestr(r,data)
def work(cmd):
    torch.set_num_threads(1)
    if cmd=='make':require(digest(A/'before.zip')==ARCHIVE,'wrong primary archive')
    else:require(cmd=='verify','mode')
    meta=catalog()
    if cmd=='make':
        out=io.BytesIO()
        with zipfile.ZipFile(A/'before.zip')as orig,zipfile.ZipFile(out,'w')as z:
            put(z,'README.md',INFO.encode('utf-8'));put(z,'manifest.json',pack(meta))
            for k,v in meta['policies'].items():put(z,v['file'],orig.read('b/'+v['sha256']))
        save(OUT,out.getvalue())
    with zipfile.ZipFile(OUT)as z:
        require(len(z.infolist())==57 and z.testzip()is None and z.read('README.md')==INFO.encode('utf-8') and z.read('manifest.json')==pack(meta),'packet')
        for k,v in meta['policies'].items():
            b=z.read(v['file'])
            require(len(b)==v['bytes']and sha(b)==v['sha256']and safe_tensor(b)==(meta['layout'],v['parameters']),'verification '+k)
    seal=dict(sha256=digest(OUT),file=name(OUT),bytes=OUT.stat().st_size,origin=ARCHIVE,graph=GRAPH,weights=55,
              index=sha(pack(meta)),M1=WINNER,code=digest(HERE),torch=torch.__version__)
    if cmd=='make':save(BASE/'seal.json',seal)
    require(read(BASE/'seal.json')==seal,'changed archive')
    print(seal)
if __name__=='__main__':work(sys.argv[1])
