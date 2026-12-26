"""Audit globally referenced names in the concrete runner modules without calling their entry points."""
from scope112 import *
import importlib,dis,types,builtins
PATH=X/'checks/python-bindings'/digest(Path(__file__))[:10]
def raw(p):return p.read_text('utf-8-sig')
import ast,functools,collections
mod={p.stem:ast.parse(raw(p)) for p in X.glob('*112.py')}
@functools.lru_cache(None)
def exports(a):
 out={}
 for x in mod[a].body:
  if isinstance(x,ast.Import):
   for t in x.names:
    out[t.asname or t.name.split('.')[0]]='lib:'+t.name
  if isinstance(x,ast.ImportFrom):
   for t in x.names:
    if t.name=='*':
     if x.module in mod:out.update(exports(x.module))
    else:out[t.asname or t.name]=(exports(x.module).get(t.name) if x.module in mod else None)or (x.module or '')+':'+t.name
  if isinstance(x,(ast.FunctionDef,ast.ClassDef)):out[x.name]=a+':'+x.name
  if isinstance(x,ast.Assign):
   for t in x.targets:
    if isinstance(t,ast.Name):out[t.id]=a+':'+t.id
 return {k:v for k,v in out.items()if not k.startswith('_')}
bad=[]
for a,t in mod.items():
 fixed={m.asname or m.name.split('.')[0]:'lib:'+m.name for x in t.body if isinstance(x,ast.Import)for m in x.names}
 act={x.value.id for x in ast.walk(t)if isinstance(x,ast.Attribute)and isinstance(x.value,ast.Name)}
 for k,imported_name in fixed.items():
  y=exports(a).get(k)
  if y and y!=imported_name and k in act:bad.append([a,k,imported_name,y])

ENTRIES='launch sizes census receipts conditional providers nativecut boundary inventorydelta cross transfer shortgoals thin discover paired extend returns rollout apprentice reversal prefixes drive_outlets drive_matched onward panels refresh finalstock unseen side guide excluded way joint bankstart liveviews turnfit reencode shards servicebank phasefit sameparent end freeze local'.split()
def globals_of(c):
    for line in dis.get_instructions(c):
        if line.opname in ('LOAD_GLOBAL','LOAD_FROM_DICT_OR_GLOBALS'):yield line.argval
    for inner in c.co_consts:
        if type(inner) is types.CodeType:yield from globals_of(inner)
def runtime():
    files={};unbound=[];shadows=[];occ=collections.Counter()
    for module in ENTRIES:importlib.import_module(module+'112')
    for a in sorted(set(mod).intersection(sys.modules)):
        module=sys.modules[a]
        if module.__file__ is None or Path(module.__file__).parent!=X:continue
        files[a]=digest(Path(module.__file__))
        names=vars(module)
        for x in mod[a].body:
            if isinstance(x,ast.Import):
                for v in x.names:
                    key=v.asname or v.name.split('.')[0]
                    if key not in names or not isinstance(names[key],types.ModuleType):
                        shadows.append([a,key,v.name,type(names.get(key)).__name__])
        missing=set()
        def visit(item):
            if isinstance(item,(staticmethod,classmethod)):item=item.__func__
            if isinstance(item,types.FunctionType):
                for k in globals_of(item.__code__):
                    occ[a]+=1
                    if k not in item.__globals__ and k not in vars(builtins):missing.add((a,item.__qualname__,k))
        for key,x in names.items():
            if isinstance(x,(types.FunctionType,type))and x.__module__==a:
                if isinstance(x,type):
                    for y in vars(x).values():visit(y)
                else:visit(x)
        unbound.extend(sorted(missing))
    audit=dict(files=files,entrypoints=ENTRIES,global_loads=occ,unbound=unbound,static_shadowing=bad,runtime_shadowing=shadows,static_files={p.stem:digest(p)for p in X.glob('*112.py')},code=digest(Path(__file__)))
    dest=PATH/('scope-'+sha(pack(audit))[:12]+'.json')
    save(dest,audit)
    print(name(dest),len(mod),len(files),sum(occ.values()),'shadows',bad,shadows,'unbound',len(unbound),unbound[:20])
if __name__=='__main__':runtime()
