"""Static binding audit of the actual local executors. No training, scoring or state installation."""
from scope112 import *
import importlib,dis,ast,types,builtins,collections
TASKS='atomic boundary consumers nativecut thin shortgoals seedtrack onward mixed discover paired bends cross transfer rollout providers extend reversal prefixes panels refresh finalstock excluded apprentice matched drive_matched drive_roads conditional side guide unseen way bankstart turnfit liveviews reencode phasefit servicebank end shards origin sameparent freeze'.split()
def code_refs(source):
    for instruction in dis.get_instructions(source):
        if instruction.opname in ('LOAD_GLOBAL','LOAD_FROM_DICT_OR_GLOBALS'):
            yield source.co_name,instruction.argval,source.co_firstlineno
    for part in source.co_consts:
        if isinstance(part,types.CodeType):yield from code_refs(part)
def inspect(module):
    p=Path(module.__file__);s=p.read_text('utf-8-sig')
    body=ast.parse(s)
    missing=set();bad=set()
    for fun,attr,line in code_refs(compile(s,str(p),'exec')):
        if attr not in vars(module) and attr not in vars(builtins):missing.add((fun,attr,line))
    for node in ast.walk(body):
        if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name):
            m=vars(module).get(node.value.id)
            if isinstance(m,types.ModuleType) and m.__name__.endswith('112') and not hasattr(m,node.attr):
                bad.add((m.__name__,node.attr,node.lineno))
    return dict(checksum=digest(p),unknown=sorted(missing),module_attributes=sorted(bad))
def check():
    for k in TASKS:importlib.import_module(k+'112')
    loaded=sorted(m for m in sys.modules if m.endswith('112') and Path(getattr(sys.modules[m],'__file__','') or '.').parent==X)
    report={s:inspect(sys.modules[s])for s in loaded}
    dest=X/'checks/static'/digest(Path(__file__))[:10]/(sha(pack(report))[:12]+'.json')
    save(dest,report)
    unknown={k:[i['unknown'],i['module_attributes']]for k,i in report.items()if i['unknown']or i['module_attributes']}
    print(name(dest),len(loaded),'marked',len(unknown),str(unknown)[:1500])
if __name__=='__main__':check()
