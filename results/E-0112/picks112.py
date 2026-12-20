"""M-58. Static inventory for the selection rule in online112.registered.
Only inspect Python definitions on the explicit Q / E-0103 / E-0110 code paths. No execution of recovered functions.
"""
from scope112 import *
import cutlist112
import ast,symtable,builtins,collections
ENTRY=Path(__file__);BASE=X/'checks/selected-definitions'/digest(ENTRY)[:10]
VERSION=e(110)/'archive-v1/registered'
SIG=X/'checks/successive-inputs/e299d1b4a7/registration.json'
LEDGER=X/'checks/code-after-m1/ecc08a592e/baseline.json'
PRIOR={SIG:'da9c7844de63e0d57c2a0f2790152c67daedb667dd90dda49f592ebaad733408',LEDGER:'afcee4b973200f3ce47f5505985f6bf55ff1a77ca4e1c308f61d48513307c6a1'}
def bodies(p,defs):
    text=p.read_text('utf-8-sig')
    body=[t for t in ast.parse(text).body if isinstance(t,(ast.ClassDef,ast.FunctionDef))and t.name in defs]
    if {t.name for t in body}!=defs:return None
    tree=ast.Module(body=body,type_ignores=[])
    src=ast.unparse(tree)
    table=symtable.symtable(src,str(p),'exec')
    def globals_in(tb):
        seen={k.get_name()for k in tb.get_symbols() if k.is_global()and k.is_referenced()}
        for child in tb.get_children():seen.update(globals_in(child))
        return seen
    env=sorted(globals_in(table)-set(dir(builtins))-defs)
    return dict(order=[t.name for t in body],ast=sha(ast.dump(tree,include_attributes=False).encode()),namespace_references=env)
def spec(tree,p,c):
    x,y,env=c.args
    if isinstance(x,ast.Constant)and isinstance(y,ast.Constant):return [(x.value,y.value)]
    if p.name=='matched112.py'and ast.unparse(x)=="SCRIPT[k] + '.py'" and ast.unparse(y)=='GROUPS[k]':
        values={}
        for n in tree.body:
            if isinstance(n,ast.Assign)and len(n.targets)==1 and getattr(n.targets[0],'id',None)in ('SCRIPT','GROUPS'):
                require(isinstance(n.value,ast.Call)and ast.unparse(n.value.func)=='dict'and not n.value.args,'dispatch map')
                values[n.targets[0].id]={v.arg:ast.literal_eval(v.value)for v in n.value.keywords}
        require(values['GROUPS'].keys()==values['SCRIPT'].keys(),'paired programs')
        return [(stem+'.py',values['GROUPS'][k])for k,stem in values['SCRIPT'].items()]
    require(p.name in ('matched112.py','roads112.py','curricula112.py'),'unbounded selection '+name(p))
    loop,=[node for node in ast.walk(tree)if isinstance(node,ast.For)and c in list(ast.walk(node))]
    f,g=loop.target.elts
    require(ast.unparse(x)==f.id+" + '.py'"and ast.unparse(y)==g.id,'expression')
    return [(stem+'.py',names)for stem,names in ast.literal_eval(loop.iter)]
def candidates(p,tree,aliases):
    parents={ch:n for n in ast.walk(tree)for ch in ast.iter_child_nodes(n)}
    for t in ast.walk(tree):
        if isinstance(t,ast.alias)and t.name=='registered'and t.asname:aliases.append([name(p),t.lineno,'import',t.asname])
        if isinstance(t,ast.Attribute)and t.attr=='registered':aliases.append([name(p),t.lineno,'attribute',ast.unparse(t)])
        if isinstance(t,ast.Name)and t.id=='registered'and isinstance(t.ctx,ast.Load):
            n=parents[t]
            if not isinstance(n,ast.Call)or n.func is not t:
                aliases.append([name(p),t.lineno,'other name use',ast.unparse(n)[:120]])
                continue
            require(len(n.args)==3 and not n.keywords,'loader signature')
            for path,fields in spec(tree,p,n):yield n.lineno,ast.unparse(n.args[2]),path,fields
def inventory():
    require(all(digest(p)==h for p,h in PRIOR.items()),'registration')
    baseline=read(LEDGER)['files'];registered_files=read(SIG)['source']
    schema=ast.parse((X/'online112.py').read_text('utf-8-sig'))
    q,=[t for t in schema.body if getattr(t,'name',None)=='registered']
    require("path = V / file" in ast.unparse(q)and "path = F / file" in ast.unparse(q)and
           digest(X/'online112.py')==registered_files[name(X/'online112.py')],'resolver')
    calls=[];sources={};aliases=[];total=0
    for p in sorted(X.iterdir()):
        if p.suffix!='.py':continue
        require(p.is_file()and p.resolve()==p and permitted(p),'source path')
        total+=1
        text=p.read_text('utf-8-sig')
        if 'registered'not in text:continue
        tree=ast.parse(text)
        for row,ns,leaf,defs in candidates(p,tree,aliases):
            require(re.fullmatch('[a-z0-9_]+[.]py',leaf)!=None,'source filename')
            chosen=VERSION/leaf
            declared=F/leaf
            if not chosen.is_file():chosen=declared
            for src in (chosen,declared):
                require(src.resolve()==src and permitted(src)and src.is_file(),'code path '+name(src))
                sources[name(src)]=digest(src)
            parts=bodies(chosen,set(defs.split()))
            other=bodies(declared,set(defs.split()))
            require(parts is not None,'missing definitions '+leaf)
            sites=name(p);sources[sites]=digest(p)
            calls.append(dict(caller=sites,line=row,bindings=ns,group=defs,actual=name(chosen),source=name(declared),
                        selected=parts,alternative=other,same=parts==other,in_order=sites in registered_files))
    def count(rows):
        return dict(calls=len(rows),sites=len({(c['caller'],c['line'])for c in rows}),programs=len({r['caller']for r in rows}),
            files=len({r['actual']for r in rows}),different_source=sorted({r['actual']for r in rows if sources[r['actual']]!=sources[r['source']]}),
            missing_order=sorted({r['actual']for r in rows if r['actual']not in registered_files}),
            missing_closure=sorted({r['actual']for r in rows if r['actual']not in baseline}),
            differing_definitions=[[v['actual'],v['group']]for v in rows if not v['same']])
    for key,h in sources.items():
        require(digest(D/key)==h and baseline.get(key,h)==h and registered_files.get(key,h)==h,'changed code '+key)
    return dict(script=digest(ENTRY),prior={name(p):h for p,h in PRIOR.items()},files=sources,scanned=total,calls=calls,
                statistics={'all':count(calls),'orders':count([v for v in calls if v['in_order']])},indirect=aliases,
                scope='Static direct calls, including both sides of branches. No dynamic execution claim. Global names and call-site ns are recorded; values at historical execution are not recovered. Fallback declarations are compared separately from actual paths. Does not cover other loaders.')
def main():
    require(not BASE.exists(),'already checked')
    rec=inventory()
    print(name(BASE),save(BASE/'inspection.json',rec),flush=True)
    for k,y in rec['statistics'].items():print(k,y['programs'],y['sites'],y['calls'],y['files'],len(y['missing_closure']),y['differing_definitions'])
if __name__=='__main__':main()
