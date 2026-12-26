"""Static L-01 scope of the registered functions extracted for the audit. No evaluation of panels or legacy main programs."""
from scope112 import *
import collections,difflib,ast
OLD=e(110)/'archive-v1/registered'
LIVE=X/'checks/packing/5364e2c936/verified.json'
OUT=X/'checks/revision-scope'/digest(Path(__file__))[:10]
# Selection points of byte-different sources only. Require every name in both revisions.
USES={
 'online112':{'night':'collect','pooled_groups':'partition fit_pooled','service_window_training':'limit'},
 'stream112':{'night':'training_temperature'},
 'shape112':{'service_wake48':'candidates set_weights'},
 'teach112':{'service_detour48':'gap','service_skillorder48':'params predict loss order'},
 'numerics112':{'service_turntune48':'predict loss write','service_radial47':'score'},
 'turnfit112':{'service_head_training':'limited fresh','service_start_units':'fresh','service_turn_start_train':'sample'},
 'latefit112':{'diagonal_projection':'extract objective','service_window_training':'draw','service_window_returns':'objective target'},
 'offline112':{'elite_initializer':'draw objective'},
 'latebase112':{'service_head_training':'limited'}}
def signature(node):
    # Canonical syntax retains literal types, call order, formal arguments, slices, defaults and decorators.
    return sha(ast.dump(node,include_attributes=False).encode())
def category(stem,fn):
    if stem=='pooled_groups':return 'optimizer: executed old/new, width=4'
    if stem=='night':
        return {'save_state':'adds metadata to legacy snapshot','check_config':'missing budget fallback','run_locked':'legacy resume and reporting'}[fn]
    if stem=='own_grpo_transfer':return 'postpone publication until outcomes'
    if fn=='main':return 'legacy orchestration and nominations'
    if fn in ('train','point','prepare','evaluate'):return 'summary reuse or validation of preparation'
    if fn=='online':return 'donor identity, restore and validation'
    if fn=='service':return 'legacy external validation handling'
    raise ValueError((stem,fn))
def inspect():
    pack_report=read(LIVE);ref=pack_report['versions']
    require(ref['observed']==57 and digest(LIVE.parent/'registration.json')==pack_report['registration'],'versions')
    adopters=collections.defaultdict(list);spots={}
    for origin,program in USES.items():
        p=X/(origin+'.py');text=p.read_text('utf-8-sig')
        spots[origin]=digest(p)
        for k,decl in program.items():
            require(k in text,'source binding '+k)
            for n in decl.split():
                require(n in text,'function binding')
                adopters[k+'.py',n].append(origin)
    changes=collections.Counter();proof={};executed=set();direct=[];legacy=[]
    for p in sorted(X.glob('*112.py')):
        body=ast.parse(p.read_text('utf-8-sig'))
        for x in ast.walk(body):
            if isinstance(x,(ast.Import,ast.ImportFrom)):
                mods=[x.module]if isinstance(x,ast.ImportFrom)else [a.name for a in x.names]
                direct.extend([p.name,n]for n in mods if n and n+'.py'in ref['versions'])
            if isinstance(x,ast.Call)and ast.unparse(x.func).split('.')[-1]in ('registered','extract')and len(x.args)>=3:
                s=x.args[0]
                if isinstance(s,ast.Constant) and s.value in ref['versions']:
                    require(isinstance(x.args[1],ast.Constant)and isinstance(x.args[1].value,str),'static extract')
                    for n in x.args[1].value.split():
                        require(p.stem in adopters[s.value,n],'unaccounted static use')
    require(not direct,'direct import')
    for file,spec in ref['versions'].items():
        a,b=[root/file for root in (OLD,F)]
        require((digest(a),digest(b))==(spec['old'],spec['new']),'changed bytes')
        parts=[];tops=[];seen={}
        for path in (a,b):
            nodes=ast.parse(path.read_text('utf-8-sig')).body
            parts.append({x.name:x for x in nodes if isinstance(x,(ast.FunctionDef,ast.ClassDef))})
            tops.append([ast.unparse(x)for x in nodes if not isinstance(x,(ast.FunctionDef,ast.ClassDef))])
        top_changes=list(difflib.unified_diff(*tops,n=0))
        require(not top_changes or file=='night.py','check top-level dependencies')
        for n in sorted(set.union(*(set(t)for t in parts))):
            old,now=[part.get(n)for part in parts]
            if old and now and not adopters.get((file,n))and signature(old)==signature(now):continue
            row=dict(used=adopters.get((file,n),[]),old=old is not None and signature(old),new=now is not None and signature(now))
            if row['used']:
                require(old and now,'missing used function')
                executed.add((file,n))
            if old and now and row['old']==row['new']:reason='same selected syntax'
            elif old and now:
                reason=category(Path(file).stem,n)
                row['edits']=list(difflib.unified_diff(ast.unparse(old).splitlines(),ast.unparse(now).splitlines(),n=0))
                if row['used']:legacy.append([file,n])
            else:reason='new helper'if now else 'removed helper'
            row['kind']=reason;changes[reason]+=1;seen[n]=row
        proof[file]=dict(edits=seen,global_diff=top_changes,original=digest(a),current=digest(b))
    require(executed==set(adopters) and legacy==[['pooled_groups.py','fit_pooled']],'manual list differs')
    q=pack_report['comparison'];require(q['commands']==1075 and q['updates']==34,'fit control')
    res=dict(fingerprints=save(OUT/'changes.json',proof),selection=spots,selected=len(executed),active_differences=legacy,
        counts=changes,unconditional_import=direct,versions=digest(LIVE),run=q,
        limitations='Declared extraction points plus direct imports in E-0112 files. No equality claim about automatic nomination, restored selections, external evaluations or historical main functions.',
        validator=digest(Path(__file__)))
    save(OUT/'verified.json',res)
    print(name(OUT),len(proof),len(executed),dict(changes))
if __name__=='__main__':inspect()
