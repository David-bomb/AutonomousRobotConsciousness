"""Immutable receipts and training snapshots for a scratch E-0113 policy."""
import hashlib
import io
import os
import re
import sys
import zlib
from pathlib import Path
import scope113 as s
import corpus113 as data

SPLIT_SHA='24d5f1fc00f6dc9ea0a92331bbc07e64112ae16b49d4a88a35552f787bbc6b44'
CORE=('corpus113','navigator113','lessons113','grpo113','session113','train113')
CONTROL=('corpus113','navigator113','lessons113','session113','score113','grpo113')
OUTPUTS=('state.pt','weights.pt','waves.z','summary.json')
CATEGORIES=('net','adam','globals','schedule','counts','shuffle','actions')


def key(obj):
    return s.sha(s.pack(obj))


def naming(code):
    s.check(re.fullmatch('[a-z0-9][a-z0-9_-]{1,46}',code), 'invalid label')
    return code


def directory(code):
    return s.native(s.HERE/'runs'/naming(code))


def fence(run):
    """Complement the outer path barrier. Only this run can supply trainable tensors."""
    s.check(run.parent==s.HERE/'runs' and s.ROLE=='train','train location')
    permitted={data.SPLIT,run/'registration.json'}
    def access(event,args):
        if event not in ('open','os.listdir','os.scandir','os.rename','os.remove','os.mkdir','os.rmdir','os.truncate'):
            return
        write=(event not in ('open','os.listdir','os.scandir') or
               (event=='open' and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
        for x in args[:2] if event=='os.rename' else args[:1]:
            if not isinstance(x,(str,bytes)):
                continue
            path=Path(os.path.abspath(os.fsdecode(x)))
            if not path.is_relative_to(s.HERE):
                continue
            if path.is_relative_to(run/'blocks') or path.is_relative_to(run/'attempts'):
                continue
            if path==run/'complete.json' or (path.parent==run and re.fullmatch('[0-9a-f]{32}\\.part',path.name)):
                continue
            if event=='os.mkdir' and path==run:
                continue
            if not write and (path in permitted or path.parent==s.HERE and path.suffix=='.py'
                or event in ('os.listdir','os.scandir') and path==s.HERE
                or path.parent.name=='__pycache__' and path.suffix=='.pyc'):
                continue
            raise PermissionError(path)
    sys.addaudithook(access)


def verify_config(run,h):
    cfg=run/'registration.json'
    s.check(s.digest(cfg)==h and s.digest(data.SPLIT)==SPLIT_SHA, 'registration or split')
    plan=s.read(cfg)
    s.check(plan['id']==run.name and plan['split']==SPLIT_SHA and plan['train']==s.TRAIN_SHA
            and plan['inputs']==s.BASE_CODE and plan['dev']==s.DEV_SHA,'unexpected source')
    return plan


def tensors_digest(obj):
    import torch
    stream=hashlib.sha256()
    def piece(b):
        stream.update(len(b).to_bytes(8,'big'))
        stream.update(b)
    def visit(v):
        if torch.is_tensor(v):
            x=v.detach().cpu().contiguous()
            piece(s.pack(('tensor',str(x.dtype),list(x.shape))))
            piece(x.numpy().tobytes())
        elif isinstance(v,dict):
            piece(s.pack(('map',len(v))))
            for k in sorted(v,key=lambda x:(str(type(x)),x)):
                visit(k)
                visit(v[k])
        elif isinstance(v,(tuple,list)):
            piece(s.pack((type(v).__name__,len(v))))
            for item in v:
                visit(item)
        elif isinstance(v,(str,int,float,type(None),bool)):
            piece(s.pack((type(v).__name__,v)))
        else:
            raise TypeError(type(v))
    visit(obj)
    return stream.hexdigest()


def state_parts(state):
    s.check(set(state)==set(CATEGORIES),'training state components')
    return {k:tensors_digest(state[k]) for k in CATEGORIES}


def tensors_bytes(obj):
    import torch
    f=io.BytesIO()
    torch.save(obj,f)
    return f.getvalue()


def load_tensor(p,signature):
    import torch
    raw=s.native(p).read_bytes()
    s.check(s.sha(raw)==signature,'corrupt tensor file')
    return torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)


def stage(run,number):
    s.check(type(number) is int and number>0,'checkpoint index')
    return run/'blocks'/f'{number:04d}'


def tape_summary(waves):
    import grpo113 as g
    groups=[x for row in waves for x in row['groups']]
    flat=[r for gr in groups for r in gr['rides']]
    info=g.summary(flat)
    info.update(groups=len(groups),waves=len(waves),start=waves[0]['wave'],end=waves[-1]['wave'],
                maps=len({x['task']['source']for x in groups}),
                mixed=sum(0<sum(r['success'] for r in x['rides'])<len(x['rides'])for x in groups),
                no_finish=sum(not any(r['success']for r in x['rides']) for x in groups))
    for k in ('updates','informative','nonzero','used'):
        info[k]=sum(r['update'][k] for r in waves)
    info['modes']={k:g.summary([r for t in groups if t['task']['mode']==k for r in t['rides']])
                   for k in sorted({x['task']['mode'] for x in groups})}
    return info


def read_receipt(folder,reg,prior):
    receipt=folder/'receipt.json'
    s.check(s.native(folder)==folder and {p.name for p in folder.iterdir()}==
            set(OUTPUTS)|{'receipt.json','COMMIT'},'checkpoint incomplete')
    for p in folder.iterdir():
        s.check(s.native(p).is_file(), 'unexpected entry')
    h=s.digest(receipt)
    s.check((folder/'COMMIT').read_text('ascii')==h,'wrong generation')
    item=s.read(receipt)
    s.check(item['previous']==prior and item['registration']==reg and int(folder.name)==item['block']
            and set(item['files'])==set(OUTPUTS) and set(item['parts'])==set(CATEGORIES),'receipt')
    for k in OUTPUTS:
        s.check(s.digest(folder/k)==item['files'][k], 'component '+k)
    return h,item


def trace(folder,item,expected_start,allowed,width,number):
    import json
    waves=[json.loads(line) for line in zlib.decompress((folder/'waves.z').read_bytes()).splitlines()]
    summary=s.read(folder/'summary.json')
    s.check(summary==tape_summary(waves) and len(waves)==number and
            [w['wave']for w in waves]==list(range(expected_start,expected_start+number)),'summary or wave order')
    for w in waves:
        records=w['groups']
        s.check(len(records)==summary['groups']//number and all(
                r['task']['source'] in allowed and len(r['rides'])==width for r in records),
                'nontraining id')
        moves=[v for r in records for v in r['rides']]
        s.check(all(len(v['commands'])==v['steps']>0 and not set(v['commands'])-set('01234567')
                    and v['success']==(v['status']=='SUCCESS') for v in moves),'command tape')
        s.check(w['update']['transitions']==sum(v['steps']for v in moves),'command count')
    return summary


def save_generation(run,number,reg,prior,state,waves,initial):
    dest=stage(run,number)
    s.check(not os.path.lexists(dest), 'occupied generation')
    parts=state_parts(state)
    summary=tape_summary(waves)
    dest.mkdir(parents=True,exist_ok=False)
    files={'state.pt':s.put(dest/'state.pt',tensors_bytes(state)),
           'weights.pt':s.put(dest/'weights.pt',tensors_bytes(state['net'])),
           'waves.z':s.put(dest/'waves.z',zlib.compress(b''.join(s.pack(w)+b'\n'for w in waves),3)),
           'summary.json':s.put(dest/'summary.json',summary)}
    signature=dict(block=number,registration=reg,previous=prior,initial=initial,
                   counts=state['counts'],parts=parts,files=files)
    s.check(state_parts(load_tensor(dest/'state.pt',files['state.pt']))==parts
            and tensors_digest(load_tensor(dest/'weights.pt',files['weights.pt']))==parts['net'],
            'readback')
    s.check(zlib.decompress((dest/'waves.z').read_bytes())==b''.join(s.pack(w)+b'\n' for w in waves),
            'tape readback')
    h=s.put(dest/'receipt.json',signature)
    s.put(dest/'COMMIT',h.encode())
    s.check(read_receipt(dest,reg,prior)==(h,signature),'wrong publication')
    return h,summary


def inspect_chain(run,reg,limit=None,check_tapes=False):
    plan=verify_config(run,reg)
    cfg=plan['recipe']
    root=run/'blocks'
    folders=sorted(root.iterdir()) if root.is_dir() else []
    if limit is not None:
        s.check(0<limit<=len(folders),'missing checkpoint')
        folders=folders[:limit]
    prior=reg
    seen=[]
    totals=dict(waves=0,steps=0,updates=0,groups=0,rides=0)
    roster=set(s.read(data.SPLIT)['panels']['learn']) if check_tapes else None
    for i,dest in enumerate(folders,1):
        s.check(dest==stage(run,i) and i<=len(cfg['blocks']),'missing block')
        h,item=read_receipt(dest,reg,prior)
        stage_cfg=cfg['blocks'][i-1]
        if check_tapes:
            summary=trace(dest,item,totals['waves']+1,roster,cfg['width'],stage_cfg['waves'])
        else:
            summary=s.read(dest/'summary.json')
        s.check(summary['waves']==stage_cfg['waves'] and
                summary['groups']==cfg['groups']*summary['waves'] and
                summary['n']==cfg['width']*summary['groups'],'budget')
        if seen:
            s.check(item['initial']==seen[-1][1]['parts'],'incorrect state on entry')
        for k in totals:
            totals[k]+=summary['n' if k=='rides' else k]
        s.check(item['counts']==totals,'wrong cumulative budget')
        seen.append((h,item))
        prior=h
    return seen
