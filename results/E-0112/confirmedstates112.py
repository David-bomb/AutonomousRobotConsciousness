"""M-55/M-63. Bind a report to the only usable state before reading any metric.
Read-only. No optimizer installation, new trajectory, evaluation or publication.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import receipts112 as sealed,seedbudget112 as cost
import zlib,stat
ENTRY=Path(__file__)
FILES=['COMMIT','receipt.json','state.pt','tape.bin','extra.json']
REFS={
    "receipts112.py": "982489ed7865b2bd2767438bdefcd1a56d099a9344622e200b7f206bdb8fac8a",
    "bridge112.py": "93ba49d3da6ff1af63f9d619e8b2afeab8e43c5e53bed7a299b858fe585dccea",
    "engine112.py": "4a36189ec62609a96b2d1cc35c0185f43c247592cc7d04858176d95eadaf36fe",
    "scope112.py": "d3391329a1dc6ae68f3db418892985e83c0a7d586c1b701c2c43f59808ea4dcc",
    "cutlist112.py": "a16ec78a9a6b731531bd0e66a02d613fe20698ca76b20bcc5223c9523eae8b04",
    "proofsources112.py": "44b735614ed3e9cd1fd6fdc72dc95cacd5883efe7a80241e69bc1e5402bbda90",
    "seedbudget112.py": "437a50fdb1e10ef9c47cf89e549c3f7edc6bc80ac159911079bf96f08bd15400",
    "earlyclocks112.py": "397d11a1355106a66ddab409cdfe0ebf9ee5456a7ee4c3892976cbb37eab0633",
    "anchorstep112.py": "e1371a23f46bce478295c2e234a24714045212d479194236b95964b419c5420f",
    "reissue112.py": "18112cf40375659e7ae494a481ca5cd204680b3f1d05bef2f2cf24a86882f093",
    "spread112.py": "fcd9cbfbda7cbaad788bc438e5dfe8baf465bbce5444e0784080ed1097e005d9",
    "pinnedpicks112.py": "e9b83d48e72d7bbbf27474e408938d443cc456c72c33bd620362478b4a1dc4d1",
    "picks112.py": "bbb587f8d93c323df5eae5983127221b2c1e19689cb1f46689d5defd4ed0ab29",
    "checks/dispersion/fcd9cbfbda/local/registration.json": "50816f7101afa59e15ca2efa2bb694167b4196af6fcdecd4a6541f3d9a5d5ed9",
    "checks/dispersion/fcd9cbfbda/local/frozen.json": "8672cbb205e590c883dc4b86b028a2887db62af84712161ae49498a339d92b6e",
    "checks/selected-definitions/bbb587f8d9/inspection.json": "19dfbdabdbbd5b68cee9c99263bf96d98e928e9fa69b0ac16f85dea031d382f0"
}
LOCAL=cost.ROOT
TAG='M1-1024'
def canonical(p):
    require(p.is_relative_to(X) and '..'not in p.parts and permitted(p)and not cutlist112.forbidden(p),'unauthorized')
    for d in [p,*p.parents]:
        if d==X.parent:break
        info=d.lstat()
        require(not stat.S_ISLNK(info.st_mode)and not getattr(info,'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT,'alias')
    require(p.resolve(strict=True)==p,'noncanonical path')
    return p
def file(p):
    canonical(p)
    require(p.is_file(),'expected a file')
    return digest(p)
def fixed():
    require(pin.verify()==PRE and all(file(X/n)==h for n,h in REFS.items()),'unregistered reader')
    return dict(pre=PRE,refs=REFS,driver=file(ENTRY))
def snapshot(root):
    inventory={'contract.json':file(root/'contract.json')}
    for gen in sorted(root.glob('gen-*')):
        require(canonical(gen).is_dir(),'generation path')
        inventory[gen.name]={p.name:file(p)for p in sorted(gen.iterdir())if p.name in FILES}
    return inventory
def read_at(root,want,*,registration,branch,parent,budget):
    canonical(root)
    before=snapshot(root)
    c=read(root/'contract.json')
    # Count valid candidates before checking the external acknowledgement.
    # An external key is not a tie-breaker, even for byte-identical copies.
    good,refused=sealed.candidates(root,c)
    require(len(good)==1,'need one usable state, got '+str(len(good)))
    (m,st,raw,extra),gen=good[0]
    require(root.name==c['branch']==branch and c['parent']==parent and c['budget']==budget and
            c['registration']==registration and sealed.receipt(m)==want,'external proof mismatch')
    require(before==snapshot(root)and before[gen.name]=={'COMMIT':sha(sha(pack(m)).encode('ascii')),
            'receipt.json':sha(pack(m)),'state.pt':m['state'],'tape.bin':m['tape'],'extra.json':m['extra']},
            'files changed or not canonical')
    tape=zlib.decompress(raw)if c.get('codec')=='zlib'else raw
    claim=dict(folder=name(gen),contract=before['contract.json'],files=before[gen.name],refused=refused,
               key=m['semantic'],weights=m['weights'],parts=m['parts'],parent=parent,budget=budget)
    return claim,(m,st,tape,extra),gen
def participant(root,arm,n):
    require(root==LOCAL or (root.is_relative_to(X/'checks/confirmed-controls')and root.name=='local'),'control path')
    require(arm in ('archive','rebuilt')and n in [95002,*range(96001,96021)],'unregistered seed')
    folder=root/arm/str(n)
    reg=file(root/'registration.json');frozen=file(root/'frozen.json')
    require(reg==REFS[name(LOCAL/'registration.json').split('E-0112/')[1]]and
            frozen==REFS[name(LOCAL/'frozen.json').split('E-0112/')[1]],'presentation changed')
    publication=read(root/'frozen.json')
    require(publication['master']==reg and file(folder/'frozen.json')==publication['proof'][arm+'/'+str(n)],'unapproved subject')
    sign=read(folder/'frozen.json');expected=sign['proof'];actor=read(root/'registration.json')['spec']['actor'][arm]
    require(sign['master']==reg and sign['registration']==file(folder/'registration.json')and
            read(folder/'registration.json')['spec']==dict(master=reg,parent=actor['semantic'],seed=n,kind=arm)and
            file(folder/'receipt.json')==sha(pack(expected)),'subject')
    entry=read_at(folder/'independent'/TAG,expected,registration=sign['registration'],branch=TAG,
                  parent=actor['semantic'],budget=1024)
    m=entry[1][0];c=m['identity']
    require(c['unit']=='groups'and c['codec']=='zlib'and c['config']['budget']==1024 and c['width']==4 and
            c['config']['seed']==c['seed']==n and c['config']['initial']==actor['weights'] and
            c['options']['parameter_mask']==[623] and m['end']==sign['end'],'local assignment')
    return entry
def paired(base,arm,tag,*,parent,budget):
    require(arm in ('A','B') and Path(tag).name==tag and tag not in ('.','..'),'side')
    path=base/'sync'/arm/(tag+'.json')
    address=file(path)
    entry=read_at(base/arm/tag,read(path),registration=file(base/'registration.json'),branch=tag,parent=parent,budget=budget)
    require(file(path)==address,'sync changed')
    return entry
