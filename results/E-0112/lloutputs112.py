"""M-61. Supplement for restoring a complete, registered single LLDS block.
Use the caller's pinned list of permitted opened files. Peer state is never loaded.
"""
from scope112 import *
import cutlist112,llproof112 as guard,issued112 as owner
from unittest.mock import patch
ENTRY=Path(__file__)
def reports(root,side,registration,m,opened):
    require(side in ('A','B') and m['identity']['registration']==registration and
          m['identity']['branch']==guard.worker.TAG,'restore identity')
    require(isinstance(opened,list) and sorted(set(opened))==opened and all(
        name(D/v)==v and '..'not in (D/v).parts and permitted(D/v) and not cutlist112.forbidden(D/v)
        for v in opened),'noncanonical inputs')
    key=guard.worker.KEY;tag=guard.worker.TAG
    peer='B'if side=='A'else'A'
    here=root/side;mine=root/'sync'/side/(tag+'.json');other=root/'sync'/peer/(tag+'.json')
    require(name(other)in opened and name(mine)not in opened,'peer context')
    end=m['end'];syn=guard.archive.receipt(m)
    result=[dict(stage=tag,key=m['semantic'],commands=end['commands'],updates=end['updates'],groups=end['groups'])]
    return dict(local=(mine,syn),peer=(other,syn),report=(here/'reports'/(key+'.json'),result),
            reads=(here/'reads'/(key+'.json'),opened),
            done=(here/'done.json',dict(registration=registration,outputs={key:result},commands=end['commands'],updates=end['updates'])))
def check(expected,must=()):
    for kind,(path,data) in expected.items():
        found=owner.present(path)
        require(found or kind not in must,'missing LLDS '+kind)
        if found:require(path.read_bytes()==pack(data),'foreign LLDS '+kind)
def resume(root,side,registration,opened,hash_of_opened):
    require(sha(pack(opened))==hash_of_opened,'input inventory changed')
    record=json.loads(pack(opened))
    stream=guard.runner
    confirm=guard.confirmed;apply=stream.install;peer=stream.wait_peer
    expected={};order=[]
    def validate(folder,t,output):
        require(not order and folder==root/side/guard.worker.TAG,'unexpected recovery')
        events=confirm(folder,t,output)
        expected.update(reports(root,side,registration,output[0],record))
        check(expected)
        order.append('validated')
        return events
    def sync(where,actor,tag,entry):
        require(order==['validated'] and (where,actor,tag)==(root,side,guard.worker.TAG)
            and expected['local'][1]==entry,'unexpected sync')
        check(expected)
        peer(where,actor,tag,entry)
        check(expected,('local','peer'))
        order.append('paired')
    def transfer(l,q,state):
        require(order==['validated','paired'],'out of order')
        check(expected,('local','peer'))
        require({k:guard.archive.fingerprint(v) for k,v in state.items()}==expected['local'][1]['parts'],'state changed')
        order.append('applied')
        return apply(l,q,state)
    with patch.object(guard,'confirmed',validate),patch.multiple(stream,wait_peer=sync,install=transfer):
        out=guard.work(root,side,registration,restore=True)
    require(order==['validated','paired','applied'],'partial restore')
    check(expected,expected)
    return out
