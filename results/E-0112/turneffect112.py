"""H-16. Count label changes on unrotated T46 train examples before interpreting the eight copies."""
from scope112 import *
import cutlist112
import zlib,struct
from collections import Counter
ENTRY=Path(__file__);BASE=X/'checks/start-labels'/digest(ENTRY)[:10]
OLD=X/'checks/turn-start/d305baf3ae';NEW=X/'new-start46'
ACT=X/'checks/start-owner/2e0f37f9e0';PAIR=X/'checks/stage-data/2d554e00ad/T46'
def main():
    src=[OLD/'verified.json',OLD/'data.z',ENTRY,ACT/'live/verified.json',ACT/'control/verified.json',PAIR/'verified.json',PAIR/'pair.json']
    for side in 'AB':src.extend([NEW/side/'data.z',NEW/side/'done.json'])
    require(read(src[0])['data']==digest(src[1]) and
            digest(NEW/'A/data.z')==digest(NEW/'B/data.z') and
            all(read(NEW/s/'done.json')['encoded']==digest(NEW/s/'data.z')for s in 'AB'),'tapes')
    experiment=read(PAIR/'verified.json');z=experiment['details']
    require(digest(PAIR/'pair.json')==experiment['paired']and z['teacher']==read(ACT/'control/verified.json')['actors'][0] and
        [z['current'],z['features']]==read(ACT/'live/verified.json')['actors'],'actors')
    left,right=[json.loads(zlib.decompress(file.read_bytes()))for file in (OLD/'data.z',NEW/'A/data.z')]
    require(left['maps']==right['maps']and len(left['maps'])==8 and all(sorted(p)==list(range(8))for p in left['maps']),'rotations')
    l,r=left['tapes'],right['tapes']
    require(list(l)==list(r) and len(l)==960,'native')
    counts=Counter();detail={}
    for key in l:
        x,y=l[key],r[key]
        require(x['moved']==y['moved']and len(x['rides'])==len(y['rides'])==8,'starts')
        a=Counter();moves=[]
        for j,(u,v)in enumerate(zip(x['rides'],y['rides'])):
            require(u['name']==v['name']and u['geometry']==v['geometry']and u['commands'][0]==v['commands'][0]==str(j),'choice')
            different=struct.pack('f',u['actual_return'])!=struct.pack('f',v['actual_return'])
            won=u['success']!=v['success']
            a.update(actions=1,changed=int(different),wins_before=u['success'],wins_after=v['success'],
                     flips=int(won),added=int(won and v['success']),removed=int(won and u['success']),
                     gain_on_old_win=int(u['success'] and v['success'] and v['actual_return']>u['actual_return']),
                     loss_on_old_win=int(u['success'] and v['success'] and v['actual_return']<u['actual_return']))
            if different:moves.append([j,u['actual_return'],v['actual_return']])
        a.update(changed_row=int(bool(moves)),changed_winners=int(bool(a['flips'])),greedy_changed=int(x['greedy']!=y['greedy']))
        n=x['rides'][0]['name'];require(n not in detail,'duplicate')
        detail[n]=dict(counts=a,labels=moves)
        counts.update(a)
    for k,j in (('changed','changed'),('rows','changed_row'),('different_winner','flips')):
        require(z[k]==8*counts[j],'orientation count '+k)
    pair=read(PAIR/'pair.json')['fixed_to_own']
    dev=[v for v in pair['maps']if v['first'] is not None]
    result=dict(source={name(p):digest(p) for p in src},counts=counts,maps=save(BASE/'by-map.json',detail),
                changed_dev=dev,orientations=8,protocol='R45 inputs held fixed with the same 16 units, only R44 returns changed.')
    print(name(BASE),save(BASE/'verified.json',result),counts,[(v['id'],v['first']) for v in dev])
if __name__=='__main__':main()
