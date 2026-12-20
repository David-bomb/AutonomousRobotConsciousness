"""M-47. Independent readback requires the same strict profile even with no training."""
from scope112 import *
import cutlist112
import prefixinputs112 as source
def verify():
    require(digest(source.ENTRY)=='36ef686028dd935b906f60e0a1f1e0633618f395da4b482504ff5ab1f5a7b297','snapshot procedure')
    track=source.track
    proof=source.OUT/'verified.json';plan=track.BASE/'registration.json';initial=digest(proof)
    require(initial=='2221b559342a8484a53980e3fc63b458086ee9cadab43f874444e09742a2faea' and
        digest(plan)==read(proof)['plan'] and read(source.OUT/'registration.json')==source.preflight(),'snapshot input')
    expected=read(plan)['spec']['cuda']
    before=track.j.profile(track.j.torch)
    mismatch={k:[before[k],v] for k,v in expected.items() if before[k]!=v}
    if mismatch:
        try:track.master()
        except ValueError as ex:require(str(ex)=='design','unrelated')
        else:raise ValueError('weak profile accepted')
    track.j.setup()
    require(track.j.profile(track.j.torch)==expected and track.master()==digest(plan),'profile')
    source.main('verify')
    require(initial==digest(proof),'changed snapshot')
    evidence=dict(proof=initial,driver=digest(Path(__file__)),strict=expected,defaults=mismatch,checked=digest(plan),
        note='In a new process verify only after the same strict setup as snapshot and run. The profile guard was retained.')
    path=source.OUT/('reopened-'+sha(pack(evidence))[:12]+'.json')
    print(name(path),save(path,evidence),flush=True)
if __name__=='__main__':verify()
