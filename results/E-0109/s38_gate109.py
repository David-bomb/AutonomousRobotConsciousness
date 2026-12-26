from inventory109 import *
def prove(arm):
    p=K/"side"/arm
    side=read(p/"result.json")
    second=read(K/"second"/arm/"result.json")
    status=read(p/"registration.json")
    h=K/"side/hist"
    original=read(h/"result.json")
    check(status["pool"]==read(NATIVE/arm/"result.json")["pool"] and status["second"]==digest(K/"second"/arm/"result.json"),"Rerouting")
    check(side["registration"]==digest(p/"registration.json") and original["exact"],"Bank")
    subjects={t["task"]:t for t in side["parents"]}
    prior={t["task"]:t for t in original["parents"]}
    shared=sorted(set(subjects)&set(prior))
    old=read(I/"next.json")["inputs"][S.name]["exposure"]
    same_move=[]
    opposite=[]
    diffstep=[]
    for t in shared:
        a,b=[read(filesame(q/"tasks"/(t+".json"),r["cases"][t]))for q,r in ((h,original),(p,side))]
        if a["step"]!=b["step"] or a["original"]["commands"][:a["step"]]!=b["original"]["commands"][:b["step"]]:diffstep.append(t)
        elif a["winner"]==b["winner"]:same_move.append(t)
        else:opposite.append(t)
    info=dict(arm=arm,plan=digest(p/"registration.json"),available=read(NATIVE/arm/"result.json")["available"],
       verified_geometry=side["stats"]["maps"],unknown_geometry=side["withheld"],eligible=side["eligible_fixed_pilot"],stats=side["stats"],
       original_maps=len(prior),new_maps=len(subjects),shared=shared,gained=sorted(set(subjects)-set(prior)),lost=sorted(set(prior)-set(subjects)),
       old24=sorted(set(old)&set(subjects)),linked=side["links"],lost_unverified=sorted(set(prior)&set(side["withheld"])),
       same_move=same_move,changed_move=opposite,changed_prefix=diffstep,
       changed_columns=sorted(k for k in side["columns"] if side["columns"][k]!=original["columns"][k]),
       second=second["counts"],first_teacher=digest(path("S37")) if arm=="hist" else digest(K/"frozen"/("S37-"+arm)/"128/weights.pt"),
       reference=digest(h/"result.json"),input=digest(p/"result.json"))
    if arm!="hist":
        check(info["first_teacher"]==read(BR/("S37-"+arm)/"closed.json")["points"]["128"]["weights"],"Parent")
        check(info["changed_columns"] and info["first_teacher"]!=digest(path("S37")),"Unchanged")
    check(len(side["parents"])==len(subjects) and side["stats"]["helpful"] and side["stats"]["protective"] and
       not second["fail"] and second["counts"]["old"] and second["counts"]["new"],"Support")
    print(arm,side["stats"],"common",len(shared),"old24",len(info["old24"]),"linked",len(info["linked"]),"gate",info["eligible"],flush=True)
    bind(K/"preflight"/(arm+".json"),info)
if __name__=="__main__":
    for arm in sys.argv[1:]:prove(arm)
