"""Проверка условных курсов до предъявления этих задач агенту."""
import pickle
from extension import COURSES, configure_pools
from protocol import HERE, SEED, Schedule, digest, save


def check():
    reports={}
    original_pools,_=configure_pools()
    for name,kind in COURSES.items():
        pools,rows=configure_pools(name)
        s=kind(pools,SEED)
        control=Schedule(original_pools,SEED)
        common=0
        for i in range(500):
            key, label=s.next()
            base, old_label=control.next()
            if old_label not in kind.slots:
                assert base==key and label==old_label
                common+=1
            assert "train" in rows[key]["name"]
            s.observe_group(label,16,16)
        assert s.level==len(kind.levels)-1
        restored=pickle.loads(pickle.dumps(s))
        assert [restored.next() for _ in range(25)]==[s.next() for _ in range(25)]
        for _ in range(160):
            _,label=s.next()
            s.observe_group(label,0,16)
        assert s.level<len(kind.levels)-1
        reports[name]=dict(draws=500,matched_other_slots=common,last_level_after_zero=s.level,
                           sha256=digest(HERE/name/"train.json"),checkpoint_restores=True)
    save(HERE/"schedules-check.json",dict(courses=reports,implementation=digest(HERE/"extension.py")))
    print(reports,flush=True)


if __name__=="__main__":
    check()
