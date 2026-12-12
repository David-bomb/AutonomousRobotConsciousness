"""Из записанных лент раздельно проверить одиночные и двойные обязательные сервисы этапа 5."""
from collections import Counter
from pathlib import Path
from protocol import course, digest, read, HERE

OUT=HERE/"service-transfer-skills"


def main():
    labels={x["name"]:x["required"] for x in course.bank("stage") if x["stage"]==5}
    assert Counter(labels.values())=={"F":5,"R":5,"FR":5,"RF":5}
    study=read(OUT/"result.json")
    assert study["registration"]==digest(OUT/"registration.json")
    results={}
    for k,path in read(OUT/"registration.json")["sources"].items():
        f=HERE/path/"stage/rides.json"
        assert digest(f)==study["results"][k]["stage"]
        records=[item for item in read(f) if item["stage"]==5]
        assert len(records)==len(labels) and set(labels)=={q["name"] for q in records}
        scores={}
        for required in ("F","R","FR","RF"):
            t=[q for q in records if labels[q["name"]]==required]
            scores[required]=dict(maps=len(t),winners=[q["name"]for q in t if q["success"]],
                                  starts_service=sum(q["services"].startswith(required[0]) for q in t),
                                  follows_order=sum(q["services"].startswith(required) for q in t))
        assert sum(len(v["winners"])for v in scores.values())==study["results"][k]["groups"]["5"]["success"]
        results[k]=scores
    course.register(OUT/"stage5-split.json",dict(code=digest(Path(__file__)),study=digest(OUT/"result.json"),
                     labels=labels,results=results))
    print(len(results),[(k,p,v["winners"])for k,s in results.items()for p,v in s.items() if v["winners"]])


if __name__=="__main__":main()
