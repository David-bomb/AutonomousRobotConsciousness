"""Cross-check the certificate reader on sealed examples and the two histories from the written review."""
from pathlib import Path
import json
from check_worlds import forced_history,static,window
from reference86 import points

HERE=Path(__file__).resolve().parent
def main():
    read=json.loads
    checked=0
    for line in (HERE/"F86-M/exact-views.jsonl").read_bytes().splitlines():
        r=read(line); p=(1,1)
        v=dict(memory=r["memory"],window=window(r["memory"],p),position=p,dx=3,dy=0,
               last_move=1 if r["previous"] else None,moved=True if r["previous"] else None)
        for k,case in r["outcomes"].items():
            b=case["example"]
            sig,(d,m)=static(b,v,tuple(r["target"]))
            assert list(sig)==r["sensors"]
            assert k==("unreachable" if d is None else "at_address" if d==0 else str(m))
            checked+=1
    mirror=read((HERE/"F86-M/result.json").read_bytes())["corners"]["mirror"]
    histories=[]
    for r in mirror:
        b=[list(row.replace("F",".").replace("R",".").replace("B",".")) for row in r["board"]]
        b[3][5]="F"; b[2][5]="B"; board=tuple("".join(row) for row in b)
        views,status=forced_history(board,(1,2),100,100,[2])
        assert status=="RUNNING"
        histories.append(views)
    old=[v[0]["fuel_distance"] for v in histories]
    assert old==[7,9] and histories[0][1]==histories[1][1] and histories[0][1]["fuel_distance"]==8
    for a,b in zip(histories[0],histories[1]):
        assert all(a[k]==b[k] for k in a if k!="fuel_distance")
    result=dict(example_boards_checked=checked,previous_fuel_distance=old,current_fuel_distance=8,
                current_fields_equal=True,earlier_differing_fields=["fuel_distance"])
    with (HERE/"F86-M/history-check.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
