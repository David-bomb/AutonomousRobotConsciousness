"""Matched remote wall swap: all public features of the readout stay exactly equal."""
from common import env,step,HERE,write,read,legal,MOVES
from graph import args,masses,signals
from features import public_features
from controller import Controller,probabilities
from dataclasses import replace
import numpy as np

def example(blocked):
    cells=[["#"]*17 for _ in range(15)]
    for x in range(3,14):cells[3][x]=cells[11][x]="."
    for y in range(3,12):cells[y][3]=cells[y][13]="."
    cells[1][8]=cells[3][8]="F";cells[2][8]="B";cells[12][8]="A";cells[11][6]=cells[11][10]="R"
    cells[6][blocked]="#";grid=["".join(r) for r in cells]
    row=dict(name="synthetic-remote-wall",fuel=19,health=14,grid=grid)
    e=env(row);old=step(e,0);return replace(e.view,memory=tuple(grid)),old

def main():
    ctrl=Controller();v1,p1=example(3);v2,p2=example(13)
    assert p1==p2 and v1.window==v2.window and v1.fuel_distance==v2.fuel_distance and v1.repair_distance==v2.repair_distance
    assert np.array_equal(public_features(v1,p1),public_features(v2,p2))
    results=[]
    for v,p in ((v1,p1),(v2,p2)):
        result={};pred=ctrl.forecast(v,p,("connected","disconnected","uniform"))
        for family,(prob,raw) in pred.items():
            score=prob[0,:,2]-.05*prob[0,:,0];a=max(legal(v),key=score.__getitem__)
            result[family]=dict(action=MOVES[a].name,probability_east=float(prob[0,1,2]),probability_west=float(prob[0,3,2]),
                                fuel_message=raw[0].tolist())
        results.append(result)
    assert results[0]["disconnected"]==results[1]["disconnected"]
    assert list(np.flatnonzero(results[0]["connected"]["fuel_message"]))==[1]
    assert list(np.flatnonzero(results[1]["connected"]["fuel_message"]))==[3]
    write(HERE/"causal-example.json",dict(board1=v1.memory,board2=v2.memory,previous=p1,distances=[v1.fuel_distance,v1.repair_distance],
          public_features_identical=True,predictions=results))
    print("Matched remote wall",[(r["connected"]["action"],r["disconnected"]["action"]) for r in results],flush=True)
if __name__=="__main__":main()
