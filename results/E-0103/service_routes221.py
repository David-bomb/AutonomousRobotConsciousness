"""Схема четырёх траекторий на dev до и после переноса. Только сохранённые поездки."""
from collections import Counter
import html
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from protocol import DEV, HERE, digest, read
from policy_impl import MOVES

OUT=HERE/"service-followup/goal221"
FIRST=HERE/"runs/grpo-g4-turntune48-eachnativefull-16-s95002-elite-transfer/1024"
SECOND=HERE/"axisstart49/east128/0"
NAMES=("caverns-006","terraces-001","estuaries-001","rings-006")
TITLES=("Новая победа","Новая победа","Потерянная победа","Цикл до лимита")
HINTS=("Финиш за 45 ходов при минимуме 44.",
       "127 ходов по кратчайшему пути.",
       "Сеть прошла через заправку и пропустила мастерскую.",
       "После хода 74 повторяются 42 команды.")
DIRECTIONS=("Север","Восток","Юг","Запад","Северо-восток","Юго-восток","Юго-запад","Северо-запад")
STATUS=dict(EMPTY="Нет топлива",BROKEN="Поломка",SUCCESS="Финиш",LIMIT="Лимит")
W=1552
H=1340
BG="#f1f5f7"
TEXT="#132c40"
SUB="#43586b"
OLD="#4665ad"
NEW="#008375"
RED="#b44b36"
WALL="#dbe4e9"
INK="#18354b"
FUEL="#cf7604"
SHOP="#8649a7"


def position(grid,symbol):
    loc,=[(x,y)for y,line in enumerate(grid)for x,c in enumerate(line)if c==symbol]
    return loc


def trace(grid,record):
    assert record["bumps"]==0 and record["steps"]==len(record["commands"])
    pts=[position(grid,"A")]
    for cmd in record["commands"]:
        dx,dy=MOVES[int(cmd)].value
        i,j=pts[-1]
        x,y=i+dx,j+dy
        assert 0<=x<len(grid[0]) and 0<=y<len(grid) and grid[y][x]!="#"
        pts.append((x,y))
    assert (pts[-1]==position(grid,"B"))==bool(record["success"])
    marks=Counter(grid[y][x]for x,y in pts[1:])
    assert marks["F"]==record["refuels"]and marks["R"]==record["repairs"]
    return pts


def dataset():
    assert digest(DEV)==read(OUT/"east128.json")["bank"]
    grids={v["name"][8:]:v["grid"]for v in map(json.loads,DEV.read_bytes().splitlines())if v["name"][8:] in NAMES}
    tapes=[]
    for root in (FIRST,SECOND):
        assert read(root/"dev-native-cpu-replay.json")["tape"]==digest(root/"dev/rides.json")
        tapes.append({t["name"][8:]:t for t in read(root/"dev/rides.json")})
    data={}
    for name in NAMES:
        grid=grids[name]
        pair=[d[name]for d in tapes]
        pts=[trace(grid,t)for t in pair]
        if name=="rings-006":
            cmd=pair[1]["commands"]
            assert cmd[74:-42]==cmd[116:]and pts[1][74:-42]==pts[1][116:]
            assert not any(cmd[74:-j]==cmd[74+j:]for j in range(1,42))
            assert cmd[73]!=cmd[115]
        data[name]=dict(grid=grid,pair=pair,pts=pts)
    return data


def num(v):
    return str(round(v,2))


def make(data):
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="heading desc">',
        '<title id="heading">E-0103. Как первый ход изменил результат на dev с 49 до 50</title>',
        '<desc id="desc">Сравнение траекторий фаз 176 и 221 на двух новых победах, одной потерянной карте и одном цикле. Реконструкция по зафиксированным командам.</desc>',
        '<style>text{font-family:Arial,"Segoe UI",sans-serif} .mono{font-family:Consolas,"Courier New",monospace}</style>']
    def elem(t):svg.append(t)
    def rect(x,y,w,h,fill,rad=0):
        elem(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{rad}" fill="{fill}"/>')
    def label(x,y,t,size=18,color=TEXT,weight=400,anchor="start",mono=False):
        elem(f'<text x="{num(x)}" y="{num(y)}" text-anchor="{anchor}" font-size="{size}" class="{"mono"if mono else "txt"}" font-weight="{weight}" fill="{color}">{html.escape(t)}</text>')
    def path(d,stroke,width,fill="none"):
        elem(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{num(width)}" stroke-linecap="round" stroke-linejoin="round"/>')
    def mark(x,y,s,r):
        elem(f'<g transform="translate({num(x)} {num(y)}) scale({num(r)})">')
        if s=="A":
            elem(f'<circle r=".94" fill="white" stroke="{INK}" stroke-width=".34"/><circle r=".35" fill="{INK}"/>')
        if s=="B":path("M0 -1.32L1.32 0L0 1.32L-1.32 0Z","white",.22,INK)
        if s=="F":path("M-1 -1H1V1H-1Z","white",.19,FUEL)
        if s=="R":path("M-.42 -1.13H.42V-.42H1.13V.42H.42V1.13H-.42V.42H-1.13V-.42H-.42Z","white",.15,SHOP)
        if s=="X":
            path("M-.79 -.79L.79 .79M-.79 .79L.79 -.79","white",.83)
            path("M-.79 -.79L.79 .79M-.79 .79L.79 -.79",RED,.48)
        elem('</g>')
    def cellmap(data,k,cx,cy,maxw,maxh):
        grid=data["grid"]
        nx,ny=len(grid[0]),len(grid)
        a=min(maxw/nx,maxh/ny)
        ox=cx-a*nx/2
        oy=cy-a*ny/2
        rect(ox-1,oy-1,a*nx+2,a*ny+2,WALL,3)
        xy=lambda i,j:(ox+(i+.5)*a,oy+(j+.5)*a)
        def fmt(i,j):return " ".join(num(p)for p in xy(i,j))
        d=[]
        for j,line in enumerate(grid):
            for i,c in enumerate(line):
                if c!="#":d.append(f'M{num(ox+i*a)} {num(oy+j*a)}h{num(a)}v{num(a)}h-{num(a)}z')
        path("".join(d),"#ffffff",.33,"#ffffff")
        pts=data["pts"][k]
        route=pts if len(pts)<200 else pts[:117]+pts[-31:]
        if len(pts)>=200:assert pts[116]==pts[-31]
        d="M"+"L".join(fmt(i,j)for i,j in route)
        path(d,[OLD,NEW][k],min(a*.38,5.1))
        for j,ln in enumerate(grid):
            for i,c in enumerate(ln):
                if c in "ABFR":mark(*xy(i,j),c,min(a*.40,6.6))
        if not data["pair"][k]["success"]:mark(*xy(*pts[-1]),"X",min(a*.61,8))
    def caption(x,y,w,t,k):
        color=[OLD,NEW][k]
        rect(x,y-15,17,5,color,2)
        label(x+26,y-6,["176","221"][k],17,color,700)
        num_steps=t["steps"]
        label(x+68,y-6,DIRECTIONS[int(t["commands"][0])]+" · "+str(num_steps),17,TEXT,600)
        label(x+w,y-6,STATUS[t["status"]],17,NEW if t["success"]else RED,600,"end")
    rect(0,0,W,H,BG)
    label(45,43,"E-0103    /    DEV E-0018    /    ФАЗЫ 176 И 221",17,SUB,700)
    label(45,95,"Как первый ход изменил счёт с 49 до 50",40,TEXT,700)
    label(45,132,"Две новые победы, одна потеря и один длинный цикл. На 90 из 100 карт совпали все команды.",21,SUB)
    for x,s,title in ((55,"A","Старт"),(190,"B","Финиш"),(340,"F","Заправка"),(515,"R","Мастерская"),(720,"X","Остановка")):
        mark(x,174,s,7)
        label(x+19,180,title,17,SUB)
    for x,color,name in ((980,OLD,"176  ·  контроль"),(1230,NEW,"221  ·  east128")):
        path(f"M{x} 174h31",color,5)
        label(x+42,180,name,18,color,700)
    for i,name in enumerate(NAMES):
        x=40+(i%2)*748
        y=207+(i//2)*587
        w=724
        height=565 if i<2 else 465
        rect(x,y,w,height,"white",18)
        t=data[name]
        label(x+25,y+42,name,25,TEXT,700,mono=True)
        label(x+w-25,y+41,TITLES[i],19,NEW if i<2 else RED,700,"end")
        label(x+25,y+75,HINTS[i],18,SUB)
        if i==1:
            for k,ride in enumerate(t["pair"]):
                caption(x+92,y+121+k*230,w-184,ride,k)
                cellmap(t,k,x+w/2,y+224+k*230,531,190)
        else:
            for k,ride in enumerate(t["pair"]):
                base=x+25+k*349
                caption(base,y+123,324,ride,k)
                cy=y+135+(height-161)/2
                cellmap(t,k,base+162,cy,322,height-161)
    label(43,1292,"Над картой указаны фаза, первый ход, число команд и исход. Масштаб одинаков внутри каждой пары.",17,SUB)
    label(43,1320,"Карты восстановлены для разбора поездок. Во время движения сеть видела только своё наблюдение и накопленную память.",17,SUB)
    elem('</svg>')
    return "\n".join(svg)+"\n"


def main():
    data=dataset()
    doc=make(data)
    ET.fromstring(doc)
    dest=OUT/"routes.svg"
    if sys.argv[1:]==["--verify"]:
        assert dest.read_text(encoding="utf-8")==doc
    else:
        assert sys.argv[1:]==[]
        dest.write_text(doc,encoding="utf-8",newline="\n")
    print(dest,len(doc),digest(dest))


if __name__=="__main__":
    main()
