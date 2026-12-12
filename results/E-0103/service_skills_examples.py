"""Схема шести учебных карт по маршрутам проверки геометрии."""
from collections import Counter
from xml.sax.saxutils import escape
from service_skills_maps import MOVES, OUT, bfs, graph, path, read

CASES=(("through",2,4,"Сквозной объезд"),("return",2,12,"Возврат из тупика"),
       ("skip",2,3,"Проезд без заезда"),("both-through",2,5,"Ремонт, затем заправка"),
       ("both-return",2,2,"Два боковых заезда"),("both-return",4,47,"Длинный объезд"))


def render():
    maps=read(OUT/"train.json")
    routes=read(OUT/"witnesses.json")
    elements=['<svg xmlns="http://www.w3.org/2000/svg" width="1470" height="1180" viewBox="0 0 1470 1180" font-family="Segoe UI,Arial,sans-serif">',
              '<title>Шесть новых учебных лабиринтов и проверка их проходимости</title>',
              '<rect width="1470" height="1180" fill="#eef2f5"/>']
    def label(x,y,size,text,weight=400,color="#142f40",align="start"):
        elements.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(text)}</text>')
    label(35,47,32,"Обслуживание на маршруте",700)
    label(35,81,18,"Учебные карты   /   E-0103",600,"#4b6476")
    for x,c,t in [(370,"#a690db","Кратчайший путь"),(615,"#00796c","Выполнимый путь"),(870,"#1562a6","Проход туда и обратно")]:
        elements.append(f'<path d="M{x} 74h32" stroke="{c}" stroke-width="8" stroke-linecap="round"/>')
        label(x+44,80,17,t)
    label(1180,80,17,"F заправка    R ремонт",600)
    for i,(kind,band,n,title) in enumerate(CASES):
        row=next(x for x in maps[kind] if x["index"]==n and x["band"]==band)
        g=row["grid"]
        lookup={c:(x,y) for y,s in enumerate(g) for x,c in enumerate(s) if c in "AB"}
        edges=graph(g)
        seq=[lookup["A"]]
        for ch in routes[row["task_id"]]:
            x,y=seq[-1]
            dx,dy=MOVES[int(ch)].value
            seq.append((x+dx,y+dy))
        assert seq[-1]==lookup["B"]
        direct=path(bfs(edges,seq[0])[1],seq[-1])
        x0=30+i%3*475
        y0=110+i//3*510
        elements.append(f'<g transform="translate({x0} {y0})"><rect width="460" height="494" rx="14" fill="#fff"/>')
        label(18,34,22,title,700)
        label(18,61,15,row["name"],400,"#526678")
        scale=min(424/len(g[0]),348/len(g))
        u=(460-len(g[0])*scale)/2
        v=78+(348-len(g)*scale)/2
        elements.append(f'<g transform="translate({u:.2f} {v:.2f}) scale({scale:.4f})"><rect width="{len(g[0])}" height="{len(g)}" fill="#243b49" rx=".26"/>')
        roads="".join(f"M{x} {y}h1v1h-1Z" for x,y in edges)
        elements.append(f'<path d="{roads}" fill="#f3f6f7" shape-rendering="crispEdges"/>')
        for points,color,w in ((direct,"#b09ae8",.54),(seq,"#00796c",.22)):
            coords=" ".join(f"{x+.5},{y+.5}" for x,y in points)
            elements.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>')
        for (u,v),freq in Counter(tuple(sorted((a,b))) for a,b in zip(seq,seq[1:])).items():
            if freq>1:
                elements.append(f'<path d="M{u[0]+.5} {u[1]+.5}L{v[0]+.5} {v[1]+.5}" stroke="#1562a6" stroke-width=".34" stroke-linecap="round"/>')
        for (x,y) in edges:
            c=g[y][x]
            if c in "ABFR":
                color={"A":"#183855","B":"#08775c","F":"#ab5300","R":"#99305d"}[c]
                elements.append(f'<rect x="{x+.025}" y="{y+.025}" width=".95" height=".95" rx=".17" fill="{color}"/>')
                label(x+.5,y+.751,.73,c,700,"white","middle")
        elements.append("</g>")
        d,l=row["shortest"],row["feasible_length"]
        label(18,455,18,f"Длина   {d} → {l}     (+{l-d})",650)
        label(18,480,15,f"На старте   топливо {row['fuel']}   /   исправность {row['health']}",400,"#40596d")
        elements.append("</g>")
    label(35,1162,17,"A — старт, B — финиш. Показаны маршруты проверки карт. Политика получает только штатное наблюдение.",500)
    (OUT/"examples.svg").write_text("\n".join(elements+["</svg>"]),encoding="utf-8")


if __name__=="__main__":
    render()
