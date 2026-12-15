from collections import deque
from xml.etree.ElementTree import Element,SubElement,ElementTree
from common import HERE,read,restore
from tiny import graph

def main():
    cases=read(HERE/'mechanism.json')['results'];chosen=next(c for c in cases if c['wave9']==c['action'] and c['example']['side_dependent'])
    tr=read(HERE/'train'/(chosen['name']+'.json'));z=next(s for s in tr['states'] if s['step']==chosen['step']);v=restore(z['view']);ex=chosen['example']
    old=[tuple(p) for p in ex['path']];side={tuple(q) for q in ex['unknown_side_cells']};goal=(v.position[0]+v.dx,v.position[1]+v.dy)
    mandatory=set(old)|side|{goal};mem=v.memory
    full=[''.join('.' if (x,y) in mandatory or c not in '?#' else '#' for x,c in enumerate(row)) for y,row in enumerate(mem)]
    g=graph(full);q=deque([v.position]);parent={v.position:None};end=None
    while q:
        p=q.popleft()
        if mem[p[1]][p[0]]=='F':end=p;break
        for _,j in g[p]:
            if j not in parent:parent[j]=p;q.append(j)
    short=[]
    while end is not None:short.append(end);end=parent[end]
    short.reverse();assert len(short)-1==ex['forced_gauges'][0]<v.fuel_distance
    active=set(old)|side|set(short);x0=max(0,min(x for x,y in active)-1);x1=min(len(mem[0])-1,max(x for x,y in active)+1)
    y0=max(0,min(y for x,y in active)-1);y1=min(len(mem)-1,max(y for x,y in active)+1);cell=28;offset=34
    pw=(x1-x0+1)*cell;ph=(y1-y0+1)*cell;width=2*pw+3*offset;height=ph+148
    svg=Element('svg',xmlns='http://www.w3.org/2000/svg',width=str(width),height=str(height),viewBox=f'0 0 {width} {height}')
    def rect(x,y,w,h,color,stroke='none'):SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=color,stroke=stroke)
    def label(x,y,s,size=14,color='#203443',**kw):SubElement(svg,'text',dict(x=str(x),y=str(y),fill=color,**{'font-size':str(size),'font-family':'Arial, sans-serif'},**kw)).text=s
    rect(0,0,width,height,'#ffffff');label(offset,28,'Почему ход на восток исключён',22,**{'font-weight':'bold'})
    for j,title,route,linecolor in ((0,'Путь из walks · 15 ходов',old,'#a34e09'),(1,'Вынужденный путь · 14 ходов',short,'#006c83')):
        left=offset+j*(pw+offset);top=72;label(left,56,title,16,**{'font-weight':'bold'})
        def xy(p):return left+(p[0]-x0+.5)*cell,top+(p[1]-y0+.5)*cell
        for yy in range(y0,y1+1):
            for xx in range(x0,x1+1):
                p=(xx,yy);c=mem[yy][xx];cx,cy=xy(p);color='#425361' if c=='#' else '#dde3e5' if c=='?' else '#f8fbf9'
                if j and c=='?':color='#f3ce70' if p in side else '#ecdbb8' if p in mandatory else '#a9b2b5'
                rect(cx-cell/2,cy-cell/2,cell,cell,color,'#c7ccca')
        pts=' '.join(f'{x},{y}' for x,y in map(xy,route));SubElement(svg,'polyline',points=pts,fill='none',stroke=linecolor,**{'stroke-width':'4','stroke-linejoin':'round','stroke-linecap':'round'})
        for xx,yy in active:
            if (xx,yy)!=v.position and mem[yy][xx] not in 'FR':continue
            cx,cy=xy((xx,yy));s='S' if (xx,yy)==v.position else mem[yy][xx];SubElement(svg,'circle',cx=str(cx),cy=str(cy),r='9',fill='#163646');label(cx,cy+5,s,13,'white',**{'text-anchor':'middle','font-weight':'bold'})
    label(offset,ph+97,'S — текущее положение, F — заправка. Серым показана неизвестная часть исходной карты.',13)
    label(offset,ph+119,'Жёлтые клетки обязательны для диагоналей предполагаемого пути. Вместе они открывают сокращение.',13)
    ElementTree(svg).write(HERE/'case-grid.svg',encoding='utf-8',xml_declaration=True)
    desc=f"# Проверяемое расхождение на {chosen['name']}\n\nНа шаге {chosen['step']} wave9 выбрала восток. Текущие dF/dR были {v.fuel_distance}/{v.repair_distance}, предшествующие показания — {z['previous'][0]}/{z['previous'][1]}. Счётчик walks мог построить маршрут на восток длиной {len(old)-1}. Клетки, необходимые для этого маршрута, уже образуют путь до F длиной {len(short)-1}. Такое заполнение противоречит текущему датчику. Простой поиск исчерпал все совместимые варианты, начинающиеся на восток.\n\n![Схема предполагаемого и вынужденного пути](case-grid.svg)\n\n"
    (HERE/'case.md').write_text(desc,encoding='utf8');print(chosen['name'],len(old)-1,len(short)-1,flush=True)
if __name__=='__main__':main()
