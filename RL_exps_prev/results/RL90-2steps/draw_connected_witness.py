"""Render the first documented training example with an identical physical prefix."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent
MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
NAMES=("север","восток","юг","запад","северо-восток","юго-восток","юго-запад","северо-запад")
def main():
    sample=json.loads((HERE/"survey/connected-witness-examples-full.json").read_bytes())["examples"][0]
    im=Image.new("RGB",(1600,810),"#f9f8f4");d=ImageDraw.Draw(im)
    def font(n,bold=False):
        return ImageFont.truetype("C:/Windows/Fonts/"+("segoeuib.ttf" if bold else "segoeui.ttf"),n)
    def label(x,y,t,size=19,color="#263840",bold=False):
        d.text((x,y),t,font=font(size,bold),fill=color)
    label(42,22,"Одинаковые наблюдения, разные последствия хода",39,bold=True)
    label(44,79,f"Учебная геометрия {sample['index']}  ·  {sample['step']} выполненных ходов  ·  топливо {sample['fuel']}  ·  исправность {sample['health']}",23)
    w=len(sample["memory"][0]);h=len(sample["memory"]);scale=min(490//w,490//h)
    def panel(x,title,grid):
        label(x,137,title,25,bold=True)
        ox=x+(493-w*scale)//2;oy=190+(490-h*scale)//2
        px,py=sample["position"];gx,gy=sample["goal"]
        for j,row in enumerate(grid):
            for i,c in enumerate(row):
                if (i,j)==(gx,gy):c="B"
                xx,yy=ox+i*scale,oy+j*scale
                color={"#":"#263941","?":"#c1c9ca","F":"#126852","R":"#815a92","B":"#176391","A":"#a5946c"}.get(c,"#fffdfa")
                d.rectangle((xx,yy,xx+scale-1,yy+scale-1),fill=color)
                if c in "FRBA":d.text((xx+scale/2,yy+scale/2),c,fill="white",font=font(max(9,scale-3),True),anchor="mm")
        dx,dy=MOVES[sample["action"]];cx=ox+(px+.5)*scale;cy=oy+(py+.5)*scale
        endx,endy=cx+dx*scale,cy+dy*scale
        d.ellipse((cx-4,cy-4,cx+4,cy+4),fill="#e34c27",outline="#fffdfa")
        d.line((cx,cy,endx,endy),width=4,fill="#e34c27")
        d.polygon([(endx+dx*3,endy+dy*3),(endx-dx*4+dy*4,endy-dy*4-dx*4),
                   (endx-dx*4-dy*4,endy-dy*4+dx*4)],fill="#e34c27")
    panel(42,"Фактические стены",sample["actual"])
    panel(550,"Что знает робот",sample["memory"])
    panel(1058,"Другая допустимая карта",sample["alternative"])
    new=sample["next_fuel_distance"];cur=sample["current"]
    label(42,694,f"После хода до F — {new[0]}",22,bold=True)
    label(550,694,f"Сейчас до F — {cur[0]}, до R — {cur[1]}",22,bold=True)
    label(1058,694,f"После хода до F — {new[1]}",22,bold=True)
    label(42,734,"Продолжение до B невозможно",19)
    label(550,734,"Серым показаны неизвестные клетки",19)
    label(1058,734,"Продолжение до B воспроизведено",19)
    label(42,773,"Стрелка — один и тот же ход W9 на "+NAMES[sample["action"]]+".   F — заправка, R — мастерская, B — выход.",18)
    im.save(HERE/"survey/connected-witness-example.png",optimize=True)
if __name__=="__main__":main()
