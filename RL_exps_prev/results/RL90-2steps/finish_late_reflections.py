"""Submit the public-view orientation experiment and the independently replayed training trips."""
import json
from prepare_wave3 import HERE,digest,encode,put

def main():
    out=HERE.parent/"diplom-rl90-late-orientation/late-reflections";out.mkdir(exist_ok=True)
    names=["late_reflections.py","late-reflection-sample.json","survey/late-reflection-pilot.json","late-reflection-pilot.zip"]
    put(out/"receipts.json",encode({n:digest(HERE/n) for n in names}))
    for src,dst in ((names[2],"summary.json"),(names[3],"physical.zip")):put(out/dst,(HERE/src).read_bytes())
    r=json.loads((out/"summary.json").read_bytes())
    assert not r["proceed"] and r["counts"]["failure"]["maps_changed"]==1
    results=[dict(id="late-orientation-physical",kind="experiment",refs=[],files=["receipts.json","summary.json","physical.zip"],
        text="На 51 учебном отказе и 102 успехах отражены реальные поездки по горизонтали, вертикали и обеим осям. На 358 поздних решениях отказов было одно различие. На 816 поздних решениях успешной группы оно встретилось в семи состояниях. Проверены 604623 движения отражённых сред и 201541 исходный ход отдельной физикой.",
        details=dict(state="executed",method="Одинаковые по уровню сложности пары успешных учебных поездок, восемь точек на суффикс, обратный перевод выбора исходной W9 в реальные направления, полное сравнение публичных наблюдений с симулятором отражённой карты.",reproduce="late_reflections.py")),
        dict(id="late-orientation-stop",kind="decision",refs=["late-orientation-physical"],files=["summary.json"],
             text="Предусмотренное условие шести неуспешных геометрий с расхождениями не выполнено. Отражение поздней политики не передано на свежие и исторические сотни.",details={})]
    put(out/"submission.json",encode(dict(records=results,summary="Проверка зависимости позднего решения от отражения наблюдения завершена.",next=[])))

if __name__=="__main__":main()
