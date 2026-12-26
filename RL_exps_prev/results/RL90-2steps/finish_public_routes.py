"""Seal the training diagnostics, public-observation finalists and paired physical repeats."""
import io
import json
import zipfile
from prepare_wave3 import HERE,digest,encode,put


def main():
    folder=HERE.parent/"diplom-rl90-public-routes/route-evidence"
    folder.mkdir(exist_ok=True)
    names=["known-finish-plan.json","survey/known-finish-audit.json","inferred-finish-plan.json",
           "survey/inferred-finish-audit.json","skip-return-plan.json","survey/skip-return-screen.json",
           "resource-pocket-plan.json","survey/resource-pocket-scan.json","survey/resource-pocket-trips.json",
           "pocket-before-fuel-plan.json","survey/pocket-before-fuel.json","pocket-before-fuel.zip",
           "early-pocket-plan.json","survey/early-pocket-fit.json","survey/early-pocket.pt","early-pocket-training-labels.zip",
           "fuel-repair-bridge-plan.json","survey/fuel-repair-bridge-audit.json","fuel-repair-bridge-witnesses.zip",
           "joint-tree-gauges-plan.json","survey/joint-tree-gauges-audit.json","survey/joint-tree-pilot.json",
           "joint-tree-pilot.zip","extra-map-separation-fuel-repair-bridge.json"]
    reports={}
    for family in ("pocket-policy","early-pocket","fuel-repair-bridge"):
        prefix="terminal-confirmation/"+family+"/"
        names.extend(prefix+s+".json" for s in ("selection","decision","independent-replay"))
        names.append(family+"-selection-trips.zip")
        reports[family]=json.loads((HERE/prefix/"decision.json").read_bytes())
        assert not reports[family]["qualified"]
    receipt={name:digest(HERE/name) for name in names}
    put(folder/"receipts.json",encode(receipt))
    data=io.BytesIO()
    with zipfile.ZipFile(data,"w") as z:
        for name in names:
            if not name.endswith(".json"):continue
            info=zipfile.ZipInfo(name);info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,(HERE/name).read_bytes())
    put(folder/"measurements.zip",data.getvalue())
    def record(tag,message,method,entry):
        return dict(id=tag,kind="experiment",text=message,refs=[],files=["receipts.json","measurements.zip"],
                    details=dict(method=method,reproduce=entry,state="executed"))
    records=[
        record("public-road-search","На 98 проваленных учебных маршрутах не встретилась полностью известная ресурсно выполнимая дорога до B. При знании истинной геометрии до первой заправки исключение лишних ветвей дало 528 выходов из 600, сохранив все 502 исходных успеха.",
               "Свёрены 51 823 состояния неуспешных поездок, отдельно разыграны вмешательства с доступом учителя к полной карте и независимо повторены траектории.",
               "known_finish.py, inferred_finish.py, resource_pocket_trials.py, pocket_before_fuel.py"),
        record("learned-pre-fuel-pocket","Сеть на 1800 учебных картах при пороге 0,6 нашла 8 из 51 ошибочных выборов W9 на 600 других геометриях. Совместный прогноз нашёл 19 из 51 с 18 ложными тревогами. В автономном отборе победила сеть. На двух свежих сотнях она прошла 82 и 83 против 85 и 85 у W9.",
               "Раздельное обучение по истинным скрытым меткам, затем выбор и полный маршрут на штатном входе; все траектории независимо воспроизведены.",
               "early_pocket_data.py, fit_early_pocket.py, run_policy_series.py early-pocket, audit_selected_trips.py early-pocket"),
        record("bridge-policy","В 9015 исходных положениях на 600 учебных картах достаточно ресурсов для заправки и возвращения к ремонту через исходное положение. Замороженная модель с этим условием дала 83 и 82 финиша при тех же 83 и 82 у W9. Она спасла одну поездку и потеряла одну.",
               "Физически проехали 554224 шага конструктивных путей в двух фазах. На новых картах робот видел обычный снимок и предыдущие дальности.",
               "audit_fuel_bridge.py, run_policy_series.py fuel-repair-bridge, audit_selected_trips.py fuel-repair-bridge"),
        record("joint-tree-gauges","Совместное точное условие по двум датчикам в модели равновероятных деревьев проверено на 450 малых наблюдениях. На 90 поддержанных развилках оно правильно выбрало направление к F 84 раза, как и условие только по F. Строгое различие первого предпочтения встретилось один раз.",
               "Прямой перебор деревьев трёх размеров; 400 отдельных учебных стартов с фиксированным отбором одной развилки.",
               "audit_joint_trees.py, joint_tree_pilot.py"),
        dict(id="public-routes-decision",kind="decision",text="К историческим I–III ни один из трёх проверенных автономных вариантов не перешёл. Записан следующий опыт с физически необходимым порядком первой заправки и ремонта.",
             refs=["learned-pre-fuel-pocket","bridge-policy","joint-tree-gauges"],files=[],details={})]
    put(folder/"submission-compact.json",encode(dict(summary="Проверены публичные признаки пути, учитель до первой заправки и перенос трёх стационарных вариантов.",
        next=["Проверить выбор направления, когда по расходу ресурсов возможен только один порядок посещения станций."],records=records)))


if __name__=="__main__":main()
