"""Build the evaluator handoff, compact primary artifacts and human-readable report."""
from datetime import datetime,timezone
import json
import gzip
from pathlib import Path
from collections import Counter
import sys
import zipfile
from station_banks import HERE,DIP,RUN,E,SOURCE,GEN,readrows,put,sha

def read(name):return json.loads((HERE/name).read_bytes())

def archive(name,paths):
    target=HERE/name
    if not target.exists():
        tmp=target.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(paths):
                assert p.is_file()
                z.write(p,p.relative_to(HERE).as_posix())
        tmp.rename(target)
    with zipfile.ZipFile(target) as z:assert z.testzip() is None and len(z.namelist())==len(paths)
    return dict(file=name,bytes=target.stat().st_size,sha256=sha(target))

def pair(v,a,b):
    s=v["paired"][a+" -> "+b];return len(s["gain"]),len(s["loss"])

def metric(v,name):
    a,b=v["learned_metrics"].get(name,(0,0));return f"{a}/{b} ({100*a/b:.1f}%)" if b else "0/0"

def counterexamples():
    out=[]
    for split in ("hold-1","hold-2"):
        for f in sorted((HERE/split).glob("*.json")):
            rec=json.loads(f.read_bytes());arms=rec["arms"];actual=arms["specific"]
            d=json.loads((HERE/(split+"-diagnostics")/f.name).read_bytes());fidx,ridx=divmod(d["gold"]%4,2);ridx+=2
            a=bytes.fromhex(actual["actions"])
            for other in ("wave9","nearest","matched-nearest"):
                base=arms[other]
                if (base["outcome"]=="SUCCESS")== (actual["outcome"]=="SUCCESS"):continue
                b=bytes.fromhex(base["actions"]);step=next(i for i,(u,v) in enumerate(zip(a,b)) if u!=v)
                state=d["early_action_predictions"][step];assert state["step"]==step and state["action"]==a[step]
                def choice(arm,action):
                    first=min(arm["first"],key=lambda k:arm["first"][k]["step"],default=None)
                    firstmark=arm["first"].get(first)
                    named=(firstmark["position"]==(d["gold_first"] if first==d["order"] else d["gold_second"])) if first else None
                    return dict(action=action,F_distance_change=state["concrete_true_class"][action][fidx]-1,
                        R_distance_change=state["concrete_true_class"][action][ridx]-1,first_kind=first,first=firstmark,
                        named_first_of_actual_kind=named,status=arm["outcome"],steps=arm["steps"])
                out.append(dict(split=split,name=rec["name"],geometry=rec["geometry"],old_first_type=d["order"],baseline=other,
                    common_prefix=step,position=state["position"],stocks=state["stock"],sensors=state["readings"],
                    specific=choice(actual,a[step]),comparison=choice(base,b[step]),role_at_first_disagreement=state["role"]))
    put(HERE/"counterexamples.json",out)

def report():
    reg=read("bank-registration.json");train=read("training-report.json");seal=read("freeze.json")
    hold=[read(x+"-summary.json") for x in ("hold-1","hold-2")];both=read("combined-summary.json")
    for split in ("hold-1","hold-2"):
        results=[json.loads(p.read_bytes()) for p in (HERE/(split+"-diagnostics")).glob("*.json")]
        assert len(results)==100
        assert all(any(r["initial"]["shortest_complete_"+k] is not None for k in ("F","R")) for r in results)
    allarms=list(both["arms"])
    def table(header,rs):return ["| "+" | ".join(header)+" |","|"+"---|"*len(header),
        *["| "+" | ".join(map(str,rr))+" |" for rr in rs],""]
    content=["# Конкретные станции генератора и полные заезды","",
        f"На двух новых сотнях специальная политика закончила {hold[0]['arms']['specific']['outcomes'].get('SUCCESS',0)} и {hold[1]['arms']['specific']['outcomes'].get('SUCCESS',0)} карт. На тех же стартах волна 9 закончила {hold[0]['arms']['wave9']['outcomes'].get('SUCCESS',0)} и {hold[1]['arms']['wave9']['outcomes'].get('SUCCESS',0)}. Выбор параметров завершился до открытия обеих сотен.","",
        "## Физические исходы",""]
    rs=[]
    for a in allarms:
        vals=[v["arms"][a]["outcomes"].get("SUCCESS",0) for v in hold]
        pg=[pair(v,"wave9",a) if a!="wave9" else (0,0) for v in hold]
        rs.append([a,*vals,*[f"+{g}/−{l}" for g,l in pg]])
    content+=table(["Вход","691128701, из 100","691128702, из 100","Приобретения/потери 701 к W9","Приобретения/потери 702 к W9"],rs)
    if seal["physical_arms"]["specific"]["config"]==seal["physical_arms"]["free-type"]["config"]:
        content+=["Выбранный specific использует нулевой вес старого порядка. У free-type та же формула и те же веса. Повторный запуск проверяет воспроизводимость этого режима.",""]
    content+=["В штатных заездах контроллер получал текущий Observation и два предыдущих реальных показания F/R. Для каждого старта создан отдельный контроллер. После первого физического контакта восемь оценок сравнивались с волной 9 на каждом ходе. Отдельный проверяющий воспроизвёл движения по углам, действительные пополнения, фазу второго шага, конечные запасы и причины завершения всех штатных и диагностических поездок. Всего проверено "+str(both["verified_complete_physical_actions"])+" действий.","",
       "nearest обучена на градиентах ближайших F/R, исходном типе и физической достижимости. specific обучена также на допустимых парах и направлениях к каждому из четырёх адресов. matched-nearest использует те же веса и пороги, что specific, и заменяет целевые направления на ближайшие. original-type и free-type изменяют у той же модели только вес приоритета исходного типа. В штатных nearest-F, specific-F и matched-nearest-F при выборе направления вес F принудительно максимален, сохраняются защита и поздний контроллер. Их сравнение было дополнительно зарегистрировано до открытия отложенных исходов. Четыре режима oracle получают скрытую геометрию до первого физического контакта, затем продолжают штатной волной 9. У oracle-nearest-type и oracle-specific-type одинаковы исходный тип и правило разрешения равных кратчайших ходов.","",
       "## Разметка и направления","",
       f"Обучение включало {train['fit_maps']} геометрий и {train['fit_states']} ранних состояний. Для проверки обучения использовались отдельные {train['validation_maps']} геометрий и {train['validation_states']} состояний. Распределение числа допустимых пар в обучении — {train['fit_pairs']}, во внутренней проверке — {train['validation_pairs']}. Во внешней паре сотен — {dict((k,v) for k,v in both['counts'].items() if k.startswith('compatible-'))}. Истинная пара, записанная непосредственно при возврате генератора, содержалась в восстановленном наборе на всех 200 картах. На каждой карте направления независимо сверены с поиском из симулятора по всем четырём полям расстояний.","",
       "На старте исходный тип точно известен по меньшему из двух видимых запасов. Обе сети используют это правило, а конкретные адреса им требуется предсказать. На последующих шагах тип оценивается по нынешним наблюдаемым признакам. В учебной строке расстояние от A до первой станции равно меньшему запасу минус first_witness_margin. Расстояние между станциями равно большему запасу минус первое расстояние и second_witness_margin. После проверки равенств оставлены все пары, удовлетворяющие предикатам выбора первой, второй и двух приманок в исходном генераторе. Потеря модели суммирует вероятности допустимых пар.",""]
    keys=[("initial.exact_pair_order","Истинная пара и порядок на старте"),("initial.allowed_pair","Допустимая пара и порядок на старте"),("trajectory.exact_pair_order","Истинная пара и порядок в пути"),("initial.id_F","Конкретная F на старте"),("initial.id_R","Конкретная R на старте"),("trajectory.order","Исходный тип в пути"),("trajectory.policy_enabled","Штатный контроллер допустил изменение раннего хода"),
      ("trajectory.all_four_concrete_direction","Знак расстояния до указанного конкретного адреса"),
      ("trajectory.F_specific_on_witness","Направление к истинной F, специальная модель"),("trajectory.F_nearest_on_witness","Направление к истинной F, ближайшая модель"),
      ("trajectory.R_specific_on_witness","Направление к истинной R, специальная модель"),("trajectory.R_nearest_on_witness","Направление к истинной R, ближайшая модель"),
      ("trajectory.F_specific_disputed","Истинная F, разные знаки ближайшей и истинной, специальная"),("trajectory.F_nearest_disputed","Истинная F, разные знаки ближайшей и истинной, ближайшая"),
      ("trajectory.R_specific_disputed","Истинная R, разные знаки ближайшей и истинной, специальная"),("trajectory.R_nearest_disputed","Истинная R, разные знаки ближайшей и истинной, ближайшая"),
      ("initial.F_witness_farther","Карты с истинной F дальше ближайшей F на старте"),("initial.R_witness_farther","Карты с истинной R дальше ближайшей R на старте"),("trajectory.F_witness_farther","Состояния с истинной F дальше ближайшей F"),("trajectory.F_specific_farther","Направление при удалённой F, специальная"),("trajectory.F_nearest_farther","Направление при удалённой F, ближайшая"),
      ("trajectory.F_best_specific_decreases_farther","Лучший ход специальной головы приблизил к удалённой F"),("trajectory.F_best_nearest_decreases_farther","Лучший ход ближайшей головы приблизил к удалённой F"),
      ("trajectory.F_actual_move_decreases_farther","Реальный ход специальной политики приблизил к удалённой F")]
    with gzip.open(HERE/"training-routes.json.gz","rt",encoding="utf8") as f:registered=json.load(f)
    eq=Counter(len(m["distance_equalities"]) for m in registered["fit"])
    ords=Counter(m["first_type"] for m in registered["fit"])
    content+= [f"На обучении только два равенства расстояний давали {eq[1]} единственных и {eq[2]} двузначных меток. После дополнительных условий генератора осталось {train['fit_pairs'].get('2',0)} двузначных. Первым типом была F на {ords['F']} картах и R на {ords['R']}. Адреса F0/F1 и R0/R1 нумеруются сверху вниз и слева направо отдельно внутри каждого типа.",""]
    ambiguous=[m for m in registered["fit"] if len(m["compatible"])>1][:2]
    def describe(i):
        order=i//4;fid,rid=divmod(i%4,2)
        return f"R{rid}→F{fid}" if order else f"F{fid}→R{rid}"
    for m in ambiguous:
        content.append(f"- {m['name']} допускает {' и '.join(describe(i) for i in m['compatible'])}. Расстояния A→первая и первая→вторая равны {m['dA1']} и {m['d12']}.")
    content.append("")
    content+=table(["Мера","691128701","691128702"],[[label,metric(hold[0],k),metric(hold[1],k)] for k,label in keys])
    keylist=[("trajectory."+t+"_"+family+"_disputed",t+" "+family) for t in ("F","R") for family in ("specific","nearest")]
    rs=[]
    for k,label in keylist:
        cells=[]
        for v in hold:
            a=v["equal_geometry_accuracy"].get(k,{"maps":0,"mean_accuracy":0})
            cells.append(f"{100*a['mean_accuracy']:.1f}% ({a['maps']} карт)")
        rs.append([label,*cells])
    content+=table(["Знак на спорном ходе, равный вес каждой карты","691128701","691128702"],rs)
    content+=["Метка 0 означает уменьшение полной кратчайшей длины после легального хода, 1 — сохранение, 2 — увеличение. Состояния в пути взяты из замороженной специальной политики до первого реального пополнения. Длинные ранние траектории дают больше строк. В combined-summary.json сохранены числители и знаменатели отдельно для каждой геометрии. В диагностических архивах доступны исходные позиции станций, допустимые пары, оценки роли, знаки каждого действия и фактические показания датчиков по шагам.","",
        "## Карты с исходным первым ремонтом",""]
    rs=[]
    for a in allarms:
        c=both["original_type"]["R-first"][a]
        rs.append([a,c["wins"],c.get("actual_first_F",0),c.get("wins_via_F",0),c.get("actual_first_R",0),c.get("wins_via_R",0),c.get("actual_first_none",0)])
    content+=table(["Вход","Финиши всего","Сначала F","Из них финиши","Сначала R","Из них финиши","Без сервиса"],rs)
    rfirst=[s for s in both["primary"] if s["order"]=="R"]
    def via(s,arm,kind):return s["arms"][arm]==["SUCCESS",kind]
    fg=[s["name"] for s in rfirst if via(s,"specific","F") and s["arms"]["original-type"][0]!="SUCCESS"]
    fl=[s["name"] for s in rfirst if via(s,"original-type","R") and s["arms"]["specific"][0]!="SUCCESS"]
    pc=both["physical_shortest_order"]
    content+=[f"Из {len(rfirst)} карт с исходным первым R кратчайший физически завершаемый маршрут с первым F короче маршрута с первым R на {pc.get('R-first-F shorter',0)} картах. На {pc.get('R-first-tie',0)} длины равны, на {pc.get('R-first-R shorter',0)} короче первый R. Полный маршрут возможен только через первый R на {pc.get('R-first-R only',0)} картах, только через первый F на {pc.get('R-first-F only',0)}.","",
       f"На исходных R-first специфическая политика действительно закончила через первую F при поражении original-type на {len(fg)} картах ({', '.join(fg) or '—'}). Обратный случай финиша original-type через R при поражении специфической политики наблюдался на {len(fl)} картах ({', '.join(fl) or '—'}). Эти пары описывают целые прогоны с разными решениями до первого пополнения.","","## Парные изменения",""]
    for comp in ("wave9","nearest","matched-nearest"):
        p=both["paired"][comp+" -> specific"]
        content.append(f"- Относительно {comp} приобретены {len(p['gain'])} ({', '.join(p['gain']) or '—'}), потеряны {len(p['loss'])} ({', '.join(p['loss']) or '—'}). Точный двусторонний критерий Мак-Немара дал p = {p['two_sided_exact_mcnemar']:.3f}.")
    separated=[v["arms"]["specific"]["outcomes"].get("SUCCESS",0)-v["arms"]["matched-nearest"]["outcomes"].get("SUCCESS",0) for v in hold]
    content+=["",f"При замене только направлений к конкретным станциям на ближайшие разность «specific минус matched-nearest» по финишам равна {separated[0]:+d} и {separated[1]:+d} по сотням. Это прямое сравнение полезности конкретных адресов в выбранной политике. Сравнение с независимо обученной nearest включает также влияние вспомогательного обучения и выбора параметров.",""]
    for ref,tgt in (("nearest-F","specific-F"),("matched-nearest-F","specific-F"),("oracle-nearest-F","oracle-specific-F")):
        q=both["paired"][ref+" -> "+tgt]
        content.append(f"- {tgt} относительно {ref} при приоритете F дал +{len(q['gain'])}/−{len(q['loss'])} по двум сотням.")
    content.append("")
    content+=["","## Разбиение и воспроизведение","",
        "Для обучения взяты строки spatial/large[0:7000], для выбора эпохи spatial/large[7000:7400]. На 100 новых геометриях seed 691128703 параметры выбирались отдельно для двух семейств по финишам, затем потерянным финишам относительно волны 9 и числу исправлений. Две финальные сотни исключают геометрии исходных банков spatial/large, sequence/train, data/train, conservative, departure и других новых сотен. Старые веса волн 4 и 9 унаследованы. Аудит независимости ограничен перечисленными корпусами и доступными манифестами. Общие development и исторические I–III в этом исследовании закрыты.","",
        "Внутренние 400 карт служат для выбора эпохи вновь обученных весов. Унаследованная волна 9 уже использует корпус spatial/large. Директор отдельно сверил свежие геометрии с закрытыми и центральными банками, включая последние сгенерированные наборы. В его аудите 46 наборов. Для каждой из трёх новых сотен подтверждено 100 уникальных геометрий и ноль пересечений с остальными проверенными банками.","",
        f"Выбранные варианты — {seal['winners']}. SHA-256 замороженного входа seal.json — `{sha(HERE/'seal.json')}`. Файл frozen.pt и обычная точка входа station_policy.load принимают штатное наблюдение. Точка входа также поддерживает choose(view).","",
        "Сохранены исходная и действующая регистрация подбора. До запуска подбора процедура упаковки начала брать декларации хешей унаследованных учебных банков из seal волны 9. Сетки параметров, модели и правило выбора совпадают.","",
        "Для воспроизведения из рабочей копии сохраните расположение корня Diplom или укажите DIPLOM_ROOT. Из его Python-окружения последовательно запустите station_banks.py, witness_data.py, fit_stations.py, station_trials.py register pick freeze hold-1 hold-2, witness_diagnostics.py hold-1 hold-2 summarize, затем package_witness.py. Источники и контрольные суммы учебных строк, сырые траектории, карты, цензурированные неполные заезды обучения и завершённые прогонки доступны через artifact-index.json.",""]
    p=HERE/"report.md";content="\n".join(content).encode()
    if p.exists():assert p.read_bytes()==content
    else:p.write_bytes(content)

def main():
    import numpy
    import torch
    director={r["geometry"] for r in readrows(E/"data/train.jsonl",500,700)}
    fit={r["geometry"] for r in readrows(SOURCE,0,7000)};val={r["geometry"] for r in readrows(SOURCE,7000,7400)}
    assert not fit&val and not (fit|val)&director
    for k in ("pick","hold-1","hold-2"):
        keys={r["geometry"] for r in readrows(HERE/(k+"-maps.jsonl"))}
        assert not keys&director
    sources=[SOURCE,Path(GEN.__file__),RUN/"wave9/seal.json",RUN/"margins/arrival-margin/margin_teacher.cpp",
             RUN/"margins/arrival-margin/margin_teacher.dll",RUN/"margins/arrival-margin/margin_view.cpp",
             RUN/"margins/arrival-margin/margin_view.dll",DIP/"maze/environment.py",DIP/"maze/grid.py",DIP/"maze/interface.py"]
    put(HERE/"source-provenance.json",dict(files={p.relative_to(DIP).as_posix():sha(p) for p in sources},
        environment={"python":sys.version,"numpy":numpy.__version__,"torch":str(torch.__version__),"cuda":torch.version.cuda,
                     "training_device":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
        overlaps_with_director_teacher={s:0 for s in ("fit","validation","pick","hold-1","hold-2")},fit_validation_intersection=0,
        director_blind_crosscheck={"source":"Research Director independent message 2026-11-28","banks":46,
            "pick":{"unique":100,"matches":0},"hold-1":{"unique":100,"matches":0},"hold-2":{"unique":100,"matches":0}},
        inherited_extra_train="Transcribed from parent wave9/seal.json without opening central-development banks."))
    original=read("seal.json")
    nearest=dict(original);nearest["weights"]="nearest-frozen.pt"
    nearest["files"]={k:v for k,v in original["files"].items() if k!=original["weights"]}
    nearest["files"][nearest["weights"]]=sha(HERE/nearest["weights"])
    put(HERE/"nearest-control-seal.json",nearest)
    counterexamples();report()
    raws=[p for split in ("pick","hold-1","hold-2","hold-1-diagnostics","hold-2-diagnostics") for p in (HERE/split).glob("*.json")]
    # Split pick and held files so each physical evidence attachment stays below the Lab per-file bound.
    flat=[]
    for d in ("pick","hold-1","hold-2","hold-1-diagnostics","hold-2-diagnostics"):
        flat.append(archive(d+"-raw.zip",list((HERE/d).glob("*.json"))))
    flat.append(archive("fresh-banks.zip",[p for pat in ("*-maps.jsonl","*-generator-truth.json") for p in HERE.glob(pat)]+[HERE/"bank-registration.json"]))
    flat.append(archive("supervision-samples.zip",list((HERE/"samples").glob("*"))))
    sources=["station_banks.py","witness_data.py","station_policy.py","fit_stations.py","station_trials.py","witness_diagnostics.py","package_witness.py","publish_witness.py","verify_witness.py","submit_witness.py"]
    flat.append(archive("implementation.zip",[HERE/k for k in sources]))
    other=["report.md","seal.json","nearest-control-seal.json","counterexamples.json","freeze.json","pick-design-original.json","pick-design.json","forced-F-design.json","training-report.json","source-provenance.json","training-routes.json.gz","specific-fit.json","nearest-fit.json","package-check.json",
           "frozen.pt","specific-head.pt","nearest-head.pt","nearest-frozen.pt","matched-nearest-frozen.pt","original-type-frozen.pt","free-type-frozen.pt",
           "hold-1-summary.json","hold-2-summary.json","combined-summary.json",*sources]
    put(HERE/"artifact-index.json",dict(archives=flat,files={n:dict(bytes=(HERE/n).stat().st_size,sha256=sha(HERE/n)) for n in other}))

if __name__=="__main__":main()
