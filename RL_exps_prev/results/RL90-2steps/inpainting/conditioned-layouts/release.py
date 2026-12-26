from common import HERE,FRESH,RUN,read,write,sha
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from importlib.metadata import version
import json
import platform
import re
import shutil
import sys

STAGES=("pick","hold-1","hold-2")
FILES=("common.py","conditioning.py","train.py","density.py","banks.py","conditioned.cpp","conditioned.dll","build.cmd","worlds.py",
       "controller.py","readout.py","returns.py","fit_returns.py","verify_fast.py","stratified_pilot.py","pilot.py","validation.py",
       "real_witnesses.py","physical.py","verify_api.py","lock.py","ledger.py","audit.py","grid_audit.py","comparisons.py","unpack.py","reproduce.py","release.py",
       "plan.md","decision-plan.md","terminal-plan.md","layout-weights.bin","density.bin","family.npz","train-manifest.json","training.json","density.json",
       "terminal-manifest.json","return-head.json","layout-seal.json","fit-freeze.json","pick-lock.json","freeze.json",
       "excluded.txt","banks.json","pick.jsonl","hold-1.jsonl","hold-2.jsonl","pilot.json","stratified-pilot.json","fastest-audit.json",
       "validation-summary.json","real-witnesses.json","pick-summary.json","hold-1-summary.json","hold-2-summary.json","effect-cases.json",
       "audit.json","grid-audit.json","api-audit.json","comparisons.json","geometry-cases.json","environment.json","overview.json")

def zip_files(path,pairs):
    with ZipFile(path,"w") as z:
        for name,src in sorted(pairs,key=lambda p:p[0]):
            info=ZipInfo(name,date_time=(1980,1,1,0,0,0));z.writestr(info,src.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
    with ZipFile(path) as z:assert z.testzip() is None

def report(overview):
    fr=read(HERE/"freeze.json");primary=fr["primary"];phys=overview["physical"]
    val=read(HERE/"validation-summary.json");comp=read(HERE/"comparisons.json");project=read(HERE/"audit.json")
    train=read(HERE/"training.json");head=read(HERE/"return-head.json");small=read(HERE/"fastest-audit.json")["counts"]
    ws=read(HERE/"real-witnesses.json")["counts"];api=read(HERE/"api-audit.json")["counts"];g=fr["primary"].split("/")[1]
    pair=comp["physical"][primary+"|wave9"];net=pair["both"]["net"]
    def num(stage,m):return phys[stage][m]["outcomes"].get("SUCCESS",0)
    def change(stage,m):
        if m=="wave9":return "—"
        p=overview["pairs"][stage][m+"|wave9"];return f"+{len(p['gains'])}/−{len(p['losses'])}"
    modes=list(dict.fromkeys(["wave9",primary,*fr["matched"],*fr["specific"],*fr["diagnostic"]]))
    lines=["# Условное восстановление скрытых проездов","",
           f"Замороженная версия `{primary}` завершила **{num('hold-1',primary)}/100 и {num('hold-2',primary)}/100** поездок на двух новых банках. W9 завершила {num('hold-1','wave9')}/100 и {num('hold-2','wave9')}/100. Изменение на 200 картах составило {net:+d} финишей при {pair['both']['gains']} спасённых и {pair['both']['losses']} потерянных поездках. Заранее установленный критерий дополнительной квалификации {('выполнен' if overview['qualified'] else 'не выполнен')}.",
           "","## Поездки из A","","По 25 карт H1–H4 в каждой сотне. Исходные запасы, расход исправности на каждом втором физическом шаге. Пары сравниваются на одной геометрии.",
           "","| Версия | Подбор 703 | Банк 701 | Пары к W9 | Банк 702 | Пары к W9 |","|---|---:|---:|---:|---:|---:|"]
    for m in modes:lines.append(f"| `{m}` | {num('pick',m)} | {num('hold-1',m)} | {change('hold-1',m)} | {num('hold-2',m)} | {change('hold-2',m)} |")
    effects=read(HERE/"effect-cases.json")["stages"];last_step_fuel=[]
    lines.extend(["","| Изменённая контрольная поездка | Старт F/H | Первый сервис W9 | Первый сервис модели | Действий W9 / модели | Исход W9 / модели |","|---|---:|---|---|---:|---|"])
    for stage in STAGES[1:]:
        for case in effects[stage]:
            record=read(HERE/("trips-"+stage)/(case["name"]+".json"))
            base,alt=(record["routes"][record["chosen"][m]] for m in ("wave9",primary))
            service=lambda a:f"{a['first'][1]}, ход {a['first'][0]}" if a["first"] else "не достигнут"
            lines.append(f"| {case['name']} | {' / '.join(map(str,record['native']))} | {service(base)} | {service(alt)} | {base['steps']} / {alt['steps']} | {base['outcome']} / {alt['outcome']} |")
            ev=case["event"];last_step_fuel.append(ev["step"]==1 and ev["observed_next"][0]==ev["gauge"][0]-1 and alt["first"]==[record["native"][0],"F"] and alt["both"] and alt["outcome"]=="EMPTY")
    if len(last_step_fuel)==2 and all(last_step_fuel):
        lines.extend(["","На обоих изменённых стартах ход модели сокращал расстояние до F на единицу. Робот успел заправиться на последнем доступном ходу, позже посетил и ремонтную станцию. Обе поездки в конце закончились исчерпанием топлива."])
    if g=="native-hard":
        lines.extend(["","Основное правило рассматривает замену W9 в начале поездки, пока в памяти до 20 клеток помимо неизвестных и сервисных меток. Обоих ресурсов должно быть меньше 95, хотя бы один запас над показанием датчика должен составлять не более 11 шагов. Требуются три разные точные карты и три разрешимых сочетания карты с фазой. У предлагаемого хода доля сохранённых маршрутов должна превосходить W9 на 0,45 при исходных ресурсах и на 0,10 при усреднении по уменьшенным запасам."])
    lines+=["",f"Наиболее успешное правило совместного генератора выбиралось на 891137703. Фиксация кода, весов и версии предшествовала тестам 891137701 и 891137702. Число изменённых полных траекторий на тестах — {pair['both']['different']}. Для дополнительной квалификации требовалось не менее четырёх добавленных финишей на двух сотнях без проигрыша на отдельной сотне. Двусторонний точный парный p = {pair['both']['exact_sign_p']:.3g}.",
            "","Первые изменения действий и измеренные следующие дальности сохранены отдельно. [Изменённые поездки](effect-cases.json) · [Сводка и пары](overview.json) · [Полная фиксация](freeze.json).",
            "","## Что изменили связи между неизвестными клетками","","Для каждого из 800 отделённых уровней проверен старт. Для первых 50 карт каждого уровня сложности дополнительно проверена позиция после трёх штатных реальных ходов, если поездка продолжалась. Все модели видели одинаковую открытую память, станции, два текущих и два доступных предыдущих показания. Полная исходная геометрия использовалась только для получения проверочных целей.",
            "","| Заполнение | Есть точное заполнение | Точные / все предложения | Ошибка Brier скрытой двери после согласования | Ошибка Brier поворота | Оптимальный первый ход на решаемых состояниях |",
            "|---|---:|---:|---:|---:|---:|"]
    for m,title in (("joint","Совместные плитки"),("independent","Независимые клетки"),("procedural","Процедурная карта")):
        z=val["models"][m];c=z["counts"]
        lines.append(f"| {title} | {c['coverage']}/{c['states']} | {c['exact']}/{c['proposals']} | {z['brier']['exact/door']['mean']:.4f} | {z['brier']['exact/turn']['mean']:.4f} | {c['oracle_opt']}/{c['winnable']} |")
    base=val["models"]["joint"]["counts"]
    lines.extend(["",f"Собственное действие W9 начинало кратчайший полный маршрут в {base['w9_opt']} из {base['winnable']} решаемых состояний. На старте генератор знает фазу расхода исправности. На следующих шагах он усредняет обе фазы, а фактическое лучшее действие в таблице рассчитано для истинной фазы поездки."])
    lines.extend(["","При отдельной проверке сохранённых карт открытые клетки, недостижимые от текущей позиции, встречались в следующем числе образцов (все предложения / точные по датчикам)."])
    for m,title in (("joint","Совместные плитки"),("independent","Независимые клетки"),("procedural","Процедурная карта")):
        c=val["models"][m]["counts"]
        lines.append(f"{title} — {c.get('disconnected_raw',0)} из {c['stored_proposals']} / {c.get('disconnected_exact',0)} из {c['stored_matches']}.")
    lines.extend(["","Второй расчёт прочитал каждую сохранённую сетку символов, восстановил допустимые рёбра, проверил стены, сервисные метки и показания. [Координаты недостижимых клеток и охват](grid-audit.json)."])
    for control,title in (("independent","факторизованным контролем"),("procedural","процедурным контролем")):
        z=comp["held_geometry"][control];p=z["counts"];bp=z["brier"]["conditioned/door"]
        cr=comp["physical"][primary+"|"+control+"/"+g]["both"]
        lines+=["",f"В сравнении с {title} совместная модель выбирала истинно оптимальное действие дополнительно в {p['opt_gain']} случаях и теряла его в {p['opt_loss']}. Парная разница Brier скрытой двери на общих точных заполнениях {bp['joint_minus_control_brier']:+.5f}, 95%-й интервал по геометриям от {bp['geometry_bootstrap_95'][0]:+.5f} до {bp['geometry_bootstrap_95'][1]:+.5f}. На полных поездках при одинаковом выбранном правиле это дало +{cr['gains']}/−{cr['losses']} финишей."]
    lines+=["","В таблице оптимальность означает принадлежность к множеству первых движений самого быстрого физически возможного маршрута до B. Оценивается рекомендация по распределению времени целой цепи, при отсутствии подходящей карты применяется W9. Для Brier меньшее значение лучше. Дверь — неизвестная клетка между соседними нечётными узлами решётки. Поворот — совместно открытые выходы на восток и юг у неизвестного узла. В сопоставленной разнице ошибки учитываются только состояния, в которых оба варианта нашли точные заполнения. [Все показатели](validation-summary.json) · [Парные оценки и интервалы](comparisons.json) · [Положительные примеры и контрпримеры](geometry-cases.json).",
          "","## Как обучалась и выбиралась карта","",
          f"Из 16 000 переданных геометрий по устойчивому хешу отобрано {train['training_geometries']} для обучения и {train['validation_geometries']} для внутренней проверки. Из {train['tile_count']} учебных плиток получены сглаженные условные вероятности шестнадцати конфигураций блока 2×2 по окружающим клеткам. Во внутренней проверке при полном окружении и известном семействе логарифмическая ошибка плитки составила {train['validation_patch_nll']:.3f}, а у распределения по одному семейству — {train['independent_prior_joint_nll']:.3f}. Отдельная голова предсказывает семейство по штатному наблюдению, точность на внутренних примерах {train['validation_accuracy']:.1%}. В заездах метка семейства скрыта.",
          "","Совместный вариант последовательно рисует целые 2×2 плитки в перемешанном порядке. Наблюдаемая часть текущей плитки фиксируется. Условная таблица учитывает до восьми уже установленных соседей, завершающий проход обновляет плитки по двенадцати соседним клеткам. Контроль использует ту же выученную таблицу с теми же известными клетками и путями-свидетелями, затем выбирает каждую неизвестную клетку независимо из её условной маргинальной вероятности. Общая для обоих вариантов связующая процедура сохраняет все обязательные проезды, соединяет нечётные узлы и соблюдает выбранную по обучению плотность дверей. Таким образом, после общей геометрической процедуры у контроля тоже имеются зависимости.",
          "","Каждый из трёх вариантов получает ровно 128 целых предложений на снимок. Семейство и возможные свидетели путей к F/R выбираются с одинаковым воспроизводимым числом. Стены памяти, расположения сервисов и координата B сохраняются буквально. Голосовать могут только различные карты, на которых измеренные расстояния до ближайших F/R совпали у текущего и доступного предыдущего положения. Процедурный контроль использует ранее опубликованные достройки деревьев, циклов и комнат. [Веса и ход обучения](training.json) · [Фиксация генератора](layout-seal.json) · [План](plan.md).",
          "","## Полный маршрут и фактический исход","",
          "Каждая подходящая карта рассматривается как целый гипотетический уровень. Для первой дуги учитываются полный допустимый путь через возможные F/R до B, остаток второго ресурса при пополнении и фаза следующего списания исправности. Оцениваются существование финиша, устойчивость при уменьшении запасов и минимальное число реальных шагов. На старте известна фаза 0, позднее контроллер рассматривает обе фазы. Ранжирование применяется только при достаточном согласованном наборе карт.",
          "",f"Общая для трёх способов достройки функция преимущества дополнительно обучалась по {head['states']} тренировочным геометриям. Каждое допустимое первое движение было отдельным физическим продолжением того же настоящего префикса, после единственного вмешательства действовала W9. Всего получено {project['counts']['terminal_directions']} терминальных продолжений, проверено {project['counts']['terminal_actions']} реальных действий от A. Относительно исходного движения W9 среди разных альтернатив зарегистрированы {head['distinct_branch_contrasts'].get('1',0)} спасений и {head['distinct_branch_contrasts'].get('-1',0)} потерь. [Отбор и параметры](decision-plan.md) · [Веса правила](return-head.json).",
          "",f"На {small['maps']} малых картах независимый полный перебор в пространстве позиция–топливо–исправность–фаза подтвердил все {small['action_queries']} сроков либо недостижимостей первых направлений. Из реальных сгенерированных карт отдельно проверены {sum(ws.values())} полных задач независимым поиском по клеткам. Достигнут выход в {ws.get('reached',0)}, доказана недостижимость в {ws.get('unreachable',0)}, исчерпан бюджет в {ws.get('budget',0)}. Внешний контроллер повторил {api['native_actions']} действий в {api['finished_episodes']} контрольных поездках. [Малые случаи](fastest-audit.json) · [Проверенные карты и пути](real-witnesses.json) · [Проверка физики](audit.json) · [Публичный интерфейс](api-audit.json).",
          "","## Воспроизведение","",f"В трёх свежих сотнях отсутствуют пересечения с {project['prior_fingerprints']} ранее зарегистрированными геометриями или друг с другом. Исходные I–III не открывались. Вывод относится к прямоугольным H1–H4 с внешней стеной, двумя F и двумя R, исходной W9 и периодом 2. [Геометрические банки и их SHA](banks.json) · [Версии и зависимости](environment.json).",
          "","```python","from importlib import import_module",'model = import_module("results.RL90-2steps.inpainting.conditioned-layouts.controller").load()',
          "scores = model.scores(view)  # предыдущие измерения обновляются автоматически",
          "scores = model.scores(view, previous)  # два фактических числа переданы явно","```","",
          "Восемь выходов соответствуют N, E, S, W, NE, SE, SW, NW, используется первый максимум. На старте история очищается. Для получения образцов без контроллера используйте worlds.infer(view, previous, \"joint\", 128, save=True). Каталог Diplom с W9, исходниками полной цепи и банком шаблонов survey/paths.bin задаётся через DIPLOM_ROOT. Собственные веса находятся рядом с контроллером. Компиляция Windows x64 выполняется командой build.cmd.",
          "","Скрипт unpack.py проверяет CRC и распаковывает raw.zip с индивидуальными наблюдениями и действиями, а также training-inputs.zip с 16 000+800 первичными картами. Скрипт reproduce.py выполняет исследовательскую команду с этими локальными картами. Порядок операций — train.py, density.py, returns.py, fit_returns.py, lock.py fit, validation.py и physical.py pick, затем lock.py freeze, physical.py hold-1 и physical.py hold-2, real_witnesses.py, audit.py, verify_api.py, comparisons.py. Готовые индивидуальные файлы читаются при повторном запуске. Для полностью нового замера физики используйте чистую рабочую копию с исходниками, весами и заморозками. [Контрольные суммы компонентов](manifest.json)."]
    return "\n".join(lines)+"\n"

def main():
    fr=read(HERE/"freeze.json");primary=fr["primary"];res={s:read(HERE/(s+"-summary.json")) for s in STAGES}
    deltas=[res[s]["modes"][primary]["outcomes"].get("SUCCESS",0)-res[s]["modes"]["wave9"]["outcomes"].get("SUCCESS",0) for s in STAGES[1:]]
    obj=dict(primary=primary,qualified=sum(deltas)>=4 and min(deltas)>=0,net=deltas,physical={s:r["modes"] for s,r in res.items()},
        pairs={s:{k:v for k,v in r["pairs"].items() if k.endswith("|wave9")} for s,r in res.items()})
    write(HERE/"overview.json",obj)
    write(HERE/"environment.json",dict(python=sys.version,numpy=version("numpy"),torch=version("torch"),platform=platform.platform(),
          training_device="CPU",threads=1,compiler="MSVC 14.29.30133 x64 /O2 /EHsc /std:c++17 /LD",parent_digests=fr["parents"]))
    dest=HERE/"release";dest.mkdir(exist_ok=True)
    for k in FILES:shutil.copy2(HERE/k,dest/k)
    (dest/"README.md").write_text(report(obj),encoding="utf8")
    pairs=[(p.relative_to(HERE).as_posix(),p) for folder in ("terminal","return-fields","validation",*("trips-"+s for s in STAGES)) for p in (HERE/folder).glob("*.json")]
    zip_files(dest/"raw.zip",pairs);inputs=[("fresh/"+p.name,p) for p in FRESH.glob("*.jsonl")];zip_files(dest/"training-inputs.zip",inputs)
    hashes={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name not in ("manifest.json","complete.zip")}
    write(dest/"manifest.json",dict(files=hashes,training_files=len(inputs),raw_files=len(pairs),freeze=sha(dest/"freeze.json")))
    for t in re.findall(r"\[[^\]]+\]\(([^)]+)\)",(dest/"README.md").read_text(encoding="utf8")):assert (dest/t).is_file(),t
    zip_files(dest/"complete.zip",[(k,dest/k) for k in (*hashes,"manifest.json")]);print("release",len(hashes),len(pairs),sha(dest/"raw.zip"),sha(dest/"complete.zip"),flush=True)
if __name__=="__main__":main()
