from common import HERE,RUN,read,write,sha
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import json
import shutil
import platform
import re
import sys
from importlib.metadata import version

STAGES=("pick","hold-1","hold-2")
FILES=("common.py","controller.py","features.py","graph.py","messages.cpp","messages.dll","build.cmd","data.py","banks.py",
       "learn_edges.py","fit.py","lock.py","physical.py","audit.py","verify_api.py","check_graph.py","causal_example.py",
       "fresh_direction.py","uncertainty.py","unpack.py","release.py","environment.json","terminal.py","terminal-plan.md","terminal-selection.json",
       "terminal-summary.json","single_pick.py","single-pick.json","gate_diagnostics.py","gate-cases.json","gate-diagnostics.json","verify_readout.py","readout-audit.json","plan.md","examples.json","excluded-geometry.txt","banks.json",
       "pick.jsonl","hold-1.jsonl","hold-2.jsonl","edges.json","weights.npz","pick-lock.json","freeze.json","graph-audit.json",
       "causal-example.json","direction.json","direction-test.npz","pick-summary.json","hold-1-summary.json","hold-2-summary.json",
       "fresh-direction.json","hold-1-direction.npz","hold-2-direction.npz","api-audit.json","audit.json","effect-cases.json","uncertainty.json")

def zipped(path,files):
    with ZipFile(path,"w") as archive:
        for name,data in sorted(files,key=lambda x:x[0]):
            info=ZipInfo(name,date_time=(1980,1,1,0,0,0));archive.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=6)
    with ZipFile(path) as archive:assert archive.testzip() is None

def document():
    fr=read(HERE/"freeze.json");winner=fr["primary"];direction=read(HERE/"direction.json");fresh=read(HERE/"fresh-direction.json")
    phys={stage:read(HERE/(stage+"-summary.json")) for stage in STAGES};unc=read(HERE/"uncertainty.json");audit=read(HERE/"audit.json")
    api=read(HERE/"api-audit.json");gr=read(HERE/"graph-audit.json")["counts"];edge=read(HERE/"edges.json");cases=read(HERE/"effect-cases.json")
    modes=list(dict.fromkeys(["wave9",winner,*fr["matched"],*fr["independent"],*fr["fixed_gate_control"]]))
    def success(stage,mode):return phys[stage]["modes"][mode]["outcomes"].get("SUCCESS",0)
    def pair(stage,mode):
        if mode=="wave9":return "—"
        p=phys[stage]["pairs"][mode+"|wave9"];return f"+{len(p['gains'])}/−{len(p['losses'])}"
    lines=["# Направление к станции по длине пути","",
        f"Замороженная версия `{winner}` завершила **{success('hold-1',winner)}/100 и {success('hold-2',winner)}/100** исходных поездок. W9 завершила {success('hold-1','wave9')}/100 и {success('hold-2','wave9')}/100. Парные изменения составили {pair('hold-1',winner)} и {pair('hold-2',winner)}. Параметры и порог были зафиксированы до вычисления исходов этих двух сотен.","",
        "## Полные поездки","",
        "Каждая строка представляет самостоятельные поездки от A до B либо физического отказа. В столбцах пар указано число спасённых и потерянных финишей относительно W9. Подбор и оба контрольных банка содержат по 25 карт H1, H2, H3 и H4 с первоначальными запасами и расходом исправности на каждом втором ходе.","",
        "| Политика | Подбор 603 | Банк 601 | Пары | Банк 602 | Пары |","|---|---:|---:|---:|---:|---:|"]
    for m in modes:lines.append(f"| `{m}` | {success('pick',m)} | {success('hold-1',m)} | {pair('hold-1',m)} | {success('hold-2',m)} | {pair('hold-2',m)} |")
    lines+=["",f"Полные seed — 891136603 для подбора, 891136601 и 891136602 для переноса. Всего исключены {audit['excluded']:,} прежних геометрий, три сотни не пересекаются между собой. Общий парный результат на 200 геометриях — {unc['physical']['combined']['net']:+d} финишей, двухсторонний точный парный p = {unc['physical']['combined']['exact_paired_sign_p']:.3g}. Два блока одного генератора ограничивают вывод о переносе на другие семейства. Целевые I–III не открывались.",
            "", "### Изменения на маршруте","",
            "| Банк | Изменённые поездки | Вмешательства | Первой F | Первой R | Без станции | Обе станции |","|---|---:|---:|---:|---:|---:|---:|"]
    for stage in STAGES:
        for m in ("wave9",winner):
            z=phys[stage]["modes"][m];first=z["first"]
            lines.append(f"| {stage}, `{m}` | {z['changed']} | {z['interventions']} | {first.get('F',0)} | {first.get('R',0)} | {first.get('none',0)} | {z['both']} |")
    lines+=["","Для каждого первого расхождения сохранены позиция, момент, запасы, оба предыдущих и текущих показания, обе физически измеренные следующие дальности и конечный исход. [Первые расхождения](effect-cases.json) · [Проверка по семействам](audit.json).",
            "","## Что дала связность","","Для каждого наблюдения и допустимого движения цель обучения — изменение измерения до ближайшей станции данного типа за один физический шаг. Таблица считает случаи, где было не менее двух допустимых действий и хотя бы один сокращающий ход. В качестве ответа выбирается направление с максимальной оценкой вероятности сокращения с малым штрафом за увеличение. Расстояние до F и до R оценивается раздельно. W9 выбирает действие с целью доехать до B и может в этот момент идти к другой станции.",
            "","| Геометрии | Датчик | Наблюдения | Обученные рёбра | Без рёбер | Равные веса | W9 |","|---|---|---:|---:|---:|---:|---:|"]
    for name,measure in (("144 учебных, отдельно",direction["metrics"]),("100 новых, 601",fresh["hold-1"]["metrics"]),("100 новых, 602",fresh["hold-2"]["metrics"])):
        for t in "FR":
            k=t+"/choice";cc=measure["connected"][k]
            lines.append(f"| {name} | {t} | {cc['states']} | {cc['correct']} | {measure['disconnected'][k]['correct']} | {measure['uniform'][k]['correct']} | {cc['w9_correct']} |")
    lines+=["","Три головы обучены отдельно на тех же состояниях с одинаковой архитектурой, инициализацией, перестановками мини-пакетов и выбором эпохи по отложенной ошибке. Для контроля без рёбер входные сообщения заменены нулями. Контроль равных весов использует тот же граф и единичные обучаемые множители. Дополнительные вмешательства при фиксированных весах поворачивают сообщения между допустимыми направлениями или убирают прошлое показание датчика. На новых банках метки вычислены после записи полных маршрутов W9 и одинаковы для всех вариантов. [Учебная проверка](direction.json) · [Свежие проверки и абляции](fresh-direction.json) · [Парная неопределённость](uncertainty.json).",
            "","В синтетической паре полей память открыта целиком. Показания датчиков, местное окно и все входы головы без рёбер совпадают. Одна дальняя стена закрывает восточную либо западную ветвь. Связная модель выбрала восток и запад соответственно, контроль выбрал запад оба раза. [Два поля и вероятности](causal-example.json).",
            "","## Модель и границы","",
            "Каждая из двух волн начинает в двух известных станциях одного вида. Сообщение приходит к текущей позиции ровно через число ходов, записанное в её датчике. Отдельный канал у каждой из восьми первых дуг. Переход умножает сумму допустимых продолжений на обученный вес ребра. Стены, заблокированные диагонали, мгновенный разворот и преждевременное попадание на одноимённую станцию исключены. Если открытая часть карты уже даёт более короткий путь из текущей или предыдущей позиции, соответствующий суффикс исключается.",
            "",f"Семь коэффициентов были подобраны непосредственно внутри переходов по {edge['samples']} учебным состояниям. Средняя отрицательная логарифмическая вероятность множества сокращающих ходов изменилась с {edge['history'][0]['loss']:.4f} при равных весах до {edge['history'][-1]['loss']:.4f}. Учитываются диагональ, чётность двух координат неизвестной конечной клетки, неизвестные боковые клетки, переход между неизвестными клетками и вход в неизвестную по диагонали. Итоговый вес — четверть экспоненты суммы соответствующих коэффициентов. [Веса и ход подбора](edges.json).",
            "","Точная глубина ограничена 32 ходами. Положительная сумма описывает возможные неповорачивающие сразу назад маршруты на оптимистическом графе. Она допускает более длинные петли и совместно несовместимые предположения о скрытых клетках. Числовое сообщение служит признаком для классификатора. Границы поля предполагаются стенами, как в использованных банках H1–H4. Во всех трёх вариантах полносвязная сеть с двумя скрытыми слоями на 64 и 40 элементов обучена на наблюдениях с двумя F и двумя R.",
            "","Управление сохраняет W9 в качестве исходной политики. Вмешательство требует близкого предела топлива или исправности и оптимистически недостижимого за этот запас B. Допустимые пороги заранее перечислены в controller.py. При наличии реального предыдущего замера точное изменение при обратном ходе одинаково доступно всем вариантам. В строках proof при нулевом запасе сверх измеренного пути вмешательство требует отсутствия маршрута выбранного W9 направления. У контроля без рёбер такое условие не срабатывает. Три модели также всегда сравниваются на одинаковом вероятностном правиле both2 и с независимо подобранными порогами.",
            "","## Данные и воспроизведение","",
            "Использованы 398 записанных до конца поездок W9 и по двадцать первых физических ходов на 1202 дополнительных тренировочных геометриях E-0016 (короче при окончании эпизода). Первые 398 включают ранее отобранные высокорисковые карты. Хеш геометрии делит материал на 1287 учебных, 169 валидационных и 144 проверочных карт. Стадии модели получили 11 652, 1526 и 1279 наблюдений соответственно. Дополнительные два физических банка также исключают все прежние зарегистрированные геометрии. [План](plan.md) · [Состав данных](examples.json) · [Банки](banks.json) · [Заморозка](freeze.json).",
            "",f"Независимое целочисленное воспроизведение проверило {audit['counts']['verified_training_samples']} тренировочных состояний, {audit['counts']['verified_fresh_direction_states']} состояний на новых банках и все уникальные физические маршруты. На {gr['tiny_boards']} малых досках независимое полное перечисление подтвердило {gr['exhaustive_direction_scores']} направленных числовых оценок. Повторный заезд через внешний интерфейс воспроизвёл все {api['counts']['finished_episodes']} отложенных поездок выбранной версии. [Проверка физики](audit.json) · [Проверка графа](graph-audit.json) · [Проверка API](api-audit.json).",
            "","Штатный вход в установленном проекте Diplom","",
            "```python","from importlib import import_module",'model = import_module("results.RL90-2steps.messages.gauge-message.controller").load()',
            "scores = model.scores(view)  # история двух чисел обновится автоматически",
            "scores = model.scores(view, previous)  # два числа переданы явно",
            'prob, mass = model.forecast(view, previous, ("connected",))["connected"]',
            "p_fuel_down, p_repair_down = prob[:, :, 2]","```","",
            "Выход — восемь оценок в порядке N, E, S, W, NE, SE, SW, NW, берётся первый максимум. На старте пара сбрасывается. Веса сообщений лежат рядом с controller.py в edges.json, веса классификаторов — в weights.npz. Базовая W9 и физика загружаются из проекта Diplom, путь можно задать через DIPLOM_ROOT. Для пересоздания исключений в копии вне Lab доступен CODEX_LAB_ROOT.",
            "","Для воспроизведения под Windows с Python окружения Diplom распакуйте записи командой `python -B unpack.py`. Из каталога материалов последовательно запускались `data.py`, `learn_edges.py`, `fit.py`, `check_graph.py`, `causal_example.py`, `lock.py pick`, `physical.py pick`, `lock.py freeze`, `physical.py hold-1`, `physical.py hold-2`, `fresh_direction.py`, `audit.py`, `verify_api.py` и `uncertainty.py`. При необходимости исходник messages.cpp собирается build.cmd для MSVC x64. Для Linux возможна сборка `c++ -O2 -std=c++17 -shared -fPIC messages.cpp -o libmessages.so` в отдельном каталоге без Windows DLL. Публикуемые измерения выполнены под Windows x64. Готовые поездки читаются из проверенного архива, для нового физического расчёта используйте чистую рабочую копию без каталогов trips-*."]
    terminal=read(HERE/"terminal-summary.json");comparison=terminal["pairs"]["disconnected/different"]
    outcomes=terminal["outcomes"];gate=read(HERE/"gate-diagnostics.json")["stages"]
    inserted=["### Что произошло на разветвлениях","","На 96 тренировочных геометриях по отдельному предварительному правилу выбран один момент, когда политики разошлись. От одного и того же префикса каждая выполняла только свой первый ход. Дальше до физического исхода во всех ветвях действовала W9.",
          "",f"Всего прошло {terminal['counts']['distinct_complete_routes']} различных полных маршрутов. Из 96 случаев итог после первого хода связной головы — {outcomes['connected'].get('SUCCESS',0)} финишей, несвязной — {outcomes['disconnected'].get('SUCCESS',0)}, исходной W9 — {outcomes['wave9'].get('SUCCESS',0)}. В {comparison['states']} точках со своими разными действиями связь улучшила направление {comparison['direction_gains']} раз и ухудшила {comparison['direction_losses']} раз. Она спасла {comparison.get('gains',0)} и потеряла {comparison.get('losses',0)} полных финишей относительно несвязной головы. Выбор точек основан на публичном расхождении действий. Этот срез концентрируется на трудных решениях. [Регистрация](terminal-plan.md) · [Отбор](terminal-selection.json) · [Терминальные результаты](terminal-summary.json).",
          "","На первых расхождениях вероятностного правила `connected/both2` обе контрольные сотни дают следующий разбор по фактическому сокращению необходимого датчика.",
          "","| Банк | Расхождения | Сократил только W9 | Сократила только модель | Сократили оба | Ни один | Потерянные финиши | Спасённые финиши |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for stage in ("hold-1","hold-2"):
        d=gate[stage].get("connected/both2",{})
        inserted.append(f"| {stage} | {d.get('first_divergences',0)} | {d.get('old_only',0)} | {d.get('new_only',0)} | {d.get('both_down',0)} | {d.get('neither',0)} | {d.get('lost',0)} | {d.get('rescued',0)} |")
    sums=lambda k:sum(gate[s].get("connected/both2",{}).get(k,0) for s in ("hold-1","hold-2"))
    inserted+=["",f"В {sums('lost_new_only')} из {sums('lost')} потерянных финишей уже первый изменённый ход действительно сократил нужную дальность, тогда как ход W9 её не сократил. В {sums('target_F')} из {sums('first_divergences')} случаев вмешательство относилось к топливу. [Первые расхождения](gate-cases.json) · [Сводка по порогам](gate-diagnostics.json).",""]
    single=read(HERE/"single-pick.json")["counts"]
    inserted.extend([f"После основной проверки отдельно переиграна только сотня подбора. Если один раз выполнить первое изменение both2 и далее всегда следовать W9, результат составил {single['one_then_w9']}/100. Многократное вмешательство дало {single['repeat_connected']}/100, исходная W9 — {single['initial_w9']}/100. Среди исходно успешных поездок, потерянных при многократном вмешательстве, {single['baseline_success_restored_by_stopping_after_first']} сохранили финиш при остановке коррекций и {single['baseline_success_lost_after_first_without_further_overrides']} потеряли его уже после одного изменённого хода. Это ретроспективная диагностика на учебном банке. [Записи сравнения](single-pick.json).",""])
    against_w9=terminal["pairs"]["wave9/all"]
    inserted.extend([f"На тех же 96 учебных развилках связная голова приблизила обязательную станцию {outcomes['connected']['improved_gauge']} раз, W9 — {outcomes['wave9']['improved_gauge']} раз. При одинаковом продолжении W9 более частое сокращение дальности дало {against_w9.get('gains',0)} спасённых и {against_w9.get('losses',0)} потерянных поездок.",""])
    matched=unc["matched_active_physical"]
    for kind,title in (("disconnected","отключёнными рёбрами"),("uniform","равными весами рёбер")):
        u=matched[kind]["combined"]
        inserted.append(f"На 200 новых стартах при одинаковом активном правиле both2 модель с обученными рёбрами спасла {u['gains']} и потеряла {u['losses']} финишей относительно модели с {title}. Чистое изменение {u['net']:+d} поездок. Двухсторонний точный парный p = {u['exact_paired_sign_p']:.3g}.")
        inserted.append("")
    index=lines.index("## Что дала связность");lines[index:index]=inserted
    index=lines.index("## Данные и воспроизведение")
    lines[index:index]=[f"На всех {gr['native_observations']:,} исходных наблюдениях с учётом ограничения глубины публичный граф сохранил все {gr['public_labels']:,} истинных сокращающих направлений. Оставались также {gr['additional_public_directions']:,} дополнительных возможностей из-за неизвестных стен и разрешённых обходов. При полном открытии карты сократившее множество совпало с независимой меткой во всех проверках. [Протокол ядра](graph-audit.json).",""]
    total=lambda family:sum(fresh[stage]["metrics"][family][t+"/choice"]["correct"] for stage in ("hold-1","hold-2") for t in "FR")
    den=sum(fresh[stage]["metrics"]["connected"][t+"/choice"]["states"] for stage in ("hold-1","hold-2") for t in "FR")
    index=lines.index("## Модель и границы")
    lines[index:index]=[f"На двух новых банках при сохранении тех же локальных признаков отключение прошлого датчика только в графовом ограничении уменьшило число правильно выбранных направлений с {total('connected')} до {total('without-previous-message')} в {den} оценках F/R. Полное снятие прошлых показаний с графа и головы дало {total('without-previous')}. Это проверка чувствительности фиксированной версии. [Попарные измерения](fresh-direction.json).",""]
    lines.extend(["","Дополнительные проверки воспроизводят `terminal.py`, `single_pick.py`, `gate_diagnostics.py` и `verify_readout.py`. Учебная реализация PyTorch и опубликованный расчёт NumPy выбрали одинаковые направления во всех 2558 проверках каждой из трёх голов. [Сверка численного выхода](readout-audit.json) · [Версии среды и хеши 54 файлов исходной W9](environment.json)."])
    content="\n".join(lines)+"\n"
    return re.sub(r"\b\d{1,3}(?:,\d{3})+\b",lambda m:m.group().replace(","," "),content)

def main():
    dest=HERE/"release";dest.mkdir(exist_ok=True)
    seal=read(RUN/"wave9/seal.json");parent={}
    for key,digest in seal["files"].items():
        if Path(key).suffix.lower() in (".py",".dll",".cpp",".pt",".pth",".npz"):
            assert sha(RUN/"wave9"/key)==digest
            parent[key]=digest
    write(HERE/"environment.json",dict(python=sys.version,system=platform.platform(),architecture=platform.machine(),numpy=version("numpy"),
            torch=version("torch"),training_device="CPU",threads=1,compiler="MSVC x64 14.29.30133, /O2 /std:c++17 /EHsc /LD",
            w9_seal=sha(RUN/"wave9/seal.json"),verified_parent_code_and_model_files=parent))
    for name in FILES:shutil.copy2(HERE/name,dest/name)
    (dest/"README.md").write_text(document(),encoding="utf8")
    for name in re.findall(r"\[[^\]]+\]\(([^)]+)\)",(dest/"README.md").read_text(encoding="utf8")):
        assert (dest/name).is_file(),name
    records=[(p.relative_to(HERE).as_posix(),p.read_bytes()) for folder in ("observations","terminal","single-pick",*("trips-"+s for s in STAGES))
             for p in sorted((HERE/folder).glob("*.json"))]
    zipped(dest/"raw.zip",records)
    files={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name not in ("manifest.json","complete.zip")}
    write(dest/"manifest.json",dict(files=files,raw_records=len(records),raw_sha=sha(dest/"raw.zip"),freeze=sha(dest/"freeze.json")))
    zipped(dest/"complete.zip",[(k,(dest/k).read_bytes()) for k in (*files,"manifest.json")])
    print("release",len(files),len(records),sha(dest/"raw.zip"),sha(dest/"complete.zip"),flush=True)
if __name__=="__main__":main()
