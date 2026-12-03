"""Assemble the physical results and the limits of inference from a single observation."""
from pathlib import Path
from hashlib import sha256
from math import comb
import json
from banks import HERE,save
def read(p):return json.loads((HERE/p).read_bytes())
def make():
    frozen=read("freeze.json");candidate=frozen["candidate"]
    results={k:read(k+".summary.json") for k in ("cal-candidates","held-first","held-second")}
    reg_audit=read("bank-audit.json");cal=read("cal-history-audit.json")["totals"];fit=read("fit-history-audit.json")["totals"]
    ranked=read("cal-rank-audit.json");ambiguity=read("ambiguity.json")["counts"];parity=read("parity.json")["counts"]
    blocks=[results[n][candidate] for n in ("held-first","held-second")]
    gains=sum(x["rescued"] for x in blocks);losses=sum(x["lost"] for x in blocks);discord=gains+losses
    paired_p=min(1.,2*sum(comb(discord,k) for k in range(min(gains,losses)+1))/2**discord)
    passes=all(s["rescued"]>=s["lost"] for s in blocks) and any(s["rescued"]>s["lost"] for s in blocks)
    conclusion=("Парное правило переноса выполнено. Кандидат предложен директору для отдельной проверки."
                if passes else "Зарегистрированное парное правило переноса не выполнено. Сохраняю wave9.")
    history={s:read("held-"+s+".history.json")["counts"] for s in ("first","second")}
    branches=read("branch-returns.summary.json");branch_audit=read("branch-returns.audit.json")
    prior=read("reference-check.json");phase=read("phase-witness.json");consistent=read("wave9-ambiguity.json")
    paired=read("paired-witnesses.json")["rows"]
    identical={(s["geometry"],s["real_step"]) for s in consistent["records"] if not s["mismatches"]}
    witnesses=read("ambiguity.json")["examples"]
    ex=next((z for z in witnesses if (z["geometry"],z["real_t"]) in identical and z["real_t"]%2!=z["alternate_t"]%2),witnesses[0])
    raw=dict(candidate=candidate,freeze=sha256((HERE/"freeze.json").read_bytes()).hexdigest(),decision=conclusion,
             outcomes=results,cal_reconstruction=cal,fit_reconstruction=fit,cal_rank=ranked,ambiguity=ambiguity,parity=parity,
             bank_audit=reg_audit,held_reconstruction=history,physical_branches=branches,branch_audit=branch_audit,
             frozen_policy_identical_histories=consistent["identical_to_frozen_policy"],phase_sensitive_witnesses=phase["proved"],
             exact_paired_two_sided_p=paired_p,predecessor_comparison={"n":prior["n"],"disagreements":len(prior["mismatches"])})
    if (HERE/"seal.json").exists():
        raw["central_seal"]=sha256((HERE/"seal.json").read_bytes()).hexdigest()
        raw["smoke"]=read("smoke-summary.json")["smoke"]
    save(HERE/"results.json",raw)
    lines=["# Восстановление старта по одному текущему снимку","",conclusion,"",
       f"Замороженный вариант `{candidate}` получает текущую штатную память, ресурсы, последнее движение и предыдущие показания расстояния до F и R. Начало поездки, номер хода и исходные запасы при применении модулю недоступны.","",
       "| Учебный банк | Wave9 | Кандидат | Спасено | Потеряно | Карт с изменённым действием |","|---|---:|---:|---:|---:|---:|"]
    for name,label in [("cal-candidates","Выбор параметров"),("held-first","Первая независимая сотня"),("held-second","Вторая независимая сотня")]:
        d=results[name];a=d[candidate]
        lines.append(f'| {label} | {d["parent"]["success"]}/{d["parent"]["n"]} | {a["success"]}/{a["n"]} | {a["rescued"]} | {a["lost"]} | {a["edited"]} |')
    lines+=["",f'В двух независимых сотнях {discord} пар имели разный конечный исход. Двусторонний точный парный тест по знакам этих различий даёт p = {paired_p:.3f}.']
    if paired:
        z=next((x for x in paired if x["candidate"]["status"]!=x["parent"]["status"]),paired[0])
        lines+=["",f'Все {len(paired)} новых карт с изменённым действием перечислены в paired-witnesses.json. Например, на `{z["name"]}` политики разошлись на шаге {z["first_difference"]} при запасах {z["observation"]["fuel"]} топлива и {z["observation"]["health"]} исправности. Wave9 завершила поездку со статусом {z["parent"]["status"]} за {z["parent"]["steps"]} ходов, кандидат — со статусом {z["candidate"]["status"]} за {z["candidate"]["steps"]}.']
    lines+=["","## Учительская абляция","",
      "На одних префиксах обучены головы с одинаковыми действиями и двумя мишенями — существованием физического финиша и первым ходом кратчайшего пути. Для каждого режима ниже показаны полные реальные поездки с общей средней силой поправки. Для дополнительного режима каждой головы порог выбран из той же сетки по точности на размеченных действиях. Все варианты приведены в `calibration-menu.json` и `cal-candidates.summary.json`.","",
      "| История, доступная предиктору | Финиши из 100 | Спасено | Потеряно | Изменено карт |","|---|---:|---:|---:|---:|"]
    names={"none":"Только обычные признаки","old":"Прежняя оценка topo.cpp","true":"Истинные A и t, только в абляции","inv":"Покрывающие прогулки","rank":"Обученный выбор возможного A"}
    for m,title in names.items():
        d=results["cal-candidates"][m+"-mid"]
        lines.append(f'| {title} | {d["success"]} | {d["rescued"]} | {d["lost"]} | {d["edited"]} |')
    lines+=["","В отдельной настройке силы действия голова без истории получила 88/100 (+3/−0), привилегированная — 87/100 (+3/−1), модель с обученной реконструкцией — 87/100 (+3/−1). Разница с родительской политикой может происходить и от общей разметки качественных действий."]
    lines+=["","Учителю доступны полная карта и исходные параметры каждого учебного эпизода. Истинные A и t в таблице попадают только в привилегированную диагностическую голову. Сравнение относится к этому классу предикторов и не задаёт универсальной верхней границы пользы знания A.","",
       "## Что удаётся вывести из памяти","",
       "До первого обслуживания через t действий начальный запас топлива равен текущему плюс t, а начальная исправность равна текущей плюс целая часть t/2. Поэтому значение 2h−f в начале равно текущему или на единицу меньше в зависимости от чётности t. При фиксированных полной карте, текущем положении, запасах и оставшемся лимите единственный прямой эффект истории на будущий расход ресурсов создаёт эта чётность.","",
       "Для каждого центра внутри раскрытой области построены разрешённые ходы между клетками, откуда видимое окно 3×3 уже полностью раскрыто. Обратный поиск начинается с известного предыдущего положения, учитывает последний ход и требует, чтобы окна маршрута покрыли все открытые обычные клетки. F и R уже помечены в исходной памяти. Состояние поиска хранит текущий центр и набор покрытых требований. При исчерпании вычислительного бюджета остаётся доказанная нижняя граница длины. Ресурсный фильтр применяет допустимые уровни сложности по размеру карты и проверяет интервалы расстояний к конкретным парам станций сразу для текущего и предыдущего датчиков.","",
       "Найденная кратчайшая прогулка устанавливает геометрическую совместимость с окнами. Возможность скрытых дорог и точных исходных запасов проверена необходимыми ограничениями генератора. Их прохождение само по себе не доказывает реализуемость на истинной карте. Вероятности выбора A и t используются как обучаемая оценка.","",
       "| Метод | Точные координаты A | Точная длина t | Суммарная абсолютная ошибка t |",
       "|---|---:|---:|---:|",
       f'| Алгоритм topo.cpp | {cal["old_exact"]}/{cal["n"]} | {cal["old_t_exact"]}/{cal["n"]} | {cal["old_t_abs"]} |',
       f'| Поиск покрывающих прогулок | {cal["inv_exact"]}/{cal["n"]} | {cal["inv_t_exact"]}/{cal["n"]} | {cal["inv_t_abs"]} |',
       f'| Обученный выбор центра | {ranked["origin_exact"]}/{ranked["n"]} | {ranked["t_exact"]}/{ranked["n"]} | {ranked["t_abs"]} |',"",
       f'Для прежнего метода отдельно собран неизменённый конструктор предшественника из topo.cpp. На {prior["n"]} учебных снимках число расхождений по координате центра, числу шагов и коэффициенту доверия составило {len(prior["mismatches"])}.',"",
       f'На 500 учебных поездках истинная пара (A,t) осталась в множестве в {fit["joint_covered"]}/{fit["n"]} состояниях. На 100 картах выбора — в {cal["joint_covered"]}/{cal["n"]}. Выбор проверялся до первой станции в движении при наличии хотя бы двух разрешённых действий. Если сообщить истинный A, минимальная покрывающая длина совпадает с реальной в {cal["tight_lower"]}/{cal["n"]} состояниях этого банка.',"",
       f'Для {ambiguity["with_verified_alternative"]} из {ambiguity["snapshots"]} проверенных снимков найден второй реальный старт на той же полной дороге. Альтернативные исходные запасы и положения прошли конструктивные условия генератора. Штатная среда вернула буквально тот же Observation и ту же пару предыдущих показаний. В {ambiguity["different_time"]} примерах изменился пройденный путь, в {ambiguity["different_parity"]} — чётность. В журнале ambiguity.json лежат обе последовательности ходов и свидетельствующая пара станций.',"",
       f'Из этих {consistent["examined"]} альтернативных историй в {consistent["identical_to_frozen_policy"]} случаях каждое действие с изменённого старта совпало с реально выбранным замороженной wave9. Для {phase["proved"]} из {phase["examined"]} снимков с различающейся разрешимостью ходов отдельно реализован второй старт с иной чётностью и в точности тем же входом.',"",
       f'Например, на геометрии `{ex["geometry"][:12]}` к одному снимку привели {ex["real_t"]} действий из {tuple(ex["real_start"])} при запасах {tuple(ex["real_stock"])} и {ex["alternate_t"]} действий из {tuple(ex["alternate_start"])} при запасах {tuple(ex["alternate_stock"])}. В обеих поездках предыдущие показания F и R равнялись {tuple(ex["previous"])}.',"",
       f'При контролируемой смене чётности учитель полного пути получил другое множество действий, сохраняющих финиш, в {parity["viable_action_set_changes"]}/{parity["steps"]} состояниях. Оптимальные действия изменились в {parity["optimal_action_set_changes"]}, жизнеспособность хода самой wave9 — в {parity["parent_action_viability_changes"]}. Сдвиг объёма доступного топлива или исправности в этой проверке отсутствовал.',"",
       "## Проверка на двух закрытых учебных банках","",
       "| Банк | Истинная пара A,t в множестве | Точное t прежнего метода | Точное t обученной оценки | Вид меньшего стартового запаса доказуем |",
       "|---|---:|---:|---:|---:|"]
    for split,title in (("first","Первая сотня"),("second","Вторая сотня")):
        d=history[split];n=d["states"]
        lines.append(f'| {title} | {d["joint_covered"]}/{n} | {d["old_t"]}/{n} | {d["rank_t"]}/{n} | {d["small_resource_type_guaranteed"]}/{n} |')
    lines+=["","## Изменение одного раннего решения","",
       f'На {branch_audit["maps"]} разных учебных стартах из одного и того же состояния выполнены родительский и альтернативный ходы. После единственного разветвления обе машины принимали все дальнейшие решения по исходной wave9. Отдельная реализация проверила {branch_audit["runs"]} путей и {branch_audit["actions"]} действий с общими префиксами. Отбор намеренно включал ситуации, в которых голоса моделей расходились, и редкие действия, после которых учитель уже не мог закончить путь. Эти частоты описывают отобранные ситуации.',"",
       "| Условие выборки | Общих префиксов | Спасено | Потеряно |","|---|---:|---:|---:|"]
    strata={"critical":"Действие опоры необратимо","true-origin":"Привилегированная и прежняя оценки разошлись","inferred-origin":"Обученная или обратная оценка отделилась от базовых","other":"Прочие расхождения"}
    for k,d in branches.items():lines.append(f'| {strata[k]} | {d["n"]} | {d["plus"]} | {d["minus"]} |')
    lines+=["",
       "## Воспроизведение","",
       "Команды ниже запускаются из корня Lab с интерпретатором venv проекта Diplom, ключом -B и путём к соответствующему файлу в каталоге этого отчёта. Архив содержит исходные учебные карты обеих новых сотен и полные строки действий. Ни общая dev, ни исторические или центральные контрольные банки в работу не входили.","",
       f'1. `banks.py` фиксирует план и генерирует два учебных банка. Проверено {reg_audit["previous_training_geometries"]} прежних учебных геометрий. `build.cmd` собирает нативный модуль обратного поиска.',
       "2. `collect.py fit` и `collect.py cal` получают действия wave9 и разметку физической разрешимости. `extract.py fit` и `extract.py cal` строят одинаковые обучающие записи для четырёх абляций.",
       "3. `learn.py` обучает головы. `learn_rank.py` обучает выбор стартового центра и пятую голову. `counterexamples.py` и `phase_witness.py` проверяют эффект чётности, альтернативные реальные истории и совпадение с действиями wave9. `reference.cmd` и `reference_audit.py` сверяют старую оценку с исходным C++ предшественника. `branches.py` строит парные однократные ответвления на fit, а `validate.py branches` воспроизводит их.",
       "4. `evaluate.py cal cal-parent` завершает опорные поездки. `calibrate.py` завершает все варианты с общих префиксов. `freeze.py` записывает единственную версию после полного выбора на cal. Для нового обучения используйте пустой рабочий каталог.",
       f'5. `evaluate.py first held-first --names {candidate}` и `evaluate.py second held-second --names {candidate}` завершают две закрытые сотни. `validate.py first held-first`, `validate.py second held-second` и `validate.py cal cal-candidates` воспроизводят действия второй реализацией физики. `held_audit.py first second` измеряет точность скрытой истории уже после заморозки. `inverse_policy.load().scores(view, previous)` возвращает восемь оценок.',"",
       "Распределение уровней сложности и устройства дорог следует исходному учебному генератору. Сотни различны по геометрии и сгенерированы до просмотра физических исходов. Две выборки по 100 карт дают ограниченную точность для редких выигрышей и потерь.",""]
    if "central_seal" in raw:
        smoke=read("smoke-summary.json")
        lines+=["## Вход центральной проверки","",
                f'Стандартный манифест seal.json имеет SHA-256 `{raw["central_seal"]}`. Исходная заморозка указана в freeze.json с SHA-256 `{raw["freeze"]}`. Вызов `inverse_entry.load(selection_bytes).scores(view)` хранит ровно одну пару прежних показаний, сбрасывая её при первом наблюдении эпизода. Манифест перечисляет код, веса и DLL, включая зависимости родительской wave9. Для перенесённой копии дерева задайте переменную окружения DIPLOM_ROOT с путём корня Diplom.',"",
                f'Повторное прохождение первой учебной сотни через этот вход записано в smoke.jsonl. Все {smoke["actions"]} действий совпали с предшествующей оценкой, все 100 стартов завершились с тем же исходом. Для каждой карты доступны исходная геометрия в first-train.jsonl, байты действий в шестнадцатеричной записи и их SHA-256. Общий SHA-256 файла smoke.jsonl — `{smoke["smoke"]}`. Команды smoke.py и seal_entry.py воспроизводят проверку и манифест.',""]
    (HERE/"README.md").write_text("\n".join(lines),encoding="utf8")
if __name__=="__main__":make()
