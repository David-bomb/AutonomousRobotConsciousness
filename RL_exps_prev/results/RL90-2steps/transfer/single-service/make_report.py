"""Produce the research handoff from frozen manifests and physical ledgers."""
import json
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).resolve().parent

def get(name):return json.loads((HERE/name).read_bytes())
def textfile(name,body):(HERE/name).write_text(body,encoding="utf8")

def table(file):
    x=get(file+".summary.json")["configs"];r=x["wave4"];s=x["sealed"]
    return [r["success"],s["success"],s["gain"],s["loss"],s["both"],s["direct_F"],s["before_contact_changes"]]

def main():
    cert=get("freeze.json");a=table("sealed-seq2");b=table("sealed-dev")
    warm=get("warm-fuel.summary.json");warm_n=warm["maps"];warm_data=warm["configs"]
    improves=(a[1]>=a[0] and b[1]>=b[0] and (a[1]>a[0] or b[1]>b[0]))
    selected_details={
        "risk-tight.json":"В выбранном контроллере после F действует wave4. После R поправка включается при нуле или одном ходе запаса топлива сверх текущего расстояния до F.",
        "proof-guard.json":"Выбранный контроллер использует обученное ранжирование при доказуемо неразрешимом исходном действии. Прежний контакт проверяется по раскрытым окнам.",
        "combined-sparse-simple.json":"После F выбранная программа использует обученную оценку достижения B при высоком пороге. После R действует специализированная поправка при запасе топлива в ноль или один ход."
    }[cert["candidate"]]
    transfer=("Предлагаю директору центральную проверку кандидата на исторических сотнях." if improves else
              "По заранее установленному правилу сохраняю wave4 как рекомендуемую основную политику.")
    specs=[("fit-branches.jsonl","wave4"),("teacher-branches.jsonl","teacher"),("goal-branches.jsonl","goal")]
    stats={}
    for f,k in specs:
        rr=[json.loads(l) for l in (HERE/f).read_bytes().splitlines()]
        branches=[z for r in rr for z in r["branches"]]
        entry=dict(maps=len(rr),states=len(branches),actions=sum(len(z["outcomes"]) for z in branches),
                   mixed=sum(len({a["status"]=="SUCCESS" for a in z["outcomes"].values()})>1 for z in branches))
        if k=="goal":entry["mixed_direct"]=sum(len({a["only_f_success"] for a in z["outcomes"].values()})>1 for z in branches)
        stats[k]=entry
    allfiles=sorted(p for p in HERE.glob("*.summary.json"))
    runs={}
    for p in allfiles:
        block=json.loads(p.read_bytes())
        if "configs" not in block:continue
        runs[p.name]={"maps":block["maps"],"scores":{n:[s["success"],s["gain"],s["loss"]] for n,s in block["configs"].items()}}
    cases={}
    for bank in ("seq2","dev"):
        rows=[json.loads(l) for l in (HERE/("sealed-"+bank+".jsonl")).read_bytes().splitlines()]
        pairs=[]
        for r in rows:
            base=r["reference"];candidate=r["results"]["sealed"]
            if (base["status"]=="SUCCESS")== (candidate["status"]=="SUCCESS"):continue
            pairs.append(dict(name=r["name"],geometry=r["geometry"],wave4=base["status"],candidate=candidate["status"],
                              first=candidate["first"],wave4_steps=base["steps"],candidate_steps=candidate["steps"],
                              wave4_second=base["second"],candidate_second=candidate["second"],changes=candidate["changes"]))
        cases[bank]=pairs
    textfile("discordant.json",json.dumps(cases,indent=2))
    edited=[get("sealed-"+bank+".summary.json")["configs"]["sealed"]["edited_maps"] for bank in ("seq2","dev")]
    proof=get("proof-audit.json");contact=get("contact-fit.json")
    summary=dict(candidate=cert["candidate"],registration_sha256=cert["preregistration"],freeze_sha256=sha256((HERE/"freeze.json").read_bytes()).hexdigest(),
                 proof_check=proof,contact_check=contact["counts"],
                 raw=stats,final_columns=["wave4","candidate","rescued","lost","both","direct_F","precontact_changes"],
                 final={"fresh_train":a,"dev":b},runs=runs,transfer=transfer)
    textfile("results.json",json.dumps(summary,indent=2,ensure_ascii=False))
    lines=["# После первой физической станции", "",
      "Вход контроллера — штатное наблюдение и пара значений расстояния до топлива и ремонта на предыдущем ходу. Модуль возвращает восемь оценок. Базовая политика — замороженная wave4 с расходом исправности через ход.",
      "",f"Запечатан вариант `{cert['candidate']}`. {selected_details} Решение о выборе — {cert['reason']}.",
      "","| Закрытый до заморозки банк | Wave4 | Кандидат | Спасено | Потеряно | Обе станции | Финиш после одного F | Вмешательств до первой станции |",
      "|---|---:|---:|---:|---:|---:|---:|---:|",
      "| sequence/train[1000:1100] | "+" | ".join(map(str,a))+" |",
      "| Общий dev | "+" | ".join(map(str,b))+" |","",
      transfer,"",
      f"На резервной учебной сотне изменились действия на {edited[0]} картах, на общем dev — на {edited[1]}. Список поездок, изменивших терминальный исход, сохранён в discordant.json.","",
      "Количество пар, которые изменили терминальный исход, приведено отдельно для каждого банка. Контрольные I–III и прежняя confirmation в этой работе не использовались.",
      "","## Общие физические префиксы","",
      "| Продолжение | Учебных геометрий в журнале | Развилок | Альтернативных поездок | Развилок с разными терминальными исходами |",
      "|---|---:|---:|---:|---:|"]
    for k,title in (("wave4","Выбранный ход, затем вся wave4"),("teacher","Критическое прибытие, затем полнокартовый учитель"),("goal","После F, учитель проверяет прямой выход и обслуживание")):
        q=stats[k];lines.append(f"| {title} | {q['maps']} | {q['states']} | {q['actions']} | {q['mixed']} |")
    lines+=["",f"В последней серии действие также меняло возможность закончить без ремонта на {stats['goal']['mixed_direct']} развилках. Полная учебная топология используется в продолжениях учителя и при разметке. Для замеров с обычного старта обе машины получают одинаковую геометрию, исходные ресурсы и штатные наблюдения.",
      "","## Механизмы и отбор","",
      "После ремонта потенциально решающим оказался первый ошибочный ход к F. Среди 16 отказов fit после ровно одной станции десять уже в момент первого контакта физически неразрешимы. Все шесть разрешимых начинались с R и имели запас относительно точного пути к F в ноль либо один ход. На pick разрешимы три из пяти аналогичных отказов. Список исходов хранится в first-service-oracle.json.",
      "","При разрешении любого числа повторных посещений F и исключении R путь к B существовал на 46 из 105 первых F на fit и 26 из 56 на pick. Все эти поездки wave4 уже завершила. Во всех 72 случаях длина кратчайшего пути в обход R укладывалась в запасы непосредственно после первой заправки. После первых R путь к B с исключением F отсутствовал во всех 82 случаях fit и 41 случае pick. Поклеточная проверка и физические последовательности положительных свидетелей сохранены в one-kind-check.json.",
      "","В первой серии из 67 сопоставленных прибытий исходный контроллер финишировал 47 раз. Постоянный поиск второй станции также дал 47 (+2/−2), прямая разведка B дала 17 (+1/−31), разведка с резервом на возврат — 20 (+1/−28). Движение к B в каждом состоянии и вмешательство в отдельных состояниях проверялись раздельно.",
      "",f"В дополнительной серии из {warm_n} одинаковых физических прибытий к F общий путь к первой станции строился по полной учебной карте и выполнялся в штатном симуляторе. Далее модель с порогом 0.50 закончила {warm_data['svc-goal50']['success']} поездок, включая {warm_data['svc-goal50']['direct_F']} без ремонта. Wave4 закончила {warm_data['wave4']['success']}, включая {warm_data['wave4']['direct_F']} без ремонта. Дополнительный сбор остановлен для проверки обычных стартов.",
      "","Ранний ремонтный вариант дал 91 против 90 на pick и 169 против 170 на первой свежей серии из 200. Расширенный вариант использует массу маршрутов измеренной длины, две оценки градиента и пары совместимых путей к сервисам. Модель выхода к B обучалась на возможности физически закончить после F и на истинном изменении расстояния до B в учебной среде.",
      "","Проверка предыдущего контакта в contact.py опирается на объединение раскрытых окон. Удаляем исследуемые станции из возможных центров окон. Если компонента текущего положения уже не может объяснить какую-либо раскрытую клетку, агент проходил через станцию этого типа. Дополнительный фильтр feasible.cpp проверяет, допускает ли оптимистическое графовое продолжение достижение B или нужной станции до исчерпания ресурса. Все версии и их потери перечислены в results.json.",
      "","Рабочая политика определяет участок по штатной памяти и запасам. Полное раскрытие окна 3×3 у второго вида станции отключает фазовую поправку и иногда предшествует физическому приезду. Для статистики признаком приезда служит фактическая заправка или ремонт в симуляторе.",
      "",f"Фильтр сопоставлен с {sum(p['actions'] for p in proof.values())} реальными учебными действиями. Он исключил {sum(p.get('impossible_actions',0) for p in proof.values())} действий. Среди исключённых действий было {sum(p.get('wrong_finish_exclusions',0) for p in proof.values())} финишей. Ошибочных исключений истинной достижимой дистанции было {sum(p.get('wrong_distance_exclusions',0) for p in proof.values())}.",
      "","Банк pick отделён от подгонки новых коэффициентов. Замороженный словарь путей базовой модели ранее использовал геометрии этой части E-0016/data/train. Свежие выборки sequence/train и общий dev проверяют перенос на другие геометрии.",
      "","## Запуск","",
      "Из каталога с модулем импортируйте `single_service_policy.load()`. Вызов `policy.scores(view, previous)` возвращает восемь чисел. Для совместного решения доступен `policy.adjust(view, previous, wave4_scores)`. Первый previous — `(None, None)`, затем передаются два показания предыдущего штатного наблюдения.",
      "","Для воспроизведения отдельной отрицательной проверки передайте в load путь к combined-sparse-simple.json. В этой версии действуют модель goal1.json после F и та же узкая R-поправка. Версия соответствует парным журналам pick-finalists.jsonl и seq-finalists.jsonl.",
      "","Команды ниже выполняются из корня Research Lab с Python окружения Diplom. Путь S обозначает projects/diplom-rl90-transfer/single-service.",
      "","```text","python -B S/ceiling.py","python -B S/ceiling_check.py","python -B S/teacher.py 4000",
      "python -B S/goal_collect.py 1200",f"python -B S/collect.py fit fit-branches.jsonl {stats['wave4']['maps']}","python -B S/fit.py act fit-branches.jsonl q1 --limit 49",
      "python -B S/fit_sign.py --teacher teacher-branches.jsonl --teacher-limit 400 --out pathrank",
      "python -B S/fit_sign.py --teacher teacher-branches.jsonl --out pathrank2 --latent",
      "python -B S/goal_fit.py goal-branches.jsonl goal1","python -B S/roll.py fit station-options.jsonl 200 --matched --station --configs seek exit excursion hybrid",
      "python -B S/roll.py fit station-goal.jsonl 200 --matched --station --configs svc-emergency svc-return svc-direct svc-all svc-goal svc-goal50 svc-goal80 svc-goal95 svc-goal-home",
      "python -B S/risk_variants.py",f"python -B S/warm_roll.py {warm_n} warm-fuel.jsonl --configs seek svc-goal50 svc-goal80 svc-goal-atlas85 svc-return",
      "python -B S/fit_choice.py --sparse --out sparse --repair risk-tight.json station-options.jsonl station-goal.jsonl",
      "python -B S/final_eval.py seq2","python -B S/final_eval.py dev","python -B S/audit.py large teacher-branches.jsonl teacher","```","",
      "Поэпизодные журналы содержат геометрию, полные последовательности действий, статусы и сервисы. Seed и разбиения находятся в исходниках и registration.json, контрольные суммы — в freeze.json и delivery.json. Для нового полного прогона следует записывать журналы в чистую копию каталога, поскольку сборщики умеют продолжать существующие файлы.",""]
    textfile("README.md","\n".join(lines))

if __name__=="__main__":main()
