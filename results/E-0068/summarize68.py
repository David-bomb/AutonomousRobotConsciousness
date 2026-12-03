"""Format the pre-registered reconstruction, control and transfer metrics."""
from common68 import HERE,RUN,read
from report68 import diagnostics


def fmt(x,digits=3):return "—" if x is None else f"{x:.{digits}f}".replace(".",",")


def main():
    diag=read(RUN/"H-S/diagnostics.json");phase=read(RUN/"H-S/phase-results.json");overall=diag["all"]
    ambiguous=diag["ambiguity"];train=read(RUN/"H-S/train.json")
    dev=phase["H-D"];rl=phase["H-F"]["ppo"]
    lines=["# E-0068 · обратный обход дерева центров","",
        f"На {diag['maps']} отдельных T01-fit исследовано {overall['n']} префиксов G05. Полный геометрический расчёт применился в {overall['accepted']} ({fmt(100*overall['rate'],1)}%), включая {overall['reset']} исходных наблюдений без предыдущего хода. На остальных позициях детерминированный актор использует G05. На обучающих картах принятие составило {train['all']['accepted']}/{train['all']['n']}.","",
        f"При принятом расчёте текущая геометрическая модель включила истинный старт в {overall['actual_starts_in_set']}/{overall['accepted']} случаев, истинный последний тип в {overall['actual_type_in_set']}/{overall['accepted']}. Средние размеры множеств соответственно {fmt(overall['mean_start_set'],2)} и {fmt(overall['mean_last_set'],2)}. Точечный прогноз старта по короткому покрывающему пути совпал с истиной {overall['cover_start_correct']} раз, по расстоянию {overall['distance_start_correct']} раз. Для безусловной точности знаменатель {overall['n']}.","",
        "| Диагностическая группа | Принятых | Класс верно, порядок | Класс верно, контроль | Brier порядка | Brier контроля | MAE возраста, порядок / контроль |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for title,g in [("Все",overall),("Несколько последних типов",ambiguous),("После первого хода",diag["nonreset"])]+[("Истинный "+k,diag["by_true_type"][str(i)]) for i,k in enumerate(("NONE","F","R"))]:
        a,b=g["order"],g["unordered"];lines.append(f"| {title} | {g['accepted']} | {a['correct']} | {b['correct']} | {fmt(a['brier'])} | {fmt(b['brier'])} | {fmt(a['mae'])} / {fmt(b['mae'])} |")
    lines+=["","Отказы по причинам: "+", ".join(f"{r} {c}" for r,c in overall["reasons"].items() if r!="ok")+". Модель минимальной прогулки допускает равновероятные порядки боковых экскурсий. Одинаковая типовая память может возникать при разных стартах и числе повторов. MAE учитывает состояния с известной истинной и предсказанной давностью. [Все знаменатели и результаты по семействам](runs/H-S/diagnostics.json).","",
        "| Актор, E18-dev | Финишей | Новых к G05 | Потерянных | Отличающихся маршрутов |",
        "|---|---:|---:|---:|---:|","| G05 | 63 | 0 | 0 | 0 |"]
    for name,r in [("Порядок",dev["order"]),("Те же покрытия без порядка",dev["unordered"]),("Порядок и PPO",rl)]:
        lines.append(f"| {name} | {r['score']} | {len(r['gains'])} | {len(r['losses'])} | {r['changed']} |")
    gain=None if not ambiguous["accepted"] else ambiguous["unordered"]["brier"]-ambiguous["order"]["brier"]
    lines+=["",f"На неоднозначных префиксах разность Brier контроля и порядка {fmt(gain,5)}, заранее заданный порог преимущества 0,01. Разность по финишам до RL {dev['order']['score']-dev['unordered']['score']:+d} при прогнозе ≥1, после собственного PPO {rl['score']-dev['order']['score']:+d} к своей сети при прогнозе ≥1. [Парные сравнения до RL](runs/H-D/result.json). [После PPO](runs/H-F/result.json).","",
        "На синтетическом примере двух обязательных сервисных плеч точный перебор дал два девятишаговых минимальных порядка с разными последними сервисами, в обоих прошло три шага после последнего обслуживания. На U найдено разорванное множество наблюдателей, вычислитель сообщил отказ. [Геометрическая проверка H-M](runs/H-M/result.json).","",
        f"Заморожена последняя политика PPO, SHA-256 `{rl['weights_sha']}`. [Манифест](handoff-manifest.json).","",
        "```powershell","& C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0068/replay_dev.py --out C:/Users/David/University/Diplom/results/E-0068/verifier/new-dev-replay","```"]
    (HERE/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":main()
