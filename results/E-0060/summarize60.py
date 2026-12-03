"""Write the result table from the sealed phase outputs; no map is opened here."""
from collections import Counter
import statistics
from common60 import HERE,RUN,read,sha


def pct(n,den):return f"{100*n/den:.1f}".replace(".",",") if den else "—"


def write():
    data=read(RUN/"FF-S/teacher.json");phase=read(RUN/"FF-S/phase-results.json")
    t=data["total"];arms=data["arms"];cal=phase["FF-C"];dev=phase["FF-D"];rl=phase["FF-F"]["ppo"]
    lines=["# E-0060 · первое необратимое действие G05","",
        f"На {t['maps']} T01-fit исходная политика прошла {t['success']}. Среди {t['fail']} провалов замена одного разрешённого перемещения в первой границе с дальнейшим G05 спасла {t['single']} ({pct(t['single'],t['fail'])}%). Две замены на последовательных границах дополнительно спасли {t['double']} ({pct(t['double'],t['fail'])}%). Для {t['unrescued']} карт эти расписания финиша не дали. Только удар сохранял разрешимость у {t['only_hits']} из {t['fail']} проигранных карт в исходной границе.","",
        f"По зарегистрированным порогам ≥10% для одной замены прогноз {'подтвердился' if t['single']>=.1*t['fail'] else 'не подтвердился'}, ≥2% для двух — {'подтвердился' if t['double']>=.02*t['fail'] else 'не подтвердился'}.","",
        "| Семейство | Карт | Финишей G05 | Провалов | Одна замена | Две замены | Без спасения |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for f,s in sorted(data["by_family"].items()):
        lines.append("| "+" | ".join(map(str,[f]+[s[k] for k in ("maps","success","fail","single","double","unrescued")]))+" |")
    allcases=sum(data["fatal_cases"].values(),[]);back=sum(q["returned_next_command"] for q in allcases)
    lags=[q["lag_to_terminal"] for q in allcases]
    lines+=["",f"Проверено {t['first_branches']} полных ветвей после первой замены и {t['second_branches']} после второй. В {back} первых ветвях следующая команда G05 сразу вернула агента в оставленную клетку. Медиана между необратимым ходом и физическим терминалом составила {statistics.median(lags):g} команд. Граница может предшествовать видимому исчерпанию запасов. [Первые границы по картам](runs/FF-S/teacher.json).","",
        "### Могла ли помочь одна более ранняя замена?",""]
    ex=phase["FF-EX"];categories=ex["breakdown"]
    lines+=[f"Среди {ex['n']} заранее выбранных двухшаговых спасений более ранняя одиночная замена довела до B в {categories.get('earlier-single',0)} случаях. Для {categories.get('at-least-two',0)} исчерпаны все живые одиночные перемещения вплоть до исходной границы. На этих картах действительно требовались два вмешательства при продолжателе G05 и маске легальных перемещений. Прервано по времени {categories.get('open-time',0)}. Исчерпывающий вывод ограничен этой подвыборкой и этой маской. [Первичные контрфактические маршруты](runs/FF-EX/exhaust.jsonl).","",
        "### Сопоставимые наборы","",
        "| Рукав | Позиций | Положительных | Геометрий с положительными | Разных отрицательных наблюдений | Несовместимых повторов BlindView | Неизбежных ошибок на строках |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,a in arms.items():
        lines.append("| "+" | ".join(map(str,[arm,a["counts"]["examples"],a["counts"].get("positive",0),a["unique_positive_maps"],
            a["unique_negative_views"],a["incompatible_groups"],a["min_wrong_trials"]]))+" |")
    lines+=["","Три позиции общие. На исходных успехах общие все пять. Цель смены требует фактически подтверждённого спасения при заданном расписании. Остальные строки учат сохранению исходной команды. Частоты истинной жизнеспособности и несовместимости наблюдений сохранены в [разметке](runs/FF-S/teacher.json).","",
        "### Автономные результаты на E18-dev","","| Политика | Финиши / 100 | Новых к G05 | Потеряно | Исходных успехов со сменой команды |","|---|---:|---:|---:|---:|",
        "| Исходная G05 | 63 | 0 | 0 | 0 |"]
    for arm,r in [("Равномерное обучение",dev["uniform"]),("Обучение на границе",dev["focus"]),("Обучение на границе и PPO",rl)]:
        lines.append("| "+" | ".join(map(str,[arm,r["score"],len(r["gains"]),len(r["losses"]),r["changed_original_success"]]))+" |")
    lines+=["",f"Калибровка на {cal['focus']['maps']} других T01-fit, из них успешных у G05 {cal['focus']['wins']}. Порог концентрации {cal['focus']['threshold']:.5g}, порог равномерного контроля {cal['uniform']['threshold']:.5g}. Число исходных успешных поездок с превышением порога соответственно {len(cal['focus']['changed'])} и {len(cal['uniform']['changed'])} при квоте {cal['focus']['quota']}. [Максимумы по картам](runs/FF-C/calibration.jsonl).","",
        f"Парная разность целевого обучения и равномерного составила {dev['focus']['score']-dev['uniform']['score']:+d} финишей при прогнозе ≥2. Разность целевой сети и G05 составила {dev['focus']['score']-63:+d} при прогнозе ≥1. Собственный PPO по 200 отдельным T01-fit изменил результат на {rl['score']-dev['focus']['score']:+d} при прогнозе ≥1. [По семействам и первой смене](runs/FF-S/dev-detail.json).","",
        "Вызов для независимого повторения из корня лаборатории","","```powershell",
        "& C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0060/replay_dev.py --out C:/Users/David/University/Diplom/results/E-0060/evaluation/FF-V",
        "```","",f"SHA-256 итоговых весов `{rl['weights_sha']}`. [Манифест заморозки](handoff-manifest.json)."]
    (HERE/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":write()
