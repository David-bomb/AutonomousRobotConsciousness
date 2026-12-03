from common76 import HERE,RUN,read


def main():
    d=read(RUN/"P-S/diagnostics.json");cost=read(RUN/"P00/result.json")["pair"]
    b=read(RUN/"P-D/result.json");f=read(RUN/"P-F/result.json");t=read(RUN/"P-T/result.json");a=d["all"]
    text=["# E-0076 · реконструкция собственного первого контроллера","",
        f"На {d['maps']} отдельных T01-fit исследовано {a['n']} префиксов, истинная начальная клетка сохранена в {a['replay']['contains']} случаях. Множество допустимых A строго сократилось в {a['strict']} ({100*a['strict']/a['n']:.1f}%). В {a['incomplete']} наблюдениях остались неисследованные старты; при исчерпанном поиске доказуемый одиночный A получен {a['single']} раз, ошибок среди этих одиночных {a['false_single']}.","",
        "| Реконструкция, диагностические наблюдения | Число | Размер множества, геометрия → поведение | Истинный A top-1, геометрия → поведение | Последний тип верно, геометрия → поведение |",
        "|---|---:|---:|---:|---:|"]
    for k,title in (("all","Все"),("before","До смены фазы"),("after","После смены фазы"),("complete","Завершённые")):
        row=d[k];g=row["graph"];r=row["replay"];text.append(f"| {title} | {row['n']} | {g['mean_size']:.2f} → {r['mean_size']:.2f} | {g['start_top']} → {r['start_top']} | {g['last_correct']} → {r['last_correct']} |")
    q=d["complete"];pp=100*(q["replay"]["last_correct"]-q["graph"]["last_correct"])/q["n"] if q["n"] else None
    text+=["",f"Прогноз уменьшения множества на ≥25% всех префиксов {'подтвердился' if a['strict']>=.25*a['n'] else 'не подтвердился'}. Выигрыш точности последнего типа на завершённых реконструкциях {pp:+.2f} п.п. при пороге +3 п.п. Положительные доказательные признаки посещения даны на {a['replay']['mandatory_service_rows']} префиксах, ложных {a['replay']['mandatory_false']}. После границы кратчайшее геометрическое продолжение используется только как оценка. [Все семейства и знаменатели](runs/P-S/diagnostics.json).","",
        f"На {t['graph']['n']} послефазовых срезах отдельный линейный прогноз следующего события общей базовой политики верен {t['graph']['correct']} раз для геометрии и {t['replay']['correct']} для реконструкции. Из {t['graph']['service_n']} с реальным следующим сервисом числа составили {t['graph']['service_correct']} и {t['replay']['service_correct']}. Это проверка ближайшего реального въезда фиксированного продолжателя. [Парные метки](runs/P-T/pairs.json).","",
        "| Актор, вся E18-dev | Финишей | Изменение к физическому контролю с префиксом |","|---|---:|---:|",
        f"| Исходная G05 | 63 | {63-cost['score']:+d} |",f"| Общий префикс, затем G05 | {cost['score']} | 0 |",
        f"| Геометрическая сеть | {b['graph']['score']} | {b['graph']['score']-cost['score']:+d} |",
        f"| Сеть реконструкции | {b['replay']['score']} | {b['replay']['score']-cost['score']:+d} |",
        f"| После PPO | {f['ppo']['score']} | {f['ppo']['score']-cost['score']:+d} |","",
        f"Цена общего обязательного префикса {cost['score']-63:+d} финишей: {len(cost['gains'])} новых и {len(cost['losses'])} утерянных. Преимущество реконструкции до RL над графовой сетью {b['replay']['score']-b['graph']['score']:+d} при прогнозе +1. Изменение её результата после PPO {f['ppo']['score']-b['replay']['score']:+d} при прогнозе +1. [Поимённые сравнения до RL](runs/P-D/result.json). [Итог PPO](runs/P-F/result.json).","",
        f"SHA-256 последнего снимка `{f['ppo']['weights_sha']}`. [Манифест](handoff-manifest.json).","",
        "```powershell","& C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0076/replay_dev.py --out C:/Users/David/University/Diplom/results/E-0076/evaluation/new-dev-replay","```"]
    (HERE/"results.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":main()
