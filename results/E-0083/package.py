from pathlib import Path
import shutil
import zipfile
from native import HERE,RUNS,read,save,sha

def compress(path,files):
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in sorted(set(files)):
            if f.is_file():z.write(f,f.relative_to(HERE))
    return path.stat().st_size

def main():
    w=Path.cwd()/"projects/blind-navigation-rooms/work/bridges/attempt-1"
    r=read(HERE/"results.json")
    for k in ("hypothesis.md","protocol.md","review-response.md","results.json","result.md","freeze.json"):
        shutil.copyfile(HERE/k,w/k)
    src=list(HERE.glob("*.py"))+list(HERE.glob("*.md"))+[HERE/f for f in ("bridges.cpp","bridges.dll","build.cmd","source-lock.json","freeze.json")]
    src+=[RUNS/"RB02P/initial.pt",RUNS/"RB02T/model.pt"]
    for ext in ("*.md","*.json","*.py","*.jsonl"):src+=list((HERE/"evaluation").rglob(ext))
    src+=list((HERE/"analysis-attempts").rglob("*"))
    data=[[],[],[]]
    for phase in RUNS.iterdir():
        group=0 if phase.name in ("RB01P","RB03H") else 1 if phase.name.startswith("RB02") else 2
        for ext in ("*.json","*.jsonl","*.txt","*.log"):data[group]+=list(phase.glob(ext))
    bundles=["rb-code-weights.zip","rb-held.zip","rb-fit.zip","rb-dev.zip"]
    sizes=[compress(w/k,files) for k,files in zip(bundles,[src,*data])]
    assert max(sizes)<2_000_000 and sum(sizes)<5_600_000
    h=r["held"]["target"];score=lambda phase:r["dev"][phase]["success"]
    msg=(f"На 64 целевых held T01 строгий совместный сигнал у {h['sums']['J']}/{h['sums']['views']} снимков. "
        f"Изменение правильной массы J–M {100*(h['mass'][0]-h['mass'][1]):+.4f} п.п. "
        f"На полной E18-dev U/M/J до обучения {score('RB04U')}/{score('RB04M')}/{score('RB04J')}, "
        f"после 384 пар T01 и CUDA M/J {score('RB05M')}/{score('RB05J')}.")
    hypothesis=dict(id="h-regional-bridges",kind="hypothesis",
       text="Восстановление зависимостей между региональными дверями по закону случайного Краскала изменяет физический ход при тех же эмпирических маргиналях категорий двери.",
       refs=[],files=["hypothesis.md","protocol.md","review-response.md"],details=dict(status="awaiting_verification",parents=[],
       scope="Частичные типовые карты, обе текущие дальности, все допуски и отказы на T01 и E18-dev.",
       assumptions=["Для некоторых видимых карт несколько размещений регионов и колен совместимы с наблюдениями."],
       predictions=["Строгая поддержка ≥10% снимков chambers/islands, +0,5 п.п. к M на полной целевой held, ≥4 карт с изменённой первой командой.",
       "Финальная J ≥66/100, минимум 1 сверх M и 1 сверх исходной J."],falsifiers=["Недобор отдельного количественного порога."],
       support=[],against=[],alternatives=["Базовый актор и геометрия самих регионов уже фиксируют нужный ход даже на различных графах дверей."],
       verification=[],uncertainty="Поиск формы площадок и одного свидетеля раскрытой дороги приближён и может дать нулевую поддержку на истинном семействе.",
       change="Регистрация до численных фаз.",next=["Передать директору практические исходы и пределы восстановленной зависимости."]))
    experiment=dict(id="x-regional-bridge-native",kind="experiment",text=msg,refs=[hypothesis["id"]],
       files=["result.md","results.json","freeze.json",*bundles],details=dict(state="executed",
       method="Условная выборка порядковых остовов с аналитическим весом разрешённых категорий; точное сохранение эмпирических маргиналей в контроле, проверка обоих датчиков в публичных предложениях, физический CUDA REINFORCE.",
       reproduce="Из лаборатории запустить C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0083/replay_dev.py. Сверка собственных результатов в analyze.py.",
       weights_sha256=r["freeze"]["weights_sha256"],root=str(HERE),hashes={a:sha(w/a) for a in bundles}))
    save(w/"submission.json",dict(summary=msg,records=[hypothesis,experiment],next=["Сопоставить пределы совместной программы с независимым повтором RB06."]))
if __name__=="__main__":main()

