from pathlib import Path
import shutil
import zipfile
from native import HERE, RUNS, read, save, sha

def archive(path, files):
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f in sorted(set(files)):
            if f.is_file():z.write(f,f.relative_to(HERE))
    return path.stat().st_size

def main():
    w=Path.cwd()/"projects/blind-navigation-progress/work/directed/attempt-1"
    result=read(HERE/"results.json")
    dev=result["dev"]
    copy=("hypothesis.md","protocol.md","review-response.md","result.md","results.json","freeze.json")
    for name in copy:shutil.copyfile(HERE/name,w/name)
    src=list(HERE.glob("*.py"))+[HERE/"actor-lock.json",HERE/"freeze.json"]
    src+=list((HERE/"evaluation").rglob("*.md"))+list((HERE/"evaluation").rglob("*.json"))
    src+=[HERE/"recheck.md"]+list((HERE/"evaluation/DP04").glob("*.jsonl"))+list(HERE.glob("*review.md"))+list((HERE/"revisions").rglob("*"))
    devfiles=[];fitfiles=[]
    for run in RUNS.iterdir():
        dest=fitfiles if run.name.startswith("DP02") else devfiles
        dest+=list(run.glob("*.jsonl"))+list(run.glob("*.json"))+list(run.glob("*.txt"))
    src+= [RUNS/"DP01U/initial.pt",RUNS/"DP02T/model.pt"]
    bundle=["dp-code-and-weights.zip","dp-episodes-dev.zip","dp-episodes-fit.zip"]
    sizes=[archive(w/name,files) for name,files in zip(bundle,(src,devfiles,fitfiles))]
    assert max(sizes)<2_000_000 and sum(sizes)<5_700_000
    num=lambda k:dev[k]["success"]
    msg=(f"На полной E18-dev до обучения U/C/D дали {num('DP01U')}/{num('DP01C')}/{num('DP01D')}, "
         f"после 400 пар T01 и 40 обновлений CUDA дали {num('DP03U')}/{num('DP03C')}/{num('DP03D')}. "
         f"У итогового направленного варианта {dev['DP03D']['diagnostics']['repeat_state']} повторов направленного состояния без открытия "
         f"и {dev['DP03D']['diagnostics'].get('service_return',0)} двухходовых возвратов через станцию на неизменной памяти.")
    h=dict(id="h-directed-service-return",kind="hypothesis",
       text="Публичное строгое убывание поля по клетке и направлению входа исключает замкнутые участки и может сохранить полезный заезд в тупиковую станцию.",
       refs=[],files=["hypothesis.md","protocol.md","review-response.md"],details=dict(status="awaiting_verification",parents=[],
       scope="Связная физическая геометрия, продолжающаяся поездка, штатное наблюдение. Практические эффекты на E18-dev.",
       assumptions=["Граф строится из одной накопленной типовой памяти M и одного абсолютного адреса B на весь участок."],
       predictions=["0 ударов и повторов направленного состояния, минимум 1 двухходовый возврат через F/R без открытия.",
       "Финальная D даёт ≥64/100, ≥2 сверх C и ≥1 сверх своего исходного D.",
       "Число ранних ресурсных терминалов D не выше C."],falsifiers=["Недобор отдельного количественного прогноза."],
       support=[],against=[],alternatives=["Слишком близкое раскрытие отводит от необходимого обслуживания.",
       "Выбор между направлениями ограничен скрытыми запасами."],verification=[],
       uncertainty="Отсутствие повторов сертифицирует продвижение, ресурсы и общий лимит могут завершить поездку.",
       change="Зарегистрировано до вычислений.",next=["Сверить замороженную DP03D независимым DP04."]))
    e=dict(id="x-directed-native",kind="experiment",text=msg,refs=[h["id"]],files=["result.md","results.json","freeze.json",*bundle],
       details=dict(state="executed",method="Полный ориентированный граф и его точная двухклассовая реализация, клеточная проекция, контролируемая маска при общих физических весах, нативный CUDA REINFORCE.",
       reproduce="Из лаборатории запустить Diplom/venv/Scripts/python.exe -B Diplom/results/E-0070/analyze.py по абсолютным путям. Независимый повтор описан в evaluation/handoff.md.",
       weights_sha256=result["freeze"]["weights_sha256"],root=str(HERE),hashes={a:sha(w/a) for a in bundle}))
    save(w/"submission.json",dict(summary=msg,records=[h,e],next=["Передать директору факт воспроизведения DP04 и отдельные исходы формальных и практических прогнозов."]))
if __name__=="__main__":main()

