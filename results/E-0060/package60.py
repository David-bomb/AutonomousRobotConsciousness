"""Assemble the worker submission from completed phase and reviewer artifacts."""
import json,shutil,zipfile
from pathlib import Path
from common60 import HERE,ROOT,RUN,read,save,sha
from runs60 import dataset


def archive(path,items):
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in items:z.write(p,p.relative_to(HERE))


def main():
    work=Path("projects/blind-navigation-causal/work/fatal/attempt-1")
    assert (work/"attempt.key").exists()
    for f in ("protocol.md","review-request.md","review-response.md","results.md","handoff-manifest.json"):
        shutil.copyfile(HERE/f,work/f)
    proof=[p for p in (HERE/"evaluation").glob("*.md")
           if p.name in ("protocol-review.md","hypothesis-review.md","panel-attestation.md","verdict.md","replay-verdict.md")]
    proof += [p for p in (HERE/"evaluation/FF-V").glob("*") if p.is_file()]
    files=[f for f in (RUN/"FF-S").glob("*.json")]
    for phase in ("FF00","FF-P","FF-A","FF-EX","FF-Q","FF-IP","FF-IT","FF-C","FF-D","FF-RP","FF-RT","FF-F"):
        d=RUN/phase
        files.extend(p for p in d.glob("*.json") if not p.name.startswith("episodes-"))
    files.extend([RUN/"FF00/episodes.jsonl",RUN/"FF-P/linear.jsonl",RUN/"FF-EX/exhaust.jsonl",
        RUN/"FF-C/calibration.jsonl",RUN/"FF-D/focus.jsonl",RUN/"FF-D/uniform.jsonl",RUN/"FF-F/ppo.jsonl"])
    archive(work/"primary.zip",sorted(set(files+proof)))
    archive(work/"weights-and-code.zip",[RUN/"FF-RT/frozen.pt",RUN/"FF-C/focus.pt",RUN/"FF-C/uniform.pt",*HERE.glob("*.py")])
    records=dataset()
    with zipfile.ZipFile(work/"data-index.zip","x",compression=zipfile.ZIP_DEFLATED) as z:
        lines=[]
        for d,r in records:
            name=r["name"]
            for filename,digest in [("branches.json.gz",r["raw_sha"]),("focus.npz",r["examples"]["focus"]["sha256"]),
                                   ("uniform.npz",r["examples"]["uniform"]["sha256"])]:
                lines.append(json.dumps(dict(path=(d/name/filename).relative_to(HERE).as_posix(),sha256=digest)))
        z.writestr("records.jsonl","\n".join(lines)+"\n")
    dev=read(RUN/"FF-D/result.json");final=read(RUN/"FF-F/result.json")["ppo"]
    teacher=read(RUN/"FF-S/teacher.json")["total"];ex=read(RUN/"FF-EX/result.json")["breakdown"]
    statement=(f"G05 T01 {teacher['success']}/{teacher['maps']}, из {teacher['fail']} проигрышей одна правка в границе спасла "
        f"{teacher['single']}, две последовательные дополнительно {teacher['double']}. На 20 проверках FF-EX более ранней "
        f"одной хватило {ex.get('earlier-single',0)}, доказано требование двух у {ex.get('at-least-two',0)}. "
        f"E18-dev G05 63, равномерная сеть {dev['uniform']['score']}, целевая {dev['focus']['score']}, PPO {final['score']}.")
    hid="h-fatal-conservative-intervention-v1";sub=dict(summary=statement,records=[
        dict(id=hid,kind="hypothesis",text="При концентрации обучения на физических спасениях в первых необратимых состояниях консервативный актор сможет превысить равнообъёмный контроль и G05.",refs=[],files=["protocol.md","review-response.md"],
            details=dict(status="awaiting_verification",parents=[],assumptions=["E52 точно проверяет восемь направлений, включая удар. Вывод сети ограничен одним BlindView."],
            scope="2400 T01-fit, 150 калибровочных и 200 RL. E18-dev 100.",
            predictions=["Одна замена ≥10% всех проигрышей, две ещё ≥2%. Целевая сеть ≥2 к контролю и ≥1 к G05, PPO ≥1 к целевой, потери успехов G05 ≤3."],
            falsifiers=["Результат меньше соответствующего проспективного порога."],support=[],against=[],alternatives=["Сразу после исправления G05 возвращает машину в старое русло.","Метка зависит от скрытых запасов, поэтому встречаются совпадающие наблюдения с разными ответами."],
            verification=[],uncertainty="Перенос проверен на E18-dev, точные альтернативы измерены только на публичной части T01.",
            change="Предсказания протокола сопоставлены с реальными маршрутами.",next=["Проверить обнаруженные случаи ранней одиночной правки без привилегированного состояния."])),
        dict(id="x-fatal-actions-t01",kind="experiment",text=statement,refs=[hid],
            files=["results.md","primary.zip","weights-and-code.zip","data-index.zip","handoff-manifest.json"],
            details=dict(state="executed",method="Полные контрфактические суффиксы G05, двоичная и линейная проверка, две сопоставимые сети, 1600 обновлений каждая, фиксированный калибровочный порог и PPO на 200 отдельных T01-fit. Исходные материалы в каноническом Diplom/results/E-0060.",
                reproduce="& C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0060/replay_dev.py --out C:/Users/David/University/Diplom/results/E-0060/evaluation/new-dev-replay"))],
        next=["Проверить целевой сигнал раньше необратимой границы при неизменном количестве карт и физическом продолжении исходной политикой."])
    save(work/"submission.json",sub)
    print([(p.name,p.stat().st_size) for p in work.glob("*.zip")])


if __name__=="__main__":main()
