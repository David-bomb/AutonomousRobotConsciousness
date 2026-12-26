"""Проверка документов E-0103 из корня лаборатории. Читает только готовые записи."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DOCS = PROJECT / "docs"
EXP = DOCS / "experiments"
REPORT = EXP / "E-0103-grpo-family.md"
LAB = Path("projects/blind-navigation-cnn-rl")
FOLLOWUP = HERE / "service-followup"
AUDIT = FOLLOWUP / "audit"
PLAN = LAB / "night-plan-grpo-family.md"
LOG = EXP / "journal.md"
SCOPE = (
    PROJECT / "README.md", DOCS / "README.md", DOCS / "status.md", EXP / "README.md",
    REPORT, LOG, FOLLOWUP / "README.md", LAB / "README.md", PLAN,
    HERE / "short-detours-v2/README.md",
    EXP / "E-0103-journal-20261213.md", EXP / "E-0103-progress-20261213.md",
    EXP / "E-0103-journal-20261214.md", EXP / "E-0103-journal-20261215.md",
    LAB / "night-plan-grpo-family-20261213.md",
)
EXCLUDE = re.compile(r"test|тест|e-0020|holdout-final|final[-_]eval|final[-_]validation", re.I)
sys.path.insert(0, str(PROJECT / "scripts"))
from check_docs import LINK, SCHEME, prose_lines


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=None)
def text(path):
    data = path.read_text(encoding="utf-8-sig")
    require(data.strip() and "\ufffd" not in data, f"Неверный текст {path}")
    return data


@lru_cache(maxsize=None)
def anchors(path):
    names = set()
    for _, line in prose_lines(text(path)):
        if not re.match(r"^#{1,6} ", line):
            continue
        label = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"\1", line.strip("# ").lower())
        title = "".join(c for c in label if c.isalnum() or c in "-_ " or unicodedata.category(c) == "Mn")
        key = title.replace(" ", "-")
        names.update([key, re.sub("-+", "-", key)])
    return names


def check_links():
    count = Counter()
    for path in SCOPE:
        for i, line in prose_lines(text(path)):
            for match in LINK.finditer(line):
                url = unquote(match[1].strip("<>"))
                if SCHEME.match(url) or url.startswith("//"):
                    count["external"] += 1
                    continue
                link, _, anchor = url.partition("#")
                dest = path.parent / link.split("?")[0] if link else path
                if any(EXCLUDE.search(s) for s in (url, match[0], str(dest))):
                    count["excluded"] += 1
                    continue
                info = f"{path.name}, строка {i}, {url}"
                require(dest.exists(), info)
                count["local"] += 1
                if anchor and dest.suffix.lower() == ".md":
                    require(anchor in anchors(dest), info)
                    count["anchors"] += 1
    print("Документов", len(SCOPE), dict(count))


def registered_driver(name, revision=None):
    """Хеш исходного исполнителя при проверенной ревизии его текущего кода."""
    if revision is None:
        revision = read(HERE / "phase-code-revision.json")
    change = revision["code"].get(name) or revision["archived_code"].get(name)
    actual = digest(HERE / name)
    if not change:
        return actual
    require(actual == change["after"] and change["before"], name)
    return change["before"]


def check_queue():
    roster = read(HERE / "phase-roster.json")
    revision = read(HERE/"phase-code-revision.json")
    pending = {Path(row[1]).parent.name for row in roster[221:239]}
    require(set(revision["registrations"]) == pending, "Ревизия фаз 222–239")
    for name, change in {**revision["archived_code"], **revision["code"]}.items():
        require(Path(name).name == name and digest(HERE/name) == change["after"], name)
        for day in (15, 16):
            archive = HERE / f"review-202612{day}/before" / (name + ".txt")
            if archive.exists():
                require(digest(archive) == change["before"], archive)
    journal = text(LOG).splitlines() + text(EXP / "E-0103-journal-20261213.md").splitlines()
    for day, expected in ((14, 247), (15, 57)):
        archive = text(EXP / f"E-0103-journal-202612{day}.md")
        journal.extend(archive.splitlines())
        prefix = f"**{day} декабря, "
        header, mark, body = archive.partition(prefix)
        records = mark + body
        require(mark and sha256(records.encode()).hexdigest() in header, f"Архив за {day} декабря")
        require(sum(s.startswith("**") for s in records.splitlines()) == expected, f"Число записей за {day} декабря")
    for n, entry in enumerate(roster, 1):
        if n < 152:
            continue
        _, marker, script = entry
        folder = Path(marker).parent
        require(len(folder.parts) == 1 and not EXCLUDE.search(marker + script), n)
        require(Path(script).name == script and script.endswith(".py"), n)
        base = HERE / folder
        admission = read(base / "admission.json")
        config = base / "registration.json"
        previous = base / "roster-before.json"
        after = HERE / "phase-roster.json"
        if n < len(roster):
            successor = Path(roster[n][1]).parent
            require(len(successor.parts) == 1 and not EXCLUDE.search(str(successor)), n)
            after = HERE / successor / "roster-before.json"
        require(admission["index"] == n and admission["entry"] == entry, n)
        require(read(previous) == roster[:n-1] and admission["previous"] == digest(previous), n)
        require(digest(after) == admission["roster"], n)
        if folder.name in pending:
            require(digest(config) == revision["registrations"][folder.name], n)
        require(read(config)["driver"] == registered_driver(script, revision), n)
        require(digest(config) == admission["registration"] == read(base / "check.json")["registration"], n)
        require(digest(base / "check.json") == admission["check"], n)
        ref = f"{folder.name}/registration.json"
        require(any(s.startswith(f"| [{n}](") and ref in s for s in text(PLAN).splitlines()), n)
        require(any(f"Фаза {n}.**" in s and ref in s for s in journal), n)
    print("Регистрации с фазы 152 сверены по", len(roster))


def check_expenses():
    records = text(FOLLOWUP / "README.md").splitlines()
    line = next(s for s in records if s.startswith("За [фазы 80–"))
    link = LINK.search(line)[1]
    require(re.fullmatch(r"audit/through-\d+\.json", link), link)
    summary = read(FOLLOWUP / link)
    last = int(Path(link).stem.split("-")[-1])
    require(f"80–{last}]" in line, line)
    count = Counter()
    best = 0
    for n in range(80, last + 1):
        path = AUDIT / f"phase-{n}.json"
        require(summary["phases"][str(n)] == digest(path), path)
        report = read(path)
        v = report["counts"]
        count.update(v)
        best = max(best, report["best_online_dev"])
        entries = [s for s in records if s.startswith(f"| [{n}](audit/phase-{n}.json)")]
        require(len(entries) == 1, n)
        row = [int("".join(c.split())) for c in entries[0].split("|")[3:7]]
        require(row == [v["branches"], v["online"], v["commands"], report["best_online_dev"]], n)
    require(count == summary["counts"], "Общие расходы")
    order = ("branches", "online", "rides", "commands", "updates", "groups", "no_success",
             "varied", "prep_runs", "prep_updates")
    values = re.findall(r"\d+", line.split(".json)", 1)[1].replace("\u202f", ""))
    require(list(map(int, values)) == [count[k] for k in order], "Расходы в сводке")
    print("Сверены расходы с фазы 80 по", last, "лучший dev после RL", best)
    return best


def check_transfer():
    """Связать строки до и после RL по исходным весам, а не только по счёту."""
    part = text(FOLLOWUP / "README.md").split("\n## Что дало продолжение RL\n", 1)[-1].split("\n## ", 1)[0]
    rows = [s for s in part.splitlines() if re.match(r"^\| \d+ \|", s)]
    require(rows, "Нет строк о влиянии RL")
    phases = set()
    for line in rows:
        number, label, method, before, after, commands, updates = (s.strip() for s in line.strip("|").split("|"))
        require(number.isdigit() and label and number not in phases, line)
        phases.add(number)
        points = read(AUDIT / f"phase-{number}.json")["points"]
        pair = []
        for field, file in [(before, "summary.json"), (after, "dev-native-cpu-replay.json")]:
            link = re.fullmatch(r"\[(\d+)\]\(\.\./([a-z0-9_/-]+)/" + re.escape(file) + r"\)", field)
            require(link and not EXCLUDE.search(field), field)
            tag = link[2]
            path = HERE / tag
            require(not Path(tag).is_absolute() and path.resolve().is_relative_to(HERE), field)
            summary = read(path / "summary.json")
            weights = digest(path / "weights.pt")
            rides = read(path / "dev/rides.json")
            require(len(rides) == len({row["name"] for row in rides}) == 100, field)
            require(summary["weights"] == weights, field)
            require(int(link[1]) == summary["dev"] == sum(row["success"] for row in rides), field)
            pair.append(summary)
        start, end = pair
        require(tag in points and points[tag]["online"] and points[tag]["weights"] == end["weights"], number)
        replay = read(path / "dev-native-cpu-replay.json")
        require(replay["all_records_equal"] and replay["weights"] == end["weights"], line)
        require(replay["tape"] == digest(path / "dev/rides.json") and replay["dev"] == end["dev"], line)
        config = end["config"]
        require(config["source_weights"] == start["weights"] and end["initial_dev"] == start["dev"], line)
        require(method == config["method"].upper(), line)
        require(int(commands) == end["commands"] and int(updates) == end["updates"], line)
    require({"91","99","104","133","141","144","145","163","170","173","176","215","221"} <= phases, "Пропущено сравнение")
    print("Сверены исходные веса, результат, метод и расходы для", len(rows), "продолжений RL.")


def check_results():
    bank = read(HERE / "data-check.json")["dev"]
    phase_rows = text(REPORT).split("## Результаты после возобновления", 1)[1].split("\n### ", 1)[0]
    scores = []
    for line in phase_rows.splitlines():
        if not line.startswith("| [Фаза "):
            continue
        link = LINK.search(line)[1]
        prefix = "../../results/E-0103/"
        require(link.startswith(prefix) and not EXCLUDE.search(link), line)
        local = Path(link[len(prefix):])
        require(".." not in local.parts and not local.is_absolute() and local.name == "dev-native-cpu-replay.json", line)
        p = HERE / local.parent
        proof = read(HERE / local)
        dev = read(p / "dev/rides.json")
        stage = read(p / "stage/rides.json")
        require(proof["bank"] == bank and proof["weights"] == digest(p / "weights.pt"), line)
        require(proof["all_records_equal"] and proof["tape"] == digest(p / "dev/rides.json"), line)
        for group in (dev, stage):
            require(proof["n"] == len(group) == len({t["name"] for t in group}) == 100, line)
            require(all(t["steps"] == len(t["commands"]) for t in group), line)
        score = sum(t["success"] for t in dev)
        commands = sum(t["steps"] for t in dev)
        require(proof["commands"] == commands and proof["dev"] == score, line)
        found = [int(s) for s in re.findall(r"\d+", line.split("|", 2)[2].replace("\u202f", ""))]
        require(found == [score, sum(t["success"] for t in stage), sum(t["qualified"] for t in stage), commands], line)
        scores.append(score)
    require(scores, "Нет строк с независимым повтором")
    print("Сверены контрольные точки", len(scores), "лучший dev в таблице", max(scores))
    return max(scores)


def report_table(heading):
    section = "### " + heading
    lines = text(REPORT).splitlines()
    require(lines.count(section) == 1, section)
    table = []
    for line in lines[lines.index(section) + 1:]:
        if line.startswith("#") or (table and not line.startswith("|")):
            break
        if line.startswith("|"):
            table.append([x.strip() for x in line.strip("|").split("|")])
    require(len(table) >= 3 and all(len(row) == len(table[0]) for row in table), section)
    return table[0], table[2:]


def verify_counts(heading, expected):
    _, rows = report_table(heading)
    require(len(rows) == len(expected), heading)
    for row, values in zip(rows, expected, strict=True):
        numbers = [int("".join(part.replace("*", "").split()))
                   for cell in row[1:] for part in cell.split("/")]
        require(numbers == list(values), f"{heading} — {row[0]}")


def check_service_table():
    refs = [["direct","Исходная сеть"],
            ["localbefore","Вход, до появления"],
            ["localvisible","Вход, рядом"],
            ["localboth","Вход, оба момента"],
            ["localall","Вход, все моменты"],
            ["outbefore","Выход, до появления"],
            ["outvisible","Выход, рядом"],
            ["outboth","Выход, оба момента"],
            ["outall","Выход, все моменты"]]
    receipt = read(FOLLOWUP / "service-177-prep.json")
    root = HERE / "skillshift48"
    require(receipt["code"] == digest(HERE / "service_skills_transfer.py"), "Расчёт фазы 177")
    for filename, sha in receipt["inputs"].items():
        require(filename in ("registration.json", "nominations.json") and sha == digest(root / filename), filename)
    val_path = HERE / "service-skills-v1" / "validation.json"
    cats_path = HERE / "service-analysis-20261213" / "definitions.json"
    require(receipt["service"] == digest(val_path) and receipt["dev"] == digest(cats_path), "Банки фазы 177")
    skills = {v["name"]:len(v["required"]) for items in read(val_path).values() for v in items}
    dev = {k:v["kind"] for k,v in read(cats_path)["maps"].items()}
    require(Counter(skills.values()) == {1:80, 2:80, 0:40}, "Размеры групп обслуживания")
    require(len(dev) == 100 and list(dev.values()).count("detour") == 8, "Размеры групп dev")
    heading = "Когда учить повороту к сервису"
    names, rows = report_table(heading)
    require(names[1:] == ["Один сервис из 80", "Оба из 80", "Необязательно из 40", "Всего из 200",
                         "Объезд из 8", "Dev из 100"], heading)
    expected = []
    for (tag, label), row in zip(refs, rows, strict=True):
        folder = root / tag / ("0" if tag == "direct" else "256")
        relative = folder.relative_to(HERE).as_posix()
        require(row[0] == f"[{label}](../../results/E-0103/{relative}/summary.json)", row[0])
        entry = receipt["points"][relative]
        require(entry["assessment"] == digest(folder/"service-assessment.json"), relative)
        require(entry["tape"] == digest(folder/"dev/rides.json"), relative)
        require(entry["source"] == digest(folder/"summary.json"), relative)
        v = read(folder/"service-assessment.json")
        require(v["bank"] == receipt["service"] and v["weights"] == entry["weights"] == digest(folder/"weights.pt"), relative)
        a = {x["name"]:x["success"] for x in v["rides"]}
        b = {x["name"]:x["success"] for x in read(folder/"dev/rides.json")}
        require(a.keys() == skills.keys() and b.keys() == dev.keys(), relative)
        scores = [sum(a[k] for k,n in skills.items() if n == g) for g in (1,2,0)]
        expected.append([*scores, sum(scores), sum(b[k] for k in b if dev[k] == "detour"), sum(b.values())])
    verify_counts(heading, expected)
    print("Сверены девять вариантов подготовки по 200 поездкам обслуживания и 100 поездкам dev.")


def check_cycle_comparison():
    heading = "Почему агент сохраняет цикл после успешной поездки"
    columns, rows = report_table(heading)
    labels = ["Повтор, замена внутри цикла", "Повтор, замена до цикла", "Повтор, карта без цикла",
              "Расширение после первого круга"]
    require(columns[2:4] == ["GRPO, dev","GSPO, dev"] and [row[0] for row in rows] == labels, heading)
    base = HERE / "cyclelesson48"
    saved = read(base/"complete.json")
    reg = read(base/"registration.json")
    orders = read(base/"orders.json")
    require(reg["orders"] == digest(base/"orders.json"), "Порядок фазы 179")
    require(saved["registration"] == digest(base/"registration.json"), heading)
    pol = read(FOLLOWUP/"logits-179.json")
    prob = read(FOLLOWUP/"choice-179.json")
    require(pol["source"] == digest(base/"complete.json") == prob["source"], heading)
    require(pol["code"] == digest(HERE/"service_logits179.py"), heading)
    require(pol["helper"] == prob["code"] == digest(HERE/"service_firstchange179.py"), heading)
    require(len(pol["selected"]) == 11 and len(pol["branches"]) == 16, heading)
    points = saved["outcomes"] + saved["repeat"]
    require(len(points) == 32, heading)
    expected = []
    for lesson in ("within","before","plain","grow"):
        tasks = [len({t for t,k in orders[str(seed)][lesson]}) for seed in reg["seeds"]]
        require(len(set(tasks)) == 1, lesson)
        pairs = []
        preferred = 0
        for method in ("grpo","gspo"):
            for seed in (95002,95003):
                pt, = [v for v in points if v["method"] == method and v["seed"] == seed
                       and v["lesson"] == lesson and v["planned_groups"] == 66]
                path = HERE/"runs"/f'{method}-g4-{pt["origin"]}-s{seed}-cyclelesson48'/str(pt["commands"])
                raw = read(path/"dev/rides.json")
                require(len(raw) == 100 and sum(t["success"] for t in raw) == pt["dev"], path)
                branch = pol["branches"][f"{method}-{lesson}-{seed}"]
                require(branch["weights"] == pt["weights"] == digest(path/"weights.pt"), path)
                chosen = sum(move == site["alt"] for move,site in zip(branch["choice"],pol["selected"],strict=True))
                require(chosen == branch["new_preferred"], path)
                pairs.append(pt["dev"])
                preferred += chosen
                if lesson == "grow":
                    pair = read(base/f"paired-{method}-{seed}.json")
                    require(pair["identical"] == pair["groups"] == 22 and all(pair["metrics"].values()), method)
        expected.append([tasks[0],*pairs,preferred])
    verify_counts(heading, expected)
    print("Сверены 16 продолжений на циклических картах и 176 решений в фиксированных состояниях.")


def check_service_order():
    heading = "В каком порядке показывать поездки с двумя исправлениями"
    receipt = read(FOLLOWUP/"service-181-prep.json")
    root = HERE/"skillorder48"
    require(receipt["code"] == digest(HERE/"service_skills_transfer.py"), heading)
    dev = read(HERE/"service-analysis-20261213/definitions.json")["maps"]
    val = HERE/"service-skills-v1"/"validation.json"
    require(receipt["service"] == digest(val), heading)
    optional = {row["name"] for row in read(val)["skip"]}
    tags = ["localsingle/256","localadvance/256","localalternate/256","localreverse/256","localreverse/128"]
    values = []
    for tag in tags:
        rec = receipt["points"]["skillorder48/"+tag]
        path = root/tag
        require(rec["assessment"] == digest(path/"service-assessment.json") and rec["tape"] == digest(path/"dev/rides.json"), tag)
        raw = read(path/"service-assessment.json")
        require(raw["bank"] == receipt["service"] and raw["weights"] == rec["weights"] == digest(path/"weights.pt"), tag)
        rides = read(path/"dev/rides.json")
        require(len(raw["rides"]) == 200 and len(rides) == 100, tag)
        won = {v["name"] for v in raw["rides"] if v["success"]}
        arrived = {v["name"] for v in rides if v["success"]}
        values.append([int(tag.split("/")[1]), len(won-optional), len(won&optional), len(won),
                       sum(dev[k]["kind"] == "detour" for k in arrived), len(arrived)])
    verify_counts(heading,values)
    for layer in ("local","out"):
        for n in ("64","128"):
            require(digest(root/(layer+"single")/n/"weights.pt") == digest(root/(layer+"advance")/n/"weights.pt"), layer)
    print("Сверены пять вариантов порядка обучения и одинаковые веса до смены примеров.")


def check_first_action():
    title = "Что меняет обучение только первому ходу"
    ref = read(HERE / "initial-consistency/182/preparation.json")
    root = HERE / "firstgreedy48"
    require(ref["preparation"] == digest(root / "nominations.json"), title)
    require(ref["driver"] == digest(HERE / "service_initial_consistency.py"), title)
    ctl = {v["name"]: v for v in read(root / "direct/0/dev/rides.json")}
    expected = []
    order = {"direct": "Исходная сеть", "allnativesafe4": "Сохранить финиши, 4 веса",
             "allnativesafe8": "Сохранить финиши, 8 весов", "allnativefree8": "Допустить потери, 8 весов"}
    _, rows = report_table(title)
    require([row[0] for row in rows] == list(order.values()), title)
    points = {p["arm"]: p for p in read(root / "nominations.json")["points"]}
    for key in order:
        rec = ref["points"]["firstgreedy48/" + key + "/0"]
        require(rec["weights"] == points[key]["weights"] == digest(root / key / "0/weights.pt"), key)
        a = rec["train"]["native-fit"]
        b = rec["train"]["native-unused"]
        for part, count, name in [(a, 768, "native-fit"), (b, 192, "native-unused")]:
            raw = points[key]["train"][name]
            prior = points["direct"]["train"][name][1]
            require(part["count"] == count and part["wins"] == prior + part["gained"] - part["lost"], key)
            require(raw[1:] == [part["wins"], -part["lost"], -part["changed"]], key)
        now = {v["name"]: v for v in read(root / key / "0/dev/rides.json")}
        require(len(now) == 100 and set(now) == set(ctl), key)
        oldwins = {n for n in ctl if ctl[n]["success"]}
        newwins = {n for n in now if now[n]["success"]}
        expected.append([a["wins"], a["gained"], a["lost"], a["changed"], b["wins"],
                         len(newwins), len(newwins - oldwins), len(oldwins - newwins)])
    verify_counts(title, expected)
    print("Сверены финиши, приобретения и потери при изменении первой команды.")


def check_service_strength(bank, required):
    title = "Когда усиление заезда начинает мешать"
    root = HERE / "reluvisit48"
    definitions = read(HERE / "service-analysis-20261213/definitions.json")
    require(definitions["dev"] == read(HERE / "data-check.json")["dev"], title)
    maps = definitions["maps"]
    require(sum(v["kind"] == "detour" for v in maps.values()) == 8, title)
    names = {y["name"] for y in bank}

    def totals(folder, weights):
        stage = read(folder / "stage/rides.json")
        dev = read(folder / "dev/rides.json")
        stats = read(folder / "summary.json")
        require(stats["weights"] == weights == digest(folder / "weights.pt"), folder)
        require(len(stage) == len(dev) == 100 and {z["name"] for z in stage} == names, folder)
        require({z["name"] for z in dev} == set(maps), folder)
        need = [z for z in stage if required.get(z["name"]) and z["success"]]
        free = [z for z in stage if z["name"] in required and not required[z["name"]]]
        require(len(free) == 10 and stats["stage"] == sum(z["qualified"] for z in stage), folder)
        require(stats["dev"] == sum(z["success"] for z in dev), folder)
        return [len(need), sum(len(required[z["name"]]) == 2 for z in need),
                sum(bool(z["refuels"] + z["repairs"]) for z in free), sum(z["qualified"] for z in free),
                stats["dev"], sum(z["success"] for z in dev if maps[z["name"]]["kind"] == "detour")]

    base = {tag: totals(root / p["arm"] / str(p["step"]), p["weights"])
            for tag, p in read(root / "nominations.json")["nominees"].items()}
    _, rows = report_table(title)
    scale = [0, 10, 25, 50, 75, 100]
    require([row[0] for row in rows] == [str(x) + " %" for x in scale], title)
    order = ["large"] + ["tworetain" + str(x) for x in scale[1:]]
    verify_counts(title, [base[f"reluvisit48-{key}-0"] for key in order])
    outcomes = read(root / "complete.json")["outcomes"]
    require(len(base) == 17 and len(outcomes) == 34, title)
    require({(p["origin"], p["budget"]) for p in outcomes} == {(k, b) for k in base for b in (1024, 4096)}, title)
    for p in outcomes:
        k = p["origin"]
        folder = HERE / "runs" / f"grpo-g4-{k}-s{p['seed']}-elite-transfer" / str(p["budget"])
        after = totals(folder, p["weights"])
        before = base[k]
        require(before[:2] + before[4:] == after[:2] + after[4:], folder)
        if k == "reluvisit48-tworetain75-0":
            require(after[3] == {1024: 6, 4096: 5}[p["budget"]], folder)
    print("Сверены 17 вариантов силы переноса и 34 проверки после GRPO.")


def check_diagnostics():
    # The stage bank supplies the required services. Its individual rows never enter training.
    stage = HERE.parent / "E-0095/data/stage.jsonl"
    require(digest(stage) == read(stage.with_name("manifest.json"))["bank"]["stage"]["sha256"], stage)
    bank = [json.loads(row) for row in stage.read_bytes().splitlines()]
    required = {t["name"]: t.get("required", "") for t in bank if t["stage"] in (4, 5)}
    require(len(required) == 40 and sum(map(bool, required.values())) == 30, stage)
    cases = ("direct/0", "compress/0", "twobase/512", "oneretain/128", "tworetain/512")
    expected = []
    for case in cases:
        folder = HERE / "detour48" / case
        s = read(folder / "summary.json")
        dev = read(folder / "dev/rides.json")
        rides = read(folder / "stage/rides.json")
        require(len(dev) == len(rides) == 100 and digest(folder / "weights.pt") == s["weights"], folder)
        require({t["name"] for t in rides} == {t["name"] for t in bank}, folder)
        done = [t for t in rides if t["success"]]
        compulsory = [t for t in done if required.get(t["name"])]
        optional = [t for t in done if t["name"] in required and not required[t["name"]]]
        expected.append([len(compulsory), sum(len(required[t["name"]]) > 1 for t in compulsory),
                         len(optional), sum(t["qualified"] for t in optional), len(done),
                         sum(t["qualified"] for t in rides), sum(t["success"] for t in dev)])
        require(expected[-1][-2:] == [s["stage"], s["dev"]], folder)
    verify_counts("Что изменилось после обучения заездам", expected)
    check_service_strength(bank, required)

    by_kind = read(HERE / "postskills48/analysis-800.json")["counts"]
    kinds = ("svc1-through", "svc1-return", "svc1-both-through", "svc1-both-return", "mandatory")
    fields = ("won", "rescue", "only_before", "visible", "got_service_only")
    verify_counts("На каком ходу нужен заезд к сервису", [[by_kind[k][f] for f in fields] for k in kinds])
    one = read(HERE / "postskills48/analysis-1000.json")["counts"]
    two = read(HERE / "secondskills48/result.json")["counts"]
    expected = []
    for j in ("1", "2", "3", "4", ""):
        v = one["mandatory-" + j if j else "mandatory"]
        w = two["depth" + j if j else "total"]
        require(v["maps"] == v["won"] + v["rescue"] + w["maps"], j)
        expected.append([v["won"], v["rescue"], w["solved"], w["maps"] - w["solved"]])
    verify_counts("Сколько карт удалось пройти после двух замен", expected)

    root = HERE / "fullfail48"
    table = read(root / "opportunities.json")
    full = read(root / "result.json")
    require(table["analysis"] == digest(HERE / "service_opfull48.py"), root)
    require(table["source"] == digest(root / "result.json") and full["returns"] == digest(root / "returns.npy"), root)
    require(full["registration"] == digest(root / "registration.json"), root)
    require(read(root / "registration.json")["code"] == digest(HERE / "service_fullfail48.py"), root)
    selected = [table["by_service"][k] for k in ("optional", "on_path", "detour")] + [table["counts"]]
    fields = ("won", "maps", "failed", "rescue", "first", "later", "near_only")
    require(table["counts"]["rescue"] == full["counts"]["all"]["parents"], root)
    verify_counts("Где на учебной карте помогает замена одного хода", [[row[f] for f in fields] for row in selected])

    cycles = read(HERE / "cycle48/result.json")["counts"]
    early = read(HERE / "beforecycle48/result.json")["counts"]
    inside = read(HERE / "cycleall48/result.json")["counts"]
    expected = []
    for status in ("EMPTY", "BROKEN", "LIMIT", "failed"):
        loop = cycles["cycle" if status == "failed" else status + "_cycle"]
        key = "all" if status == "failed" else status
        expected.append([cycles[status]["maps"], loop["maps"], loop["extra"],
                         early[key]["solved"], inside[key]["solved"], early[key]["both"]])
    verify_counts("Как часто агент повторяет маршрут", expected)

    root = HERE / "required62"
    data = read(root / "result.json")
    require(data["records"] == digest(root / "parents.json"), root)
    require(data["registration"] == digest(root / "registration.json"), root)
    require(read(root / "registration.json")["code"] == digest(HERE / "service_required62.py"), root)
    rows = read(root / "parents.json")
    require(len(rows) == len({row["id"] for row in rows}) == 62, root)
    expected = []
    for need in ("F", "R", "FR", "all"):
        subset = [row for row in rows if need == "all" or row["need"] == need]
        recorded = data["counts"]["need-" + need if need != "all" else need]
        split = Counter(row["reference"] for row in subset)
        first = [len(subset), sum(row["visit"] == "FR" for row in subset)]
        counts = [*first, *(split[k] for k in ("zero", "one", "two", "open")),
                  *(sum(row["observed"][k] for row in subset) for k in ("minus100", "minus50"))]
        fields = ("maps", "entry_FR", "ref_zero", "ref_one", "ref_two", "ref_open", "minus100", "minus50")
        require(counts == [recorded.get(k, 0) for k in fields], need)
        expected.append(counts)
    verify_counts("Где нужны оба вида обслуживания", expected)

    counts = read(HERE / "post48/coverage-4.json")
    require(counts["rotations"] == 4 and counts["parents"] == 960, "Ориентации")
    require(counts["driver"] == digest(HERE / "service_postcover48.py"), "Расчёт ориентаций")
    for g in range(4):
        require(counts["source"][str(g)] == digest(HERE / f"post48/{g}/result.json"), g)
    expected = []
    for metric in ("greedy", "start", "later", "any"):
        v = counts[metric]
        histogram = v["count_histogram"]
        require(sum(histogram.values()) == 960, metric)
        require(960 - histogram["0"] == v["union"] and histogram["4"] == v["intersection"], metric)
        require(sum(int(k) * n for k, n in histogram.items()) == sum(v["by_orientation"]), metric)
        expected.append([*v["by_orientation"], v["intersection"], v["union"]])
    verify_counts("Как влияет поворот учебной карты", expected)
    print("Сверены семь таблиц по сервисам, заменам команд, циклам и поворотам.")


def check_retention():
    title = "Как шесть методов удерживают 49 финишей"
    root = HERE / "family49"
    reg = read(root / "registration.json")
    cap = read(root / "complete.json")
    methods = reg["methods"]
    _, rows = report_table(title)
    require([a[0] for a in rows] == [m.upper() for m in methods], title)
    runs = {b: read(HERE / f"family49-checked/retry-aware-complete-{b}-g32.json") for b in (1024, 4096)}
    expected = []
    observed = {}
    for budget, data in runs.items():
        require(data["code"] == digest(HERE / "service_family49_check_v2.py"), title)
        require(data["registration"] == cap["registration"] == digest(root / "registration.json"), title)
        for tag, rec in data["details"].items():
            f = HERE / "runs" / tag / str(budget)
            require(digest(f / "summary.json") == rec["source"], tag)
            summary = read(f / "summary.json")
            require(summary["weights"] == rec["weights"] and summary["dev"] == rec["dev"], tag)
            require(all(rec["counts"][k] == summary[k] for k in ("groups", "updates", "commands")), tag)
            require(summary["initial_dev"] == 49, tag)
            observed[tag] = rec
    require(len(observed) == 48 and len(cap["outcomes"]) == sum(len(v["details"]) for v in runs.values()) == 92, title)
    require(sum(v["counts"]["rides"] for v in observed.values()) == 3460, title)
    for method in methods:
        scores = []
        for data in runs.values():
            group = [v for v in data["details"].values() if v["method"] == method and v["seed"] == reg["seed"]]
            require(len(group) == len({(v["lesson"], v["g"]) for v in group}) == 6, method)
            scores.append(sum(v["dev"] == 49 for v in group))
        scores.extend(sum(v["counts"][k] for v in group) for k in ("commands", "accepted", "groups", "updates"))
        changes = 0
        for tag, record in runs[4096]["details"].items():
            if record["method"] != method or record["seed"] != reg["seed"]:
                continue
            parent = HERE / reg["source"][record["lesson"]]
            old = {v["name"]: v for v in read(parent / "dev/rides.json")}
            new = {v["name"]: v for v in read(HERE / "runs" / tag / "4096/dev/rides.json")}
            require(len(old) == 100 and set(old) == set(new), tag)
            require(not any(new[n]["success"] and not old[n]["success"] for n in old), tag)
            changes += sum(new[n]["commands"] != old[n]["commands"] for n in old)
        scores.append(changes)
        expected.append(scores)
    verify_counts(title, expected)
    repeats = [v for data in runs.values() for v in data["details"].values() if v["seed"] != reg["seed"]]
    require(len(repeats) == 20 and sum(v["dev"] == 49 for v in repeats) == 9, title)
    gspo = [v for v in repeats if v["method"] == "gspo"]
    require(len(gspo) == 4 and all(v["g"] == 32 for v in gspo) and sum(v["dev"] == 49 for v in gspo) == 1, title)
    print("Сверены 72 основные и 20 повторных оценок шести методов фазы 187.")


@lru_cache(maxsize=1)
def cohort_source(last):
    from service_dev_cohort import compare
    return compare(last)


def check_cohorts():
    heading = "Совпадают ли маршруты при 49 финишах"
    _, rows = report_table(heading)
    prev, expected = 0, []
    for row in rows:
        href = re.fullmatch(r"\[(\d+)\]\(\.\./\.\./results/E-0103/service-followup/dev-49-through-\1\.json\)", row[0])
        require(href, row[0])
        last = int(href[1])
        require(last > prev, row[0])
        src = cohort_source(last)
        saved = read(FOLLOWUP / f"dev-49-through-{last}.json")
        for key in ("first", "last", "source", "snapshots", "weight_sets", "branches", "common_success_set",
                    "distinct_tapes", "exact_commands_all", "exact_commands_among_first_wins",
                    "all_commands_range", "won_commands_range"):
            require(src[key] == saved[key], (last, key))
        keys=("shared_wins","union_wins","success_sets")
        if last in (170,173,176,187):
            require(not any(k in saved for k in keys),row[0])
        else:
            require(all(src[k]==saved[k] for k in keys),row[0])
        if last<=214:
            require(src["common_success_set"] and src["shared_wins"]==src["union_wins"]==49,row[0])
        elif last==215:
            require(not src["common_success_set"] and (src["success_sets"],src["shared_wins"],src["union_wins"])==(3,47,51),row[0])
            require("47 карт прошли все сети, 51 карту прошла хотя бы одна" in text(REPORT),heading)
        else:
            require(not src["common_success_set"] and src["shared_wins"]<=47 and src["union_wins"]>=51,row[0])
        require({x["point"]: x for x in src["samples"]} == {x["point"]: x for x in saved["samples"]}
                and len(saved["samples"]) == saved["snapshots"], row[0])
        expected.append([src[k] for k in ("snapshots", "weight_sets", "branches", "distinct_tapes",
                                          "exact_commands_all", "exact_commands_among_first_wins")])
        prev = last
    verify_counts(heading, expected)
    print(f"Число сверенных оценок с 49 финишами после RL по фазу {prev} — {expected[-1][0]}.")


def check_coverage():
    title = "Какие сети решают другие карты"
    base = FOLLOWUP / "coverage-80-194.json"
    detail = FOLLOWUP / "coverage-80-194-differences.json"
    data, pairs = read(base), read(detail)
    require(data["code"] == digest(HERE / "service_coverage49.py") and data["audit"] == digest(AUDIT / "through-194.json"), base)
    require(pairs["source"] == digest(base) and pairs["tool"] == digest(HERE / "service_coverage_pairs49.py"), detail)
    require(data["all"]["count"] == 3605 and data["online"]["count"] == 2589 and len(pairs["rows"]) == 24, title)
    rows = []
    for score in range(49, 45, -1):
        block = data["by_dev"][str(score)]
        extra = block["extra"]
        require(sum(extra.values()) == block["count"], score)
        rows.append([block["count"], block["weights"], block["count"]-extra["0"], max(map(int, extra))])
    require([r[0] for r in report_table(title)[1]] == ["49","48","47","46"], title)
    verify_counts(title, rows)
    local, = (p for p in pairs["rows"] if p["point"] == "skillorder48/localreverse/128")
    require(local["gained"]["on_path"] == local["gained"]["n"] == 7 and local["lost"]["n"] == 10, title)
    require(local["gained"]["first"] == 5 and local["lost"]["first"] == 6, title)
    print("Сверены группы от 46 до 49 финишей и дополнительные победы фазы 181.")


def check_greedy_recall():
    title = "Закрепились ли удачные пробы при повторении"
    root = HERE / "recall-transfer195"
    data = read(root / "result.json")
    reg = read(root / "registration.json")
    require(data["registration"] == digest(root / "registration.json"), title)
    require(reg["complete"] == digest(HERE / "recall49/complete.json"), title)
    require(reg["code"] == digest(HERE / "service_recalltransfer195.py"), title)
    grouped, by_arm = {}, Counter()
    count = commands = 0
    for p in data["samples"]:
        stem = f"grpo-g4-recall49-{p['actor']}-{p['lesson']}-{p['arm']}-s{p['seed']}-recall49"
        require(p["source"] == digest(HERE / "runs" / stem / "8192/summary.json"), stem)
        require(p["initial"] == digest(root / (p["actor"]+".json")), stem)
        require(p["final"] == digest(root / (stem+".json")), stem)
        block = grouped.setdefault(p["lesson"], Counter())
        block.update(p["outcomes"]["old"])
        for k in ("wins", "n"):
            block["rollout_"+k] += p["sampled"]["old"].get(k, 0)
        count += sum(x["n"] for x in p["outcomes"].values())
        commands += sum(x.get("commands", 0) for x in p["sampled"].values())
        by_arm[p["arm"]] += p["outcomes"]["old"]["plus"]
    require(commands == data["commands"] == 311632 and count == data["greedy_rides"] == 2652, title)
    require(by_arm["plain"] == 0 and by_arm["separate"] == 7 and data["controls"] == 221, title)
    _, rows = report_table(title)
    for k, row in zip(("random", "recover", "trade"), rows, strict=True):
        t = grouped[k]
        require(t["n"] == 116, row)
        actual = [f"{t['rollout_wins']} / {t['rollout_n']}", f"{t['sampled']} / {t['shown']}", str(t["sampled_kept"])]
        if k == "random":
            require(t["shown"] == t["rollout_n"] == 0, row)
            actual = ["—"] * 3
        require(row[1:] == actual + [str(t["plus"])], row)
    require(sum(t["sampled_kept"] for t in grouped.values()) == 1 and sum(t["sampled"] for t in grouped.values()) == 136, title)
    print("Сверены 2652 учебные поездки после повтора потерь и 136 пар с успешными пробами.")


def check_first_repeat():
    title = "Повторился ли эффект на двух сетях с 49 финишами"
    expected, differences = [], []
    for phase, folder in [(193, "first100"), (196, "first50"), (212,"firstmargin49")]:
        root = HERE / folder
        audit = read(HERE / f"initial-consistency/{phase}/online.json")
        require(audit["driver"] == digest(HERE / "service_initial_consistency.py"), phase)
        if phase==212:
            require(audit["reference"]==193 and audit["wrapper"]==digest(HERE/"service_initial_margin_check.py"),phase)
            protection=sum(not v["online"] and v["dev"]["lost"]==1 and v["train"]["four-fit"]["lost"]==0 for v in audit["points"].values())
            require(protection==3,phase)
        require(audit["preparation"] == digest(root / "nominations.json"), phase)
        require(audit["complete"] == digest(root / "complete.json"), phase)
        control = {v["name"] for v in read(root / "direct/0/dev/rides.json") if v["success"]}
        totals = Counter()
        for path, point in audit["points"].items():
            dev = point["dev"]
            after = point["online"]
            totals[after] += 1
            if after:
                require(read(HERE / path / "summary.json")["stage"] == 51 and dev["matched"] == 100, path)
                totals["same"] += int(dev["wins"] == 49)
                totals["one"] += int((dev["gained"], dev["lost"]) == (1,5))
            if (dev["gained"], dev["lost"]) == (2,5):
                totals[("two",after)] += 1
                if not after:
                    now = {v["name"] for v in read(HERE / path / "dev/rides.json") if v["success"]}
                    differences.append((now-control, control-now))
                    if path == folder + "/firstfourfree1/0":
                        require(dev["changed"] == 12, path)
                        require(read(HERE / path / "config.json")["synthesis"] == [[71,1.0]], path)
        expected.append([totals[False],totals[("two",False)],totals[True],totals["same"],totals[("two",True)],totals["one"]])
    require(len(differences) == 14 and all(d == differences[0] for d in differences), title)
    for path,point in audit["points"].items():
        if point["dev"]["gained"]:
            now={r["name"]for r in read(HERE/path/"dev/rides.json")if r["success"]}
            require(now-control<=differences[0][0] and control-now==differences[0][1],path)
    require(tuple(map(len,differences[0])) == (2,5), title)
    verify_counts(title, expected)
    print("Сверены 64 варианта подготовки первой команды и 131 оценка после GRPO.")


def check_group_learning(n, title):
    root = HERE / f"group-retention{n}"
    phase = HERE / {197: "grouprecall49", 201: "recall176"}[n]
    result = read(root / "result.json")
    reg = read(root / "registration.json")
    require(result["complete"] == digest(phase / "complete.json") and result["registration"] == digest(root / "registration.json"), n)
    require(reg["code"] == digest(HERE / "service_groupretention.py"), n)
    events = read(root / "first-choice/result.json")
    meta = read(root / "first-choice/registration.json")
    require(events["registration"] == digest(root / "first-choice/registration.json"), n)
    require(meta["code"] == digest(HERE / "service_groupchoice.py") and meta["earlier"] == digest(root / "result.json"), n)
    expected, total, seen = [], Counter(), set()
    for g in (4,16,32):
        counters, old, sample, kept = Counter(), Counter(), Counter(), Counter()
        block = [p for p in result["samples"] if p["group"] == g]
        require(len(block) == 2*len(reg["actors"]), n)
        for p in block:
            key = (p["actor"],p["seed"],g)
            require(key not in seen and p["actor"] in reg["actors"] and p["seed"] in reg["seeds"], key)
            seen.add(key)
            folder = f"grpo-g{g}-grouprecall49-{p['actor']}-s{p['seed']}-{phase.name}"
            require(p["tape"] == digest(root / (folder+".json")), folder)
            counters.update(p["counts"])
            old.update(p["outcomes"]["old"])
            sample.update(p["sampled"]["old"])
            kept.update(p["outcomes"]["both"])
        require(sample["n"] == len(block)*16*g and old["shown"] == old["n"], n)
        expected.append([counters["commands"],counters["empty"],counters["groups"],sample["wins"],sample["n"],
            old["sampled"],old["n"],old["sampled_kept"],old["after"],kept["minus"],kept["n"],
            *(sum(p["dev"][i]==49 for p in block) for i in [0,1])])
        total.update(wins=sample["wins"], commands=counters["commands"], rides=old["n"]+kept["n"])
    require(result["commands"] == total["commands"] and result["greedy_rides"] == total["rides"], n)
    require([r[0] for r in report_table(title)[1]] == ["4","16","32"], title)
    verify_counts(title, expected)
    records = events["events"]
    require(len(records)==total["wins"], title)
    for actor, item in events["tables"].items():
        require(item["source"] == digest(root / f"first-choice/{actor}.json"), actor)
    valid = [e for e in records if e["single"]]
    result_tuple = (len(records), sum(p["unique"] for p in events["tables"].values()),
        sum(p["single"] for p in events["tables"].values()), len(valid),
        sum(p["gap1"] < p["gap0"] for p in valid), sum(p["chosen"] for p in valid))
    if n == 197:
        require(result_tuple == (1575,338,150,955,407,5), title)
    if n == 201:
        require(result_tuple == (1344,269,114,722,349,3), title)
    print(f"Фаза {n}. Сверены ветви GRPO ({len(seen)}) и удачные пробы ({len(records)}).")


def check_group197():
    check_group_learning(197, "Помогло ли большее число поездок с одного старта")


def check_group201():
    check_group_learning(201, "Повтор сравнения на одинаковых потерях")


def check_guard():
    title = "Сколько даёт сохранение прежних команд"
    root = HERE / "guard49"
    reg = read(root / "registration.json")
    report = read(root / "complete.json")
    require(report["registration"] == digest(root / "registration.json"), title)
    expected = []
    protected = []
    for p in read(root / "nominations.json")["points"]:
        arm = p["arm"]
        path = root / arm / "0"
        cfg = read(path / "config.json")
        require(cfg["registration"] == report["registration"] and cfg["protected_changes"] == p["protected_changes"], path)
        weights = digest(path / "weights.pt")
        assessment = read(path / "service-assessment.json")
        require(weights == p["weights"] == assessment["weights"] and assessment["bank"] == reg["skills_val"], path)
        records = assessment["rides"]
        require(len(records)==len({t["name"] for t in records})==200, path)
        required = [t for t in records if t["family"] != "svc1-skip"]
        require(len(required) == 160 and sum(t["success"] for t in required) == p["mandatory"], path)
        require(sum(t["success"] for t in records) == p["service"], path)
        require(sum(t["success"] for t in read(path / "dev/rides.json")) == p["dev"], path)
        if arm.endswith(("keep","half")):
            require(p["protected_changes"] == 0, path)
            protected.append(p["dev"])
        if arm != "direct" and not arm.startswith("before"):
            continue
        scores = []
        for b in [1024,4096]:
            item, = (x for x in report["outcomes"] if x["origin"] == f"guard49-{arm}-0" and x["budget"] == b)
            folder = HERE / f"runs/grpo-g4-guard49-{arm}-0-s95002-elite-transfer/{b}"
            require(item["weights"] == digest(folder/"weights.pt"), item["origin"])
            require(item["dev"] == sum(t["success"] for t in read(folder/"dev/rides.json")), item["origin"])
            scores.append(item["dev"])
        expected.append([p[k] for k in ("protected_changes", "mandatory", "service", "dev")] + scores)
    require(len(protected)==8 and (min(protected),max(protected))==(45,48), title)
    verify_counts(title, expected)
    print("Сверены 17 вариантов переноса выходного слоя и обе оценки GRPO для таблицы фазы 199.")


def check_unit_transfer():
    root = HERE/"keepunit49"
    report = read(root/"complete.json")
    reg = read(root/"registration.json")
    require(report["registration"]==digest(root/"registration.json") and reg["unit"]==30, root)
    points = read(root/"nominations.json")["points"]
    require(len(points)==17 and len(report["outcomes"])==34, root)
    source = {t["name"]:t for t in read(root/"direct/0/dev/rides.json")}
    same,control = [],None
    for p in points:
        arm = p["arm"]
        folder = root/arm/"0"
        require(p["weights"]==digest(folder/"weights.pt"), folder)
        before = {t["name"]:t for t in read(folder/"dev/rides.json")}
        require(len(before)==100 and before.keys()==source.keys(), folder)
        require(p["dev"]==sum(t["success"] for t in before.values()), folder)
        changes = sum(t["commands"]!=source[k]["commands"] for k,t in before.items())
        gained = sum(t["success"] and not source[k]["success"] for k,t in before.items())
        lost = sum(not t["success"] and source[k]["success"] for k,t in before.items())
        if arm.endswith(("bias","input20","input80")):
            require(p["protected_changes"]==gained==lost==0 and p["dev"]==49, arm)
            same.append(changes)
        if arm=="localraiseraw":
            control = (changes,gained,lost)
        for b in (1024,4096):
            row, = (v for v in report["outcomes"] if v["origin"]==f"keepunit49-{arm}-0" and v["budget"]==b)
            path = HERE/f"runs/grpo-g4-keepunit49-{arm}-0-s95002-elite-transfer/{b}"
            require(digest(path/"weights.pt")==row["weights"], path)
            require(p["dev"]==row["dev"]==sum(t["success"] for t in read(path/"dev/rides.json")), path)
    para, = (s for s in text(REPORT).splitlines() if s.startswith("В [фазе 202]"))
    require(control==(27,1,5) and "на 27 картах dev, добавил один финиш и потерял пять" in para, root)
    require(Counter(same)=={0:7,2:2} and "все девять вариантов прошли те же 49 карт" in para and
            "В семи полностью совпали команды на всех 100 картах, в двух изменились только по две поездки" in para, root)
    require("17 ветвей на обоих порогах" in para, root)
    print("Сверены 17 переносов одного нейрона, полные последовательности команд и 34 оценки GRPO.")


def check_cycle_grid():
    from itertools import product
    title = "Как температура и шаг обучения влияют на циклы"
    grid = HERE/"cycletemp49"
    root = HERE/"cycletransfer204"
    report = read(root/"result.json")
    reg = read(root/"registration.json")
    require(report["registration"]==digest(root/"registration.json") and report["complete"]==digest(grid/"complete.json"), root)
    require(reg["code"]==digest(HERE/"service_cycle_transfer204.py") and reg["grid"]==digest(grid/"registration.json"), root)
    require(reg["controls"]==digest(HERE/"cyclelesson48/complete.json"), root)
    names, rows = report_table(title)
    require(len(rows)==8 and len(report["results"])==32 and len(names)==8, title)
    require(names[3:]==["Новых / потеряно","Вышли из цикла / доехали","Сохранили из 132","GRPO, dev","GSPO, dev"], title)
    base = HERE/"sequence176"
    meta = read(base/"registration.json")
    require(meta["weights"]["eachnativefull"]==reg["source"]["new"],base)
    actor = base/"eachnativefull"
    files = read(actor/"result.json")["files"]
    prior_wins = set()
    for name,value in files.items():
        require(value==digest(actor/name), name)
        prior_wins.update(t["name"] for t in read(actor/name) if t["success"])
    require(len(prior_wins)==389, base)
    families = {}
    for location in (grid,HERE/"cyclelesson48"):
        m = read(location/"complete.json")
        for p in m["outcomes"]+m["repeat"]:
            if p["lesson"]!="within" or p["planned_groups"]!=66:
                continue
            key = p.get("parent","ref"),p.get("temp",.1),p.get("lr",.000025),p["method"],p["seed"]
            require(key not in families, key)
            families[key]=p
    require(len(families)==32,root)
    expected={}
    tried=Counter()
    gained={"ref":set(),"new":set()}
    for tag,p in report["results"].items():
        f = root/(tag+".json")
        d = read(f)
        key = (p["actor"],p["temperature"],p["lr"],p["method"],p["seed"])
        source = families[key]
        require(p["receipt"]==digest(f) and d["registration"]==report["registration"], f)
        require(p["dev"]==source["dev"] and d["weights"]==source["weights"], f)
        require([v["task"] for v in d["entries"]]==reg["tasks"][str(p["seed"])] and len(d["entries"])==44, f)
        hard = d["entries"][:11]
        prior = reg["before"][p["actor"]]
        cyclic = [v for v in hard if prior[v["task"]]["period"]]
        require(len(cyclic)==(11 if p["actor"]=="ref" else 6), f)
        s = p["hard"]
        require(s["won"]==sum(v["ride"]["success"] for v in hard), f)
        before = set() if p["actor"]=="ref" else {v["ride"]["name"] for v in hard}&prior_wins
        after = {v["ride"]["name"] for v in hard if v["ride"]["success"]}
        require(len(before)==(0 if p["actor"]=="ref" else 4) and s["gained"]==len(after-before) and s["lost"]==len(before-after), f)
        origin = "cyclelesson48" if source["origin"].startswith("cyclelesson48-") else "cycletemp49"
        location = HERE/"runs"/f'{p["method"]}-g4-{source["origin"]}-s{p["seed"]}-{origin}'
        groups = location/"groups.jsonl"
        require(d["groups"]==digest(groups) and d["summary"]==digest(location/str(source["commands"])/"summary.json"),f)
        hard_ids = {x["task"] for x in hard if x["ride"]["name"] not in before}
        tape = [json.loads(v) for v in groups.read_bytes().splitlines()]
        require(len(tape)==66 and all(len(v["rides"])==4 for v in tape), f)
        require(Counter(g["task"] for g in tape if g["task"] in hard_ids)=={k:3 for k in hard_ids}, f)
        tried[p["actor"]] += len({g["task"] for g in tape if g["task"] in hard_ids and any(w["success"] for w in g["rides"])})
        gained[p["actor"]].update(after-before)
        require(s["escaped"]==sum(not v["period"] for v in cyclic) and s["rescued"]==sum(v["ride"]["success"] for v in cyclic), f)
        require(p["retained"]["won"]==sum(v["ride"]["success"] for v in d["entries"][11:]), f)
        require(key not in expected,key)
        expected[key]=p
    groups = product(("ref","new"),(.1,.05),(.000025,.0001))
    for row,(actor,temp,lr) in zip(rows,groups,strict=True):
        points = [expected[actor,temp,lr,m,s] for m,s in product(("grpo","gspo"),(95002,95003))]
        def total(k):return sum(x["hard"][k] for x in points)
        pair = lambda i:" / ".join(str(x["dev"]) for x in points[i:i+2])
        require(row==["144" if actor=="ref" else "176",f"{temp:.2f}".replace(".",","),str(round(lr*1000000)),
            f'{total("gained")} / {total("lost")}',f'{total("escaped")} / {total("rescued")}',
            str(sum(x["retained"]["won"] for x in points)),pair(0),pair(2)],row)
    paragraph, = (s for s in text(REPORT).splitlines() if s.startswith("**Сеть 176 освоила"))
    require(tried=={"ref":160,"new":93} and len(gained["ref"])==6 and gained["new"]=={"e93-train-islands-075"}, title)
    require("в 93 парах" in paragraph and "был в 160" in paragraph and "e93-train-islands-075" in paragraph,title)
    print("Сверены 32 ветви на картах с циклами и 1408 самостоятельных учебных поездок.")


def check_double_transfer():
    title = "Где улучшилось обслуживание и почему упал результат dev"
    root = HERE/"doublegain49"
    report = read(root/"complete.json")
    reg = read(root/"registration.json")
    require(report["registration"]==digest(root/"registration.json"), root)
    val_path = HERE/"service-skills-v1/validation.json"
    old = read(HERE/"service-skills-v1/train.json")
    val = read(val_path)
    require(reg["skills_val"]==digest(val_path), val_path)
    groups = {v["name"]:k for k,records in val.items() for v in records}
    classes = read(HERE/"service-analysis-20261213/definitions.json")["maps"]
    category = {k:v["kind"] for k,v in classes.items()}
    require(Counter(groups.values())=={k:40 for k in ("through","return","both-through","both-return","skip")},val_path)
    require(Counter(category.values())=={"optional":15,"on_path":77,"detour":8}, root)
    def verify(path,p):
        v = read(path/"service-assessment.json")
        require(v["weights"]==p["weights"]==digest(path/"weights.pt") and v["bank"]==reg["skills_val"], path)
        dev = {t["name"]:t for t in read(path/"dev/rides.json")}
        require(dev.keys()==category.keys() and p["dev"]==sum(t["success"] for t in dev.values()), path)
        won = {t["name"] for t in v["rides"] if t["success"]}
        require(len(v["rides"])==200 and {t["name"] for t in v["rides"]}==groups.keys(),path)
        counts = Counter(groups[k] for k in won)
        require(len(won)==p["service"] and len(won)-counts["skip"]==p["mandatory"],path)
        return won,dev,[counts["through"]+counts["return"],counts["both-through"]+counts["both-return"],counts["skip"],len(won),p["dev"]]
    pts = {p["arm"]:p for p in read(root/"nominations.json")["points"]}
    require(len(pts)==19 and len(report["outcomes"])==38,root)
    first,control = {},{}
    for arm,p in pts.items():
        w,d,values = verify(root/arm/"0",p)
        first[arm] = w,d
        for b in (1024,4096):
            row, = (v for v in report["outcomes"] if v["origin"]==f"doublegain49-{arm}-0" and v["budget"]==b)
            path = HERE/f"runs/grpo-g4-doublegain49-{arm}-0-s95002-elite-transfer/{b}"
            verify(path,row)
            values.append(row["dev"])
        control[arm] = values
    picks = ["direct","station0","station4","rest4","all4","all5"]
    verify_counts(title,[control[k] for k in picks])
    names,table = report_table(title)
    require([row[0] for row in table]==["Исходная сеть","6,25% по 20 входам","75% по 20 входам","75% по остальным 63","75% по всем 83","100% по всем 83"],title)
    require(names[1:4]==["Один сервис из 80","Оба из 80","Необязательно из 40"],title)
    for k in picks[1:]:
        require(pts[k]["details"]==dict(part=k[:-1],scale=reg["scales"][int(k[-1])]), k)
    w0,d0 = first["direct"]
    w1,d1 = first["all4"]
    require(Counter(groups[k] for k in w1-w0)=={"through":3,"return":1,"both-through":9,"both-return":4,"skip":6},root)
    require(Counter(groups[k] for k in w0-w1)=={"through":1,"skip":3},root)
    added = [k for k in d0 if d1[k]["success"]>d0[k]["success"]]
    gone = [k for k in d0 if d1[k]["success"]<d0[k]["success"]]
    require(Counter(category[k] for k in added)=={"on_path":1} and Counter(category[k] for k in gone)=={"on_path":9,"optional":1},root)
    require(sum(d1[k]["commands"][0]!=d0[k]["commands"][0] for k in gone)==4,root)
    route = [v for v in classes.values() if v["kind"]=="detour"]
    require(len(route)==8 and (min(v["geometric"] for v in route),max(v["geometric"] for v in route))==(17,51),root)
    require(all(1<=v["feasible"]-v["geometric"]<=4 for v in route),root)
    import statistics
    for bank,n in ((old,200),(val,40)):
        short = [t for entries in bank.values() for t in entries if 1<=t["feasible_length"]-t["shortest"]<=4]
        require(len(short)==n and statistics.median(v["shortest"] for v in short)==8, root)
    for lo,hi,c in [(1,4,(40,10,12)),(5,8,(40,6,14)),(9,24,(80,0,6))]:
        use = {t["name"] for entries in val.values() for t in entries if lo<=t["feasible_length"]-t["shortest"]<=hi}
        require((len(use),len(use&w0),len(use&w1))==c,title)
    print("Сверены 19 вариантов переноса, 38 продолжений GRPO и группы по длине объезда.")


def check_short_decks():
    import statistics
    root=HERE/"short-detours-v2"
    doc=root/"README.md"
    body=text(doc)
    ref=HERE/"short-reference-v1"
    reg=read(root/"design.json")
    proof=read(root/"checks.json")
    summary=read(ref/"result.json")
    require(proof["design"]==digest(root/"design.json") and reg["code"]==digest(HERE/"service_shortdetours_v2.py"),root)
    require(proof["unique_tasks"]==proof["optimal_lengths_verified"]==proof["independent_geometries"]==600,root)
    require(summary["registration"]==digest(ref/"registration.json") and read(ref/"registration.json")["checks"]==digest(root/"checks.json"),ref)
    used=set()
    stats={}
    for split,n in [("train",500),("validation",100)]:
        path=root/(split+"-checks.json")
        data=read(path)
        require(proof["splits"][split]==digest(path) and data["count"]==n and data["design"]==proof["design"],path)
        require(all(digest(root/name)==sha for name,sha in data["files"].items()),path)
        old=HERE/"service-skills-v1"/(split+".json")
        require(data["control"]==digest(old),old)
        newer=[v for g in read(root/(split+".json")).values() for v in g]
        older=[v for g in read(old).values() for v in g if v["band"] in (3,4)]
        require(len(newer)==len(older)==n,split)
        for u,v in zip(newer,older,strict=True):
            require(all(u[k]==v[k] for k in ("group","index","heading","side","first_site","required","topology","band")),u["name"])
            for p in (u,v):
                require(p["geometry"] not in used and split in p["name"],p["name"])
                used.add(p["geometry"])
        for mode,bank in [("short",newer),("long",older)]:
            required=[v for v in bank if v["required"]]
            require(len(required)==n*4//5 and statistics.median(v["shortest"]for v in required)==26,mode)
            require(Counter(v["required"]for v in required)=={k:n//5 for k in ("F","R","FR","RF")},mode)
            require(Counter(v["heading"]for v in required)=={k:n//5 for k in range(4)},mode)
            require(Counter(v["side"]for v in required)=={k:2*n//5 for k in range(2)},mode)
            if mode=="short":
                extra=Counter(v["feasible_length"]-v["shortest"]for v in required)
                line,=(s for s in body.splitlines() if f"]({split}-checks.json) |" in s)
                require(sum(extra[k]for k in range(1,5))==len(required) and line.endswith(" | ".join(str(extra[k])for k in range(1,5))+" |"),line)
            for actor in ("winner","early"):
                folder=ref/actor/split/mode
                s=summary["results"][actor][split][mode]
                require(s["file"]==digest(folder/"result.json"),folder)
                details=read(folder/"result.json")
                observed=[]
                for i in range(0,n,20):
                    f=folder/f"{i:04d}.json"
                    require(digest(f)==details["files"][f.name],f)
                    block=read(f)
                    require(block["registration"]==summary["registration"] and block["weights"]==details["weights"],f)
                    observed.extend(block["rides"])
                require([t["name"]for t in observed]==[v["name"]for v in bank],folder)
                wins=Counter(len(v["required"])for v,t in zip(bank,observed,strict=True) if t["success"])
                result=(sum(wins.values()),wins[1]+wins[2],wins[2])
                require(result==tuple(s["counts"][k]for k in ("won","mandatory","both")),folder)
                stats[actor,mode,split]=result
    for actor,n in (("winner",176),("early",205)):
        for mode,span in (("short","1–4"),("long","9–24")):
            a,b,c=stats[actor,mode,"train"]
            d,e,f=stats[actor,mode,"validation"]
            require(f"| {n} | {span} | {a} | {b} ({c}) | {d} | {e} ({f}) |" in body,doc)
    print("Сверены 600 пар карт и 2400 исходных поездок на длинных и коротких объездах.")


def check_prior_experience():
    title = "Какие поездки использовать при повторной настройке"
    headers,rows = report_table(title)
    expect = [(198,"credit50post","minus50"),(200,"creditrecall49","separate"),
              (203,"credit100post","minus100"),(206,"credit176","eachnativefull")]
    require(len(rows)==4 and headers[1:]==["4 шага","16 шагов","64 шага","Прежние","Свои","Смесь","После GRPO"], title)
    specs = []
    def dev(f,p):
        rides = read(f/"dev/rides.json")
        require(len(rides)==len({t["name"] for t in rides})==100, f)
        require(p["weights"]==digest(f/"weights.pt") and p["dev"]==sum(t["success"] for t in rides),f)
        return p["dev"]
    for row,(n,folder,key) in zip(rows,expect,strict=True):
        root = HERE/folder
        reg = read(root/"registration.json")
        report = read(root/"complete.json")
        data = read(root/"nominations.json")
        pts = data["points"]
        require(report["registration"]==digest(root/"registration.json") and reg["parent"]==key, root)
        specs.append([reg[k] for k in ("reference","lr","temperature_prepare","arms","steps","G","T","columns","online","online_lr","train")])
        require(len(pts)==37 and reg["steps"]==[4,16,64],root)
        grid = {(arm,step) for arm in reg["arms"] for step in reg["steps"]}|{("direct",0)}
        require({(p["arm"],p["step"]) for p in pts}==grid, root)
        for p in pts:
            dev(root/p["arm"]/str(p["step"]),p)
        source, = (p for p in pts if p["arm"]=="direct")
        require(source["dev"]==49, source)
        totals=[]
        for axis in (4,16,64,"prior","own","joint"):
            group=[p for p in pts if (p["step"]==axis if isinstance(axis,int) else axis in p["arm"])]
            require(len(group)==12,root)
            totals.append(str(sum(p["dev"]==49 for p in group)))
        outcomes = report["outcomes"]+report["repeat"]
        for p in outcomes:
            require(p["origin"] in data["nominees"], p)
            dev(HERE/"runs"/f'grpo-g4-{p["origin"]}-s{p["seed"]}-elite-transfer'/str(p["budget"]),p)
        totals.append(str(sum(p["dev"]==49 for p in outcomes))+" / "+str(len(outcomes)))
        require(row[0].startswith(f"[{n}, ") and row[0].endswith(f"](../../results/E-0103/{folder}/nominations.json)") and row[1:]==totals,row)
    require(all(x==specs[0] for x in specs), title)
    print("Сверены 144 подготовки, четыре исходные сети и все продолжения GRPO.")


def check_short_timing():
    import numpy as np
    root=HERE/"short-choices-v1"
    doc=text(HERE/"short-detours-v2/README.md")
    result=read(root/"timing.json")
    require(result["code"]==digest(HERE/"service_short_timing.py"),root)
    pairs=HERE/"shorttiming49"
    reg=read(pairs/"registration.json")
    require(reg["timing"]==digest(root/"timing.json") and result["actor"]==reg["weights"],pairs)
    require(reg["selection"]==digest(pairs/"selection.json"),pairs)
    training=read(pairs/"selection.json")["train_index_step_seen_group"]
    require(training["paired"]==sorted(training["before"]+training["seen"]),pairs)
    require(len(training["before"])==len(training["seen"])==31 and
        Counter(c[-1] for c in training["before"])==Counter(c[-1] for c in training["seen"]),pairs)
    columns=[]
    for mode in ("short","long"):
        src=HERE/"short-returns-v1"/mode
        pick=root/mode
        m=result["banks"][mode]
        require(m["source"]==digest(src/"result.json") and m["choices"]==digest(pick/"result.json"),mode)
        chosen=read(pick/"result.json")
        require(chosen["views"]==digest(pick/"views.npz") and chosen["selected"]==digest(pick/"selected.json"),mode)
        require(read(src/"result.json")["data"]==digest(src/"returns.npy"),mode)
        counts=m["counts"]
        require(counts["conflicts"]==0 and counts["maps"]==400,mode)
        values=[counts["original"],counts["possible"]]
        for kind,names in (("view",("before_only","seen_only","both")),("time",("first_only","later_only","both"))):
            freq=Counter(z["all"][kind] for z in m["records"])
            for state in names:
                require(freq[state]==counts.get("all_"+kind+"_"+state,0)==counts.get("consistent_"+kind+"_"+state,0),mode)
                values.append(freq[state])
            require(sum(freq.values())==counts["possible"],mode)
        require(counts["original"]+counts["possible"]+counts["unresolved"]==400,mode)
        columns.append(values[1:])
        row=[*values[:5],counts["unresolved"]]
        label=f"short-returns-v1/{mode}/result.json) | "
        require(label+" | ".join(map(str,row))+" |" in text(REPORT),mode)
        with np.load(pick/"views.npz",allow_pickle=False) as data:
            use=(data["change"]>0)&(data["group"]<4)
            before=use&(data["seen"]==0)
            require(int(before.sum())==counts["chosen_before"] and (data["head"][before][:,[549,551]]==1).all(),mode)
            require(int((use&(data["step"]==0)).sum())==counts["chosen_first"],mode)
            require(int(use.sum())==counts["possible"],mode)
            if mode=="short":
                valid={(int(i),int(j),int(v),int(g)*10+int(b)) for i,j,v,g,b in zip(
                    *(data[k][use]for k in ("index","step","seen","group","band")),strict=True) if j>0}
                for seen,part in enumerate(("before","seen")):
                    examples=training[part]
                    require(all(p[2]==seen and tuple(p) in valid for p in examples),part)
                require(f"На {values[2]} из {values[1]} исправимых коротких объездов" in text(REPORT),mode)
                require(f"только первый ход мог спасти {values[5]} карт" in text(REPORT),mode)
    block=doc.split("## Когда ещё можно исправить ход",1)[1].split("## Проверка",1)[0]
    table=[line for line in block.splitlines() if line.startswith("| ")][1:]
    require(len(table)==7,doc[:50])
    for row,pair in zip(table,zip(*columns,strict=True),strict=True):
        require([int(v.strip(" *")) for v in row.split("|")[2:4]]==list(pair),row)
    print("Сверены 800 обязательных упражнений, моменты исправлений и 31 пара учебных примеров.")


def check_dose_match():
    report=text(REPORT)
    for n,name in ((8,"reludose49"),(4,"selectdose49")):
        root=HERE/name
        config=digest(root/"registration.json")
        final=read(root/"complete.json")
        require(final["registration"]==config,name)
        proposals=read(root/"nominations.json")
        rows=proposals["nominees"]
        require(list(rows.values())==proposals["points"],name)
        seals={}
        for tag,w in rows.items():
            f=root/w["arm"]/"0"
            spec=read(f/"config.json")
            require(spec["registration"]==config,tag)
            summary=read(f/"summary.json")
            require(summary["dev"]==w["dev"] and summary["weights"]==w["weights"]==digest(f/"weights.pt"),tag)
            require(sum(t["success"] for t in read(f/"dev/rides.json"))==w["dev"],tag)
            seals[w["arm"],0]=w["dev"]
        for p in final["outcomes"]:
            origin=p["origin"]
            k=rows[origin]["arm"],p["budget"]
            f=HERE/"runs"/f"grpo-g4-{origin}-s{p['seed']}-elite-transfer"/str(p["budget"])
            require(p["seed"]==95002 and k not in seals,k)
            require(read(f/"summary.json")["weights"]==p["weights"]==digest(f/"weights.pt"),k)
            require(sum(t["success"]for t in read(f/"dev/rides.json"))==p["dev"],k)
            seals[k]=p["dev"]
        require(len(seals)==3*len(rows),name)
        info={p["arm"]:p["details"]for p in rows.values()}
        changes=[]
        pairs=[]
        for i in range((len(info)-3)//2):
            a,b=f"scale{i}",f"threshold{i}"
            require(info[a]["changed"]==info[b]["changed"],name)
            changes.append(info[a]["changed"])
            pairs.append((a,b))
        require(len(pairs)==(9 if n==8 else 10),name)
        winner=max(v for (arm,k),v in seals.items() if arm not in ("direct","fold"))
        cells=[]
        for k in (0,1024,4096):
            results=Counter((seals[a,k]>seals[b,k])-(seals[a,k]<seals[b,k])for a,b in pairs)
            cells.append(" / ".join(str(results[i])for i in (1,0,-1)))
        want=f"/{name}/nominations.json) | {min(changes)}–{max(changes)} | {cells[0]} | {cells[1]} | [{cells[2]}](../../results/E-0103/{name}/complete.json) | {winner} |"
        require(want in report,want)
        if n==8:
            a,b=pairs[changes.index(176)]
            require(f"{seals[a,4096]} финишей при ослаблении веса и {seals[b,4096]} при повышении порога" in report,name)
            require(f'{info[b]["on_wins"]} против {info[a]["on_wins"]}' in report,name)
    print("Сверены 19 пар переноса при одинаковом числе изменённых решений до GRPO и после обоих бюджетов.")


def check_fixed_repeat():
    root=HERE/"fixedwake49"
    old=HERE/"wakecredit48"
    proof=read(root/"complete.json")
    config=read(root/"registration.json")
    require(proof["registration"]==digest(root/"registration.json"),root)
    require(len(proof["reused"])==10 and len(proof["outcomes"])==38,root)
    require(proof["reused"]==read(root/"check.json")["reused"],"Прежние пять ветвей")
    allrows=proof["outcomes"]+proof["reused"]
    source={(p["arm"],p["step"]):p for p in read(old/"nominations.json")["points"]}
    done={}
    scores={}
    for p in allrows:
        key=p["arm"],p["step"]
        expected=f"fixedwake49-{key[0]}-{key[1]}"
        if p in proof["reused"]:
            expected=config["reuse"][f"{key[0]}-{key[1]}"]
        require(p["origin"]==expected and source[key]["weights"]==p["source"],key)
        f=HERE/"runs"/f"grpo-g4-{expected}-s{p['seed']}-elite-transfer"/str(p["budget"])
        require(p["summary"]==digest(f/"summary.json") and p["weights"]==digest(f/"weights.pt"),f)
        require(p["dev"]==sum(v["success"]for v in read(f/"dev/rides.json")),f)
        ix=key,p["seed"],p["budget"]
        require(ix not in done,ix)
        done[ix]=p
        scores[key]=source[key]["dev"]
    require(len(scores)==12 and len(done)==48,root)
    report=text(REPORT)
    for n in (16,64):
        group=[key for key in scores if key[1]==n]
        require(len(group)==6,n)
        sides=[[done[key,seed,b]["dev"] for key in group for seed in config["seeds"]]for b in (1024,4096)]
        cells=[n,sum(scores[k]==49 for k in group),*(s.count(49) for s in sides),max(map(max,sides))]
        require("| "+" | ".join(map(str,cells))+" |" in report,cells)
    require(f'Всего в {sum(p["dev"]==scores[k] for (k,_,_),p in done.items())} из 48 замеров число финишей совпало с подготовкой' in report,"повтор фазы 190")
    omitted={k for k in scores if scores[k]==49 and f"{k[0]}-{k[1]}" not in config["reuse"]}
    require(omitted=={("tiedpriorrescue",16),("tiedownrescue",16)} and
        all(p["dev"]==49 for (key,_,_),p in done.items() if key in omitted),root)
    print("Сверены 48 сравнений фазы 210, включая десять результатов фазы 190.")


def check_movedose():
    root=HERE/"movedose49"
    cfg=read(root/"registration.json")
    result=read(root/"complete.json")
    require(result["registration"]==digest(root/"registration.json"),root)
    require(cfg["lessons"]==["move","equal","all"] and len(cfg["scales"])==7,root)
    props=read(root/"nominations.json")["nominees"]
    results=result["outcomes"]+result["repeat"]
    require(len(results)==48,root)
    def solved(p):
        return {row["name"]for row in read(p/"dev/rides.json")if row["success"]}
    sets={}
    for tag,v in props.items():
        p=root/v["arm"]/"0"
        require(digest(p/"weights.pt")==v["weights"],tag)
        ids=solved(p)
        require(len(ids)==v["dev"],p)
        sets[v["arm"],0]=ids
    for v in results:
        tag=v["origin"]
        reference=props[tag]
        p=HERE/"runs"/f"grpo-g4-{tag}-s{v['seed']}-elite-transfer"/str(v["budget"])
        require(digest(p/"weights.pt")==v["weights"],tag)
        ids=solved(p)
        require(len(ids)==v["dev"]==reference["dev"],p)
        if v["seed"]==cfg["seed"]:sets[reference["arm"],v["budget"]]=ids
    for b in (0,1024,4096):
        for i,k in enumerate(cfg["scales"]):
            batch=[sets[key+str(i),b] for key in cfg["lessons"]]
            if i<6:require(batch[0]==batch[1]==batch[2],(i,k,b))
            else:
                x,y,z=map(len,batch)
                count=len(set.intersection(*batch))
                require(k==.2 and f"0,20 результаты различались, {x}, {y} и {z} финиша с {count} общей победой" in text(REPORT),b)
    print("Сверены 21 тройка результатов с учётом перемещения и столкновений.")


def check_rotated_starts():
    import numpy as np
    root=HERE/"start176-d4"
    source=read(root/"result.json")
    transfer=read(root/"transfer.json")
    reg=read(root/"registration.json")
    require(source["registration"]==digest(root/"registration.json") and reg["code"]==digest(HERE/"service_start176_d4.py"),root)
    require(transfer["source"]==digest(root/"result.json") and transfer["actor"]==reg["actor"],root)
    require(transfer["code"]==digest(HERE/"service_start176_transfer.py"),root)
    require(sum(s["trials"] for s in source["counts"])==61440 and reg["orientations"]==8,root)
    bins=[]
    for i in range(0,960,reg["batch"]):
        file=root/f"{i:04d}.json.npz"
        require(source["files"][file.name]==digest(file),file)
        with np.load(file,allow_pickle=False) as t:
            bins.append((t["q"].argmax(1),t["r"]>0))
    action,won=[np.concatenate(v) for v in zip(*bins,strict=True)]
    require(len(action)==960*8,root)
    by_direction=[]
    for g in range(8):
        def direction(a):
            k=a%4
            if g>=4:k=(-k-int(a>=4))%4
            return 4*int(a>=4)+(k+g)%4
        by_direction.append([direction(a)for a in range(8)])
    order=np.array(by_direction)[None]
    success=np.take_along_axis(won.reshape(960,8,8),order,2)
    choose=np.take_along_axis(np.eye(8,dtype=bool)[action].reshape(960,8,8),order,2)
    losses=~(success[:,0]&choose[:,0]).any(1)
    groups=transfer["summary"]["8"]
    for name,keep in (("all",np.ones(960,dtype=bool)),("greedy_loss",losses),("greedy_wins",~losses)):
        original=success[keep,:1]
        other=success[keep,1:]
        greedy=other&choose[keep,1:]
        same=other&original
        self_only=greedy&original
        expected=dict(maps=keep.sum(),greedy=(keep&~losses).sum(),first_possible=original.any(2).sum(),
            any_in_any=success[keep].any((1,2)).sum(),nonnative_wins=other.sum(),first_transfers=same.sum(),
            mapped_self=greedy.sum(),first_self_only=self_only.sum(),usable_self_parents=self_only.any((1,2)).sum(),
            only_elsewhere=(~original.any((1,2))&other.any((1,2))).sum())
        require(all(groups[name][k]==v for k,v in expected.items()),(name,expected))
    body=text(REPORT)
    def fmt(n):
        return f"{n:,}".replace(","," ") if n>=10000 else str(n)
    for name in ("all","greedy_loss"):
        group=groups[name]
        for num,den in (("first_transfers","nonnative_wins"),("first_self_only","mapped_self")):
            require(fmt(group[num])+" из "+fmt(group[den]) in body,name)
    require("На "+str(groups["greedy_loss"]["only_elsewhere"])+" проигранных картах требовалась смена дальнейших решений" in body,root)
    print("Сверены 61 440 учебных исходов первого хода и перенос решений из семи ориентаций.")


def check_tape_clean():
    root=HERE/"lessonclean49"
    reg=read(root/"registration.json")
    out=read(root/"complete.json")
    require(out["registration"]==digest(root/"registration.json"),root)
    prep=read(root/"nominations.json")
    require(len(prep["points"])==37 and len(reg["arms"])==12,root)
    winners=[p for p in prep["points"] if p["arm"]=="localshort" and p["step"]==8]
    require(len(winners)==1,root)
    donor=winners[0]
    control=next(p for p in prep["points"] if p["arm"]=="direct")
    require([control[k]for k in ("dev","service","mandatory")]==[49,42,16],root)
    require([donor[k]for k in ("dev","service","mandatory")]==[40,45,15],root)
    after=[v for v in out["outcomes"]if v["budget"]==4096 and "-direct-"not in v["origin"]]
    require(len(after)==12 and all(v["step"]==32 for v in after),root)
    for v in after:
        p=HERE/"runs"/f"grpo-g4-{v['origin']}-s{v['seed']}-elite-transfer"/str(v["budget"])
        require(v["weights"]==digest(p/"weights.pt") and v["dev"]==sum(t["success"]for t in read(p/"dev/rides.json")),p)
    a=max(p["mandatory"]for p in after)
    b=max(p["dev"]for p in after)
    require(f'вариантов не превысил {a} из 160 при обязательном обслуживании и {b} из 100 на dev.' in text(REPORT),root)
    require(f'вырос с {control["service"]} до {donor["service"]} из 200 при настройке 83 локальных входов' in text(REPORT),root)
    print("Сверены 12 вариантов обучения на объездах и результат очистки команд.")


def check_trimmed_paths():
    first=HERE/"path176-d4"
    trimmed=HERE/"prune176-d4"
    old=read(first/"result.json")
    overlap=read(first/"overlap.json")
    outcome=read(trimmed/"result.json")
    require(old["registration"]==digest(first/"registration.json") and read(first/"registration.json")["driver"]==digest(HERE/"service_path176.py"),first)
    require(overlap["source"]==digest(first/"result.json") and overlap["code"]==digest(HERE/"service_path176_overlap.py"),first)
    require(outcome["registration"]==digest(trimmed/"registration.json"),trimmed)
    reg=read(trimmed/"registration.json")
    require(reg["driver"]==digest(HERE/"service_prune176.py") and reg["overlap"]==digest(first/"overlap.json"),trimmed)
    require(old["records"]==digest(first/"paths.json") and outcome["examples"]==digest(trimmed/"selected.json"),trimmed)
    examples=read(trimmed/"selected.json")["records"]
    prior={r["index"]:r for r in read(first/"paths.json")["records"]if not r["native_first_ok"]}
    seen={r["index"]:r for r in overlap["records"]if r["later"]}
    require(len(examples)==len(prior)==len(seen)==143,trimmed)
    original,shortened,added=Counter(),Counter(),Counter()
    for rec in examples:
        i=rec["index"]
        require(rec["initial"]==prior[i]["selected"]["mismatch"],i)
        require(rec["old_parent"]==seen[i]["old_parent"] and rec["fit"]==(i%5!=0),i)
        require(set(rec["used"])<=set(rec["initial"]) and rec["ride"]["success"],i)
        require(rec["pairs"]==len(rec["initial"])*(len(rec["initial"])-1)//2,i)
        original[len(rec["initial"])]+=1
        shortened[len(rec["used"])]+=1
        if not rec["old_parent"]:added[len(rec["used"])]+=1
    expected=[]
    for group in (original,shortened,added):
        require(not group[0],trimmed)
        expected.append([group[1],group[2],sum(v for k,v in group.items() if k>=3),sum(k*v for k,v in group.items())])
    verify_counts("Сколько решений нужно изменить после старта",expected)
    require(len(prior)-sum(added.values())==83,trimmed)
    require(sum(s["single"]for s in examples)==489 and sum(s["pairs"]for s in examples)==1156,trimmed)
    require(sum(s["trials"]for s in examples)==2224 and sum(s["commands"]for s in examples)==630070,trimmed)
    selected=read(HERE/"pathfit49/selection.json")
    require(set(selected["train_index"]["extra"])=={s["index"] for s in examples if not s["old_parent"]and s["fit"]},trimmed)
    require(all(i%5 for s in selected["train_index"].values()for i in s)and all(i%5 for i in selected["retained"]),trimmed)
    print("Сверены 143 учебных карты, проверка 2224 поездок и 45 новых упражнений.")


def check_start215():
    import service_start215_report as src
    entry=read(src.OUT)
    for k,path in (("tool",HERE/"service_start215_report.py"),("phase",src.PHASE/"complete.json"),
                   ("cohort",src.COHORT),("groups",src.TYPE),("audit",src.PROOF)):
        require(entry[k]==digest(path),path)
    ref=src.rides(src.BASE)
    types=read(src.TYPE)["maps"]
    table=entry["table"]
    require(len(table)==52 and all(not row["same_initial_other_path"] for row in table.values()),src.OUT)
    for name,row in table.items():
        require(row["source"]==digest(HERE/name/"dev/rides.json"),name)
    phrase="**Как появились два других набора побед.**"
    block=text(REPORT).split(phrase)
    require(len(block)==2 and "52 вариантах до и после GRPO" in block[1],phrase)
    lines=[x for x in block[1].split("\n\n")[1].splitlines() if x.startswith("| [")]
    require(len(lines)==3,lines)
    def names(group):
        return ", ".join("`"+k.removeprefix("e18-dev-")+"`" for k in group) or "—"
    for line,tag,label in zip(lines,[src.BASE]+[k for k in entry["different_sets"]if k.endswith("/4096")],
                               ["176","215, перенос 75%","215, полный перенос"],strict=True):
        folder=HERE/tag
        arm=src.rides(tag)
        data=src.summary(ref,arm,types)
        service=read((src.PHASE/"direct/0" if tag==src.BASE else folder)/"service-assessment.json")
        require(service["weights"]==digest(folder/"weights.pt"),tag)
        required=[m for m in service["rides"]if m["family"]!="svc1-skip"]
        count=sum(bool(m["success"])for m in required)
        require(len(required)==160 and count==service["mandatory"],tag)
        spec=[f"[{label}](../../results/E-0103/{tag}/dev/rides.json)",str(data["total"]),str(data["first"]),
              names(data["plus"]),names(data["minus"]),str(data["types"]["detour"])+"/8",str(count)]
        require(line=="| "+" | ".join(spec)+" |",line)
    old=src.rides("startdelta49/local100/0")
    k,=entry["restored"]
    a,b=src.brief(old,k),src.brief(arm,k)
    require((a["first"],b["first"],b["visits"],b["outcome"])==(3,2,"RF","SUCCESS"),k)
    updates=read(folder/"summary.json")["updates"]
    expected=f'После {updates} обновлений вернулась {names([k])}. Сеть начала с движения на юг вместо запада и доехала за {b["steps"]} хода'
    require(expected in block[1],expected)
    print("Сверены изменения первого хода и три набора финишей фазы 215.")


def vote_report(n,dirname):
    root=HERE/dirname
    result=HERE/f"vote-outcomes{n}"
    full=HERE/f"vote-train{n}"
    cfg=read(root/"registration.json")
    spec=read(result/"registration.json")
    population=read(full/"registration.json")
    ready=read(result/"result.json")
    data=read(full/"result.json")
    labels=read(root/"targets.json")
    require(spec["code"]==digest(HERE/"service_vote_outcomes.py")and
            population["code"]==digest(HERE/"service_vote_train.py"),n)
    require(spec["phase_cfg"]==population["lesson"]==digest(root/"registration.json"),n)
    require(spec["complete"]==digest(root/"complete.json")and
            population["preparation"]==digest(root/"nominations.json"),n)
    require(spec["cases"]==population["pairs"]==digest(root/"targets.json"),n)
    require(spec["train"]==population["train"]==cfg["train"]and spec["phase"]==n,n)
    require(ready["registration"]==digest(result/"registration.json")and
            data["registration"]==digest(full/"registration.json"),n)
    require(labels.keys()==data["actors"].keys()==cfg["weights"].keys(),n)
    rows=[]
    summary=[]
    all_cases={}
    names=set()
    stage32={}
    moves=Counter()
    for key,v in ready["summaries"].items():
        actor,mode,stage=v["actor"],v["mode"],v["stage"]
        path=result/(key+".json")
        require(v["tape"]==digest(path),key)
        item=read(path)
        require(item["source"]==v["path"] and item["weights"]==digest(HERE/v["path"]/"weights.pt"),key)
        events=item["events"]
        choices=labels[actor]["choices"][mode]
        require(len(events)==len(choices)==v["n"],key)
        require(labels[actor]["arms"][mode]==mode,key)
        for event,chosen in zip(events,choices,strict=True):
            tape=event["record"]
            case=(actor,mode,event["task"])
            require(event["task"]==chosen["task"]and event["step"]==chosen["step"]and
                    event["desired"]==chosen["action"]and event["verified"]==chosen["verified"],case)
            require(tape["success"]==event["success"]and tape["steps"]==len(tape["commands"]),case)
            require((event["choice"]==chosen["action"])==event["target"]and
                    (event["target"]and event["reached"])==event["taken"]and
                    (event["taken"]and event["success"])==event["after"],case)
            require((case,stage)not in all_cases,case)
            all_cases[case,stage]=tape
            names.add(chosen["task"])
            if stage=="prep32":
                stage32[case]=event
        for k in ("verified","target","reached","taken","after","success"):
            require(v[k]==sum(x[k] for x in events),key)
    require(len(all_cases)==ready["rides"]==5*len(stage32),n)
    require(sum(v["steps"] for v in all_cases.values())==ready["commands"],n)
    for case,event in stage32.items():
        for stage in ("online1024","online4096"):
            other=all_cases[case,stage]
            moves[stage]+=int(other["commands"]!=event["record"]["commands"])
        require(all((case,s) in all_cases for s in spec["stages"]),case)
    for mode,name in (("frequent","Частая"),("verified","Частая проверенная"),("closest","Ближайшая проверенная")):
        selected=[event for (actor,m,t),event in stage32.items() if m==mode]
        measures=[sum(v[k]for v in selected) for k in ("target","reached","taken","after","success")]
        rows.append([f"{n}, {name}",len(selected),*measures])
    totals=Counter()
    misses=Counter()
    for actor,record in data["actors"].items():
        folder=root/(actor+"closest")/"32"
        require(population["updated"][actor]==digest(folder/"weights.pt"),actor)
        tapes={}
        for name,value in record["files"].items():
            f=full/actor/name
            require(value==digest(f),f)
            part=read(f)
            require(part["weights"]==population["updated"][actor],actor)
            for rec in part["records"]:
                require(rec["name"]not in tapes and "train"in rec["name"],actor)
                tapes[rec["name"]]=rec
        chosen=[v["record"]for (a,m,t),v in stage32.items()if a==actor and m=="closest"]
        require(all(tapes[q["name"]]==q for q in chosen),actor)
        prior_root=HERE/("group-retention197"if n==216 else "group-retention201")/"first-choice"
        source=read(prior_root/"result.json")
        forced=prior_root/(actor+".json")
        require(digest(forced)==source["tables"][actor]["source"],actor)
        selected={(x["task"],x["step"],x["action"]):x["record"]for x in read(forced)["changes"]}
        for (a,m,t),event in stage32.items():
            if a!=actor or m!="closest"or event["success"]:continue
            u=event["record"]
            manual=selected[t,event["step"],event["desired"]]
            require(manual["success"]and u["status"]=="BROKEN"and u["services"]=="F",t)
            pos=next(i for i,(l,r)in enumerate(zip(manual["commands"],u["commands"]))if l!=r)
            label=(u["name"],event["step"]+1,pos+1,manual["commands"][pos],u["commands"][pos],
                   manual["steps"],u["steps"],manual["services"])
            misses[label]+=1
        counts=record["counts"]
        require(len(tapes)==counts["count"]==960 and len(chosen)==counts["trained"],actor)
        require(sum(x["steps"]for x in tapes.values())==counts["steps"],actor)
        require(sum(x["success"]for x in tapes.values())==counts["new"]and
                sum(x["success"]for x in chosen)==counts["trained_gains"],actor)
        require(counts["old"]+counts["trained_gains"]+counts["other_gains"]-counts["lost"]==counts["new"],actor)
        previous=HERE/("sequence176"if n==217 else "sequence48/wake48"if actor=="original"else
                       "recover49"if actor=="separate"else "sequence49")
        tag="all7"if actor=="original"else actor
        prior=read(previous/"registration.json")
        require(cfg["weights"][actor]==prior["weights"][tag]and cfg["train"]==prior["train"],actor)
        files=read(previous/tag/"result.json")["files"]
        refs={}
        for index in range(0,960,20):
            block=previous/tag/f"{index:04d}.json"
            require(files[block.name]==digest(block),block)
            for rec in read(block):
                refs[rec["name"]]=rec
        require(set(refs)==set(tapes)and all(not refs[x["name"]]["success"]for x in chosen),actor)
        require(sum(x["success"]for x in refs.values())==counts["old"],actor)
        require(sum(v["success"]and not tapes[k]["success"]for k,v in refs.items())==counts["lost"],actor)
        require(sum(v["success"]and not refs[k]["success"]for k,v in tapes.items())==counts["gained"],actor)
        totals.update(counts)
        first=read(root/(actor+"direct")/"0/summary.json")["dev"]
        final=read(folder/"summary.json")["dev"]
        summary.append([f"{n}, `{actor}`",counts["old"],counts["trained_gains"],counts["other_gains"],
                        counts["lost"],counts["new"],first,final])
    require(dict(totals)==data["total"],n)
    return rows,summary,len(names),len(stage32),dict(moves),misses


def check_vote_report():
    selected=[]
    full=[]
    errors=Counter()
    for n,name in ((216,"voterecall49"),(217,"voterecall176")):
        a,b,count,observations,changes,misses=vote_report(n,name)
        errors.update(misses)
        require((count,observations,changes)==((9,87,dict(online1024=0,online4096=0)) if n==216 else
            (8,63,dict(online1024=0,online4096=2))),n)
        selected.extend(a)
        full.extend(b)
        print(f"Фаза {n}. Задач {count}, наблюдений {observations}, изменённых маршрутов {changes}.")
    require(errors==Counter({("e18-train-rings-035",44,38,"1","3",49,54,"F"):5,
        ("e18-train-estuaries-031",22,25,"1","3",109,34,"RF"):3,
        ("e18-train-estuaries-031",19,8,"3","0",60,34,"RF"):1}),"Контрпримеры после 32 обновлений")
    for fragment in ("В 50 из 52 случаев","на 38-м ходу запад вместо востока","На 25-м пошла на запад вместо востока",
                     "сменила путь на 8-м ходу","при частотном отборе фазы 217"):
        require(fragment in text(REPORT),fragment)
    added=sum(x[3]for x in full)
    lost=sum(x[4]for x in full)
    require(f"на train появилось {added} финишей и пропало {lost}"in text(REPORT),full)
    require(all(1<=x[-2]-x[-1]<=3 for x in full),full)
    for title,values in (("От выбора команды до финиша",selected),("Что изменилось на остальных учебных картах",full)):
        require([v[0]for v in report_table(title)[1]]==[v[0]for v in values],title)
        verify_counts(title,[x[1:]for x in values])


def check_limits_and_rewards():
    from statistics import median
    root=HERE/"unitcap49"
    a=read(root/"nominations.json")["points"]
    p={v["arm"]:v for v in a}
    reg=read(root/"registration.json")
    require(len(p)==27 and reg["driver"]==digest(HERE/"service_unitcap49.py"),root)
    first="Как ограничить отклик одного нейрона"
    require([int(v[0])for v in report_table(first)[1]]==reg["levels"],first)
    values=[]
    for level in reg["levels"]:
        triple=[p[name+str(level)]for name in ("bias","gain","cap")]
        for v in triple:
            f=root/v["arm"]/"0"
            s=read(f/"summary.json")
            actual=read(f/"config.json")["synthesis"]
            require(actual["protected_changes"]==level==v["protected_changes"],f)
            require(s["weights"]==v["weights"] and s["dev"]==v["dev"],f)
        values.append([v["dev"]for v in triple])
    verify_counts(first,values)
    def wins(f):
        return {q["name"]for q in read(f/"dev/rides.json")if q["success"]}
    before=wins(root/"direct/0")
    after=wins(root/"bias64/0")
    require(after-before=={"e18-dev-hubs-003"}and len(before-after)==3,root)
    j=read(root/"complete.json")
    runs=j["outcomes"]+j["repeat"]
    require(len(runs)==56 and sum(v["dev"]==49 for v in runs)==41,root)
    for v in runs:
        if v["dev"]==49:
            f=HERE/"runs"/f"grpo-g4-{v['origin']}-s{v['seed']}-elite-transfer"/str(v["budget"])
            require(wins(f)==before and read(f/"dev-native-cpu-replay.json")["weights"]==v["weights"],f)
    root=HERE/"fitdouble49"
    cfg=read(root/"registration.json")
    require(cfg["driver"]==registered_driver("service_fitdouble49.py"),root)
    pts=read(root/"nominations.json")["points"]
    p={(v["arm"],v["step"]):v for v in pts}
    require(len(p)==31,root)
    second="Какие замены поощрять при подготовке"
    require([int(v[0])for v in report_table(second)[1]]==cfg["steps"],second)
    expected=[]
    for n in cfg["steps"]:
        groups={kind:[p[tag+kind,n]for tag in cfg["shapes"]]for kind in ("rescue","full")}
        for rescue,full in zip(*groups.values(),strict=True):
            for v in (rescue,full):
                f=root/v["arm"]/str(n)
                s=read(f/"summary.json")
                require(v["changed_actions"]==read(f/"fit.json")["changed_actions"],f)
                require((s["weights"],s["dev"],s["stage"])==(v["weights"],v["dev"],v["stage"]),f)
            require(rescue["dev"]>full["dev"] and rescue["changed_actions"]<full["changed_actions"],n)
        expected.append([median(v[key]for v in t)for key in ("changed_actions","dev","stage")for t in groups.values()])
    verify_counts(second,expected)
    run=HERE/"runs/grpo-g4-fitdouble49-onerescue-16-s95002-elite-transfer"
    prev,mid,last=[wins(f)for f in (root/"onerescue/16",run/"1024",run/"4096")]
    require(mid==before and prev==last==mid-{"e18-dev-islands-009"},run)
    print("Сверены 24 варианта отклика нейрона и 15 пар сравнений переноса по наградам.")


def check_target221():
    """Связать завершение с одной сетью и двумя повторами, проверить изменения относительно 176."""
    from service_dev_cohort import compare
    result = HERE / "verified-target.json"
    target = read(result)
    cfg = target["cfg"]
    phase = read(AUDIT / "phase-221.json")
    root = FOLLOWUP / "goal221"
    candidate = read(root / "east128.json")
    final = read(root / "online.json")
    table = text(REPORT).split("### Как получены 50 финишей\n", 1)[1].split("\n### ", 1)[0]
    require(digest(result) == final["verified_target"] == phase["marker"], result)
    require(phase["actual_marker"] == result.name and phase["reason"] == "verified-target", result)
    require(phase["code"] == registered_driver("service_close221.py") and
            phase["verified"] == digest(root / "online.json"), "Сверка фазы 221")
    require((phase["planned_arms"], phase["evaluated_arms"], len(phase["points"]),
             len(phase["prepared_without_optimizer"])) == (44, 8, 8, 22), "Охват фазы 221")
    require("8 из 44 запланированных оценок" in text(REPORT) and
            "### Зарегистрированы без запуска\n" in text(PLAN), "Статус очереди")
    cohort = read(FOLLOWUP / "dev-50-through-221.json")
    require(cohort == compare(221, score=50) and cohort["snapshots"] == 1, "Число сетей с 50 после RL")
    require(cohort["samples"][0]["point"] == final["source"], "Итоговые веса")
    require(final["parent"] == candidate["source"] == "axisstart49/east128/0" and
            final["reference"] == candidate["reference"] == "runs/grpo-g4-turntune48-eachnativefull-16-s95002-elite-transfer/1024",
            "Происхождение весов")
    require(cfg["source_weights"] == candidate["weights"] != final["weights"] and
            cfg == read(HERE / final["source"] / "summary.json")["config"], "Настройки продолжения")
    require(target["n"] == 100 and target["dev"] == 50 and target["bank"] == read(HERE / "data-check.json")["dev"], result)
    require(all(target[k] == final[k] for k in ("dev", "n", "commands", "weights", "bank", "tape")), result)
    for record in (candidate, final):
        folder = HERE / record["source"]
        replay = folder / "dev-native-cpu-replay.json"
        require(record["confirmed"] == digest(replay) and record["verifier"] == registered_driver("service_target_cpu.py"), replay)
        require(record["all_records_equal"] and record["device"] == "cpu" and record["greedy"] and
                record["inference_calls"] == record["commands"] == 9975 and record["params"] == 93152, replay)
        require(record["weights"] == digest(folder / "weights.pt") and
                record["tape"] == digest(folder / "dev/rides.json") == target["tape"], folder)
        require(all(record[k] == read(replay)[k] for k in ("n", "dev", "weights", "tape", "commands", "bank")), replay)
        require(record["source"] + "/dev-native-cpu-replay.json" in text(REPORT), replay)
    before = {t["name"]: t for t in read(HERE / final["reference"] / "dev/rides.json")}
    after = {t["name"]: t for t in read(HERE / final["source"] / "dev/rides.json")}
    changed = {k for k in before if before[k] != after[k]}
    require(before.keys() == after.keys() and len(changed) == final["new_first"] == 10 and
            all(before[k]["commands"][0] != after[k]["commands"][0] for k in changed), "Первый ход")
    starts = Counter(after[k]["commands"][0] for k in changed)
    require(all(before[k]["commands"][0] == "3" for k in changed) and
            starts == {"1": 3, "0": 2, "6": 3, "7": 2} and
            "восток на трёх картах, север на двух и диагональ на пяти" in table, "Смена направления на старте")
    require(final["same_as_parent"] == 100 and candidate["same_as_parent"] == 90, "Совпадение команд")
    winners = lambda m: {k for k in m if m[k]["success"]}
    require(len(winners(before)) == 49 and len(winners(after)) == 50 and
            sorted(winners(after)-winners(before)) == final["gained"] and
            sorted(winners(before)-winners(after)) == final["lost"], "Изменение побед")
    kinds = read(HERE / "service-analysis-20261213/definitions.json")["maps"]
    require(Counter(kinds[k]["kind"] for k in winners(after)) == final["by_type"] ==
            {"optional": 7, "on_path": 41, "detour": 2}, "Сервис на dev")
    require({k for k in winners(after) if kinds[k]["kind"] == "detour"} ==
            {k for k in winners(before) if kinds[k]["kind"] == "detour"}, "Обязательные объезды")
    service = read(HERE / candidate["source"] / "service-assessment.json")
    required = [t for t in service["rides"] if t["family"] != "svc1-skip"]
    require(service["weights"] == candidate["weights"] and (len(service["rides"]), len(required)) == (200, 160)
            and sum(t["qualified"] for t in required) == service["mandatory"] == 17
            and sum(t["qualified"] for t in service["rides"]) == service["total"] == 43, "Проверка обслуживания")
    _, rows = report_table("Как получены 50 финишей")
    require(len(rows) == 4 and [r[0].strip(chr(96)) for r in rows] ==
            ["caverns-006","terraces-001","estuaries-001","rings-006"], "Схема маршрутов")
    for row in rows:
        key = "e18-dev-" + row[0].strip(chr(96))
        for cell, t in zip(row[1:], (before[key], after[key]), strict=True):
            require(cell.startswith({"3": "Запад", "1": "Восток", "0": "Север"}[t["commands"][0]]) and
                    int(re.search(r"\d+", cell)[0]) == t["steps"], row)
    ring = after["e18-dev-rings-006"]
    require(ring["commands"][74:-42] == ring["commands"][116:] and
            (ring["steps"], ring["refuels"], ring["repairs"]) == (4640, 112, 110), "Цикл на rings-006")
    folders = [HERE / record["source"] for record in (candidate, final)]
    require(digest(folders[0] / "stage/rides.json") == digest(folders[1] / "stage/rides.json"), "Этапы")
    train = read(folders[1] / "tape-audit.json")["train"]
    summary = read(folders[1] / "summary.json")
    avg = lambda m: f'{sum(t["actual_return"] for t in m.values()) / len(m):.5f}'.replace(".", ",")
    for sentence in (f"с {avg(before)} до {avg(after)}", "после 74 команд повторяется цикл из 42 ходов",
                     f'{train["commands"]} команд в {train["rides"]} поездках', f'Успешны {train["wins"]}.',
                     f'В {train["varied"]} из {train["groups"]} групп', "2 из 8 с обязательным отклонением",
                     f'После {summary["updates"]} обновлений изменились {final["changed_col623"]} из 128',
                     "43/200, включая 17/160", "goal221/routes.svg", "все 100 маршрутов"):
        require(sentence in table, sentence)
    print("Цель фазы 221, обе сети, четыре повтора, первые ходы и обслуживание сверены.")


def check_column220():
    """Пересчитать результаты десяти комбинаций по записям поездок, отдельно для двух частей train."""
    root, probe = HERE / "onecolumn49", HERE / "column-train220"
    ref = HERE / "sequence176/eachnativefull"
    cfg, data = read(probe / "registration.json"), read(probe / "result.json")
    require(cfg["code"] == digest(HERE / "service_column_train_proof.py") and
            data["registration"] == digest(probe / "registration.json"), "Фаза 220, проверка поездок")
    require(cfg["nominations"] == digest(root / "nominations.json") and
            cfg["phase"] == digest(root / "complete.json") and cfg["bank"] == digest(HERE / "post176/eachnativefull/result.json"),
            "Источники фазы 220")
    require(cfg["actor"] == read(ref.parent / "registration.json")["weights"]["eachnativefull"] and
            read(ref.parent / "result.json")["results"]["eachnativefull"]["receipt"] == digest(ref / "result.json"),
            "Исходная сеть 176")
    records, hashes = [], read(ref / "result.json")["files"]
    for start in range(0, 960, 20):
        f = ref / f"{start:04d}.json"
        require(digest(f) == hashes[f.name], f)
        records.extend(read(f))
    require(len(records) == len({t["name"] for t in records}) == 960 and sum(t["success"] for t in records) == 389, ref)
    nominees = read(root / "nominations.json")["nominees"]
    results, commands = {}, 0
    require(cfg["groups"] == ["all", "moves", "stations", "axial", "diagonal"], "Сочетания входов")
    for group in cfg["groups"]:
        for mode in ("safe", "free"):
            arm = mode + group
            folder = probe / arm
            choice = nominees["onecolumn49-" + arm + "-0"]
            result = data["outcomes"][arm]
            require(result["proof"] == digest(folder / "checks.json"), arm)
            require(choice["weights"] == cfg["weights"][arm] == digest(root / arm / "0/weights.pt"), arm)
            info = read(folder / "checks.json")
            actual = []
            for start in range(0, 960, 24):
                f = folder / f"{start:04d}.json"
                require(info["files"][f.name] == digest(f), f)
                batch = read(f)
                require(batch["weights"] == choice["weights"] and len(batch["records"]) == 24, f)
                actual.extend(batch["records"])
            counts = {"fit": Counter(), "held": Counter()}
            for i, (a, b, pick) in enumerate(zip(records, actual, info["predictions"], strict=True)):
                require(a["name"] == b["name"] and "train" in a["name"] and
                        len(b["commands"]) == b["steps"] and b["success"] == (b["status"] == "SUCCESS"), arm)
                j = next((j for j, (u, v) in enumerate(zip(a["commands"], b["commands"])) if u != v), None)
                require((j is not None or a == b) and pick["step"] == j and
                        (j is None or pick["action"] == int(b["commands"][j])), arm)
                if i % 5 and mode == "safe" and a["success"]:
                    require(a == b, "Изменён сохранённый маршрут")
                x = counts["fit" if i % 5 else "held"]
                x.update(size=1, old=a["success"], projected=int(pick["value"] > 0), new=b["success"],
                         gained=int(b["success"] and not a["success"]), lost=int(a["success"] and not b["success"]),
                         commands=b["steps"], not_measured=int(not pick["known"]), different_first=0)
            for part, nums in counts.items():
                require(info[part] == result[part] and all(result[part][k] == v for k, v in nums.items()), arm)
                commands += nums["commands"]
            fit, held = counts["fit"], counts["held"]
            require((fit["projected"], held["projected"]) == (choice["first_change"][1], choice["first_change"][4]), arm)
            results[arm] = [fit["projected"], fit["new"], held["new"], choice["dev"]]
    require(data["rides"] == 9600 and data["commands"] == commands and len(data["outcomes"]) == 10, probe)
    expected = []
    for group in cfg["groups"]:
        pairs = zip(results["safe"+group], results["free"+group], strict=True)
        expected.append([n for pair in pairs for n in pair])
    verify_counts("Что даёт сохранение уже успешных маршрутов", expected)
    print("По десяти сетям фазы 220 сверены", data["rides"], "учебных поездок и", commands, "команд.")


def check_recall():
    from itertools import product
    title = "Помог ли повтор потерянных карт"
    base = HERE / "recall49"
    complete = read(base / "complete.json")
    reg = read(base / "registration.json")
    require(complete["registration"] == digest(base / "registration.json"), title)
    require(reg["selection"] == digest(base / "selection.json"), title)
    names = ["Общие неудачи и общие победы", "Потерянные и сохранённые победы", "Потерянные и новые победы"]
    actors = ("minus100", "minus50", "separate")
    selection = read(base / "selection.json")
    require([len(selection[a]["old"]) for a in actors] == [8, 11, 10], title)
    expected = set(product(actors, reg["lessons"], reg["params"], reg["seeds"], reg["budgets"]))
    reference = HERE / "runs/grpo-g4-turntune48-eachnativefull-16-s95002-elite-transfer/1024/dev/rides.json"
    winners = {x["name"] for x in read(reference) if x["success"]}
    _, rows = report_table(title)
    observed = {}
    keep, levels = Counter(), Counter()
    for rec in complete["outcomes"] + complete["repeat"]:
        actor, lesson, arm, seed, budget = key = tuple(rec[k] for k in ("parent", "lesson", "arm", "seed", "budget"))
        require(key in expected, key)
        expected.remove(key)
        folder = HERE / "runs" / f"grpo-g4-recall49-{actor}-{lesson}-{arm}-s{seed}-recall49" / str(budget)
        s = read(folder / "summary.json")
        require(all(rec[k] == s[k] for k in ("weights", "commands", "updates", "dev", "stage")), folder)
        require(s["config"]["source_weights"] == reg["weights"][actor], folder)
        dev = read(folder / "dev/rides.json")
        won = {x["name"] for x in dev if x["status"] == "SUCCESS"}
        require(len(dev) == 100 and len(won) == s["dev"] and won <= winners, folder)
        row = observed.setdefault(lesson, Counter())
        row[budget] += int(s["dev"] == 49)
        if budget == 8192:
            groups = read(folder / "tape-audit.json")["train"]
            profile = read(folder / "reward-profile.json")["quarters_by_commands"]
            total = sum(x["total_return"] for x in profile if x)
            require(sum(x["rides"] for x in profile if x) == groups["rides"] == 4*groups["groups"], folder)
            row.update(rides=groups["rides"], empty=groups["zero_finish_groups"], groups=groups["groups"], total=total)
            keep[arm] += int(s["dev"] == 49)
            levels[s["dev"]] += 1
        require(s["stage"] in (50, 51), folder)
    require(not expected and keep == {"plain": 17, "separate": 11} and levels == {49: 28, 48: 7, 47: 1}, title)
    for name, row, lesson in zip(names, rows, reg["lessons"], strict=True):
        stats = observed[lesson]
        mean = f"{stats['total']/stats['rides']:.4f}".replace(".", ",")
        require(row == [name, str(stats[2048]), str(stats[8192]), str(stats["rides"]),
                        f"{stats['empty']} / {stats['groups']}", mean], row)
    print("Сверены 72 результата повторения потерянных маршрутов и награды по 4396 поездкам.")


def check_required_comparison():
    from statistics import median
    title = "Почему удачный объезд не закрепился"
    base = HERE / "requiredlesson49"
    stats = HERE / "required-transfer194"
    data = read(stats / "result.json")
    require(data["complete"] == digest(base / "complete.json"), title)
    require(data["registration"] == digest(stats / "registration.json"), title)
    require(read(stats / "registration.json")["code"] == digest(HERE / "service_requiredtransfer194.py"), title)
    lessons = ["one", "two", "open", "grow", "ordinary"]
    names = ["Помогла одна замена", "Помогли две замены", "Решение не найдено",
             "Постепенное усложнение", "Контроль без обязательного объезда"]
    require([z[0] for z in report_table(title)[1]] == names, title)
    samples = data["samples"]
    require(len(samples) == 40 and data["greedy_rides"] == 2480, title)
    expected = []
    for lesson in lessons:
        cases = [v for v in samples if v["lesson"] == lesson and v["groups"] == 42]
        require(len(cases) == 4, title)
        values = [sum(v["sampled"][i]["miss"]["success"] for v in cases) for i in range(3)]
        expected.append(values + [sum(values), sum(v["dev"] == 49 for v in cases)])
    verify_counts(title, expected)
    additions = []
    for v in samples:
        name = f'grpo-g4-requiredlesson49-{v["parent"]}-{v["lesson"]}-s{v["seed"]}-requiredlesson49'
        folder = HERE / "runs" / name / str(v["commands"])
        path = stats / name / f'{v["groups"]}.json'
        require(digest(path) == v["tape"] and digest(folder / "summary.json") == v["source"], name)
        require(v["required_dev"] == 2 and v["counts"]["shown"]["gained"] == 0, name)
        before = read(stats / (v["parent"] + ".json"))
        now = read(path)["records"]
        require(set(now) == set(before) and len(now) == 62, name)
        require(all(now[k]["success"] >= before[k]["success"] for k in before), name)
        additions.extend(k for k in before if now[k]["success"] > before[k]["success"])
    require(len(additions) == 2 and len(set(additions)) == 1, title)
    gaps = read(stats / "gaps.json")
    require(gaps["verified"] == digest(stats / "result.json"), title)
    require(gaps["driver"] == digest(HERE / "service_requiredgaps194.py"), title)
    routes = [q for q in gaps["samples"] if q["lesson"] != "ordinary"]
    require(len(routes) == 79 and len(gaps["samples"]) == 96, title)
    require(sum(v["conflict_min"] > 0 for v in routes) == 31, title)
    require(sum(v["gap_before"] > v["gap_after"] for v in routes) == 56, title)
    require(all(v["desired"] != v["after"] for v in routes), title)
    require(round(median(v["gap_before"] for v in routes), 3) == .219, title)
    require(round(median(v["gap_before"] - v["gap_after"] for v in routes), 4) == .0014, title)
    cleaned = HERE / "clean194"
    cases = read(cleaned / "result.json")
    require(cases["registration"] == digest(cleaned / "registration.json"), title)
    require(read(cleaned / "registration.json")["source"] == digest(stats / "gaps.json"), title)
    records = []
    for i, sha in enumerate(cases["records"]):
        f = cleaned / "records" / f"{i:03d}.json"
        require(sha == digest(f), title)
        records.append(read(f))
    require(len(records) == 56 and sum(t["conflict_min"] > 0 for t in records) == 22, title)
    good = [t for t in records if t["accepted"]]
    require(len(good) == 55 and all(t["replay"]["success"] and t["same_inputs"] for t in good), title)
    require(sum(t["original"]["steps"] for t in good) == 5960 and sum(t["replay"]["steps"] for t in good) == 3843, title)
    require([t["replay"]["status"] for t in records if not t["accepted"]] == ["EMPTY"], title)
    print("Сверены 2480 учебных поездок, 96 удачных проб и 56 разных маршрутов фазы 194.")


def check_comparisons():
    base = HERE / "serviceclose48"
    methods = read(base / "registration.json")["methods"]
    titles, rows = report_table("Сколько карт видят разные методы")
    require(len(rows) == 9 and [s.lower() for s in titles[3:]] == methods, titles)
    sources = [read(base / f"matched-{n}-g32.json")["details"] for n in (2048, 8192)]
    lessons = {"Все 91": "all", "Случайные 28": "sample", "Сервис 28": "visible"}
    seen = set()
    for row in rows:
        key = (lessons.get(row[0]), int(row[1]))
        lesson, size = key
        require(lesson and size in (4, 16, 32) and key not in seen, key)
        seen.add(key)
        groups = [[], []]
        for method, cell in zip(methods, row[3:], strict=True):
            tag = f"{method}-g{size}-serviceclose48-{lesson}-s95002-serviceclose48"
            scores = []
            for group, source in zip(groups, sources, strict=True):
                item = source[tag]
                group.append(item["counts"]["groups"])
                scores.append(str(item["dev"]) + ("¹" if not item["counts"]["updates"] else ""))
            require(cell == " → ".join(scores), tag)
        limits = [str(min(g)) if min(g) == max(g) else f"{min(g)}–{max(g)}" for g in groups]
        require(row[2] == " → ".join(limits), row[2])
    print("Сверены обе оценки, число стартов и отметки о пропуске обновлений для 54 сравнений.")

    root = HERE / "matchedbank48"
    caps = [read(root / f"matched-{n}.json") for n in (8, 16)]
    titles, rows = report_table("Как влияет число поездок на одинаковых стартах")
    require(len(rows) == 3 and [s.lower() for s in titles[1:-1]] == methods, titles)
    for n, receipt in zip((8, 16), caps, strict=True):
        require(receipt["methods"] == methods and receipt["cap"] == n, root)
        require(receipt["registration"] == digest(root / "registration.json"), root)
        require(receipt["code"] == digest(HERE / "service_matchedbank_check.py"), root)
        require(receipt["totals"]["rides"] == n * 6 * (4 + 16 + 32), n)
        require(len({tuple(d["order"]) for d in receipt["details"].values()}) == 1, n)
    for size, row in zip(("4", "16", "32"), rows, strict=True):
        require(row[0] == size, row)
        cost = sum(caps[1]["by_group"][size]["costs"])
        require(cost == int("".join(row[-1].split())), row[-1])
        for method, cell in zip(methods, row[1:-1], strict=True):
            tag = f"{method}-g{size}-matchedbank48-all-s95002-matchedbank48"
            scores = []
            for receipt in caps:
                rec = receipt["details"][tag]
                require(rec["reference_groups"] == rec["identical_prefix_groups"], tag)
                folder = HERE / "runs" / tag / str(rec["counts"]["commands"])
                require(rec["source"] == digest(folder / "summary.json"), tag)
                scores.append(str(rec["dev"]))
            require(cell == " → ".join(scores), (tag, cell))
    print("Сверены 18 ветвей на одинаковых стартах и расходы шести методов.")


if __name__ == "__main__":
    require(LAB.is_dir(), "Запускайте из корня Codex_research_lab")
    check_links()
    check_queue()
    online = check_expenses()
    maximum = check_results()
    check_transfer()
    check_service_table()
    check_cycle_comparison()
    check_service_order()
    check_diagnostics()
    check_first_action()
    check_first_repeat()
    check_comparisons()
    check_retention()
    check_required_comparison()
    check_recall()
    check_group197()
    check_group201()
    check_guard()
    check_column220()
    check_target221()
    check_limits_and_rewards()
    check_vote_report()
    check_start215()
    check_trimmed_paths()
    check_tape_clean()
    check_rotated_starts()
    check_movedose()
    check_fixed_repeat()
    check_dose_match()
    check_short_timing()
    check_prior_experience()
    check_short_decks()
    check_double_transfer()
    check_cycle_grid()
    check_unit_transfer()
    check_greedy_recall()
    check_coverage()
    check_cohorts()
    require(maximum >= online, "В таблице отсутствует лучший результат после RL")
    for doc in (PROJECT / "README.md", DOCS / "status.md", REPORT, PLAN, LAB / "README.md"):
        require(f"{maximum}/100" in "\n".join(text(doc).splitlines()[:10]), doc)
    print("Ссылки, регистрации, расходы и результаты согласованы.")
