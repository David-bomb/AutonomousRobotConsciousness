"""Дополнения к зафиксированным регистрациям без замены исходных записей."""
import json
from protocol import HERE, course, digest, read


def revised(original, destination, spec, *changed):
    pins = read(HERE/"review-20261212/before/sha256.json")
    key = original.relative_to(HERE.parent).as_posix()
    if digest(original) != pins[key]:
        raise ValueError(f"Changed original registration: {key}")
    expected = read(original)
    for field in changed:
        expected[field] = spec[field]
    if json.loads(json.dumps(spec)) != expected:
        raise ValueError(f"Changed experimental conditions: {key}")
    result = dict(spec, previous_registration=pins[key])
    if original.parent.name == "first-visit-student" and original.name == "registration-v2.json":
        result["prefix_replay"] = digest(HERE/"rollout_values.py")
    if original.name == "training-registration.json":
        result.update(online_transfer=digest(HERE/"own_grpo_transfer.py"),
                      nominee_order=digest(HERE/"transfer_nominees.py"))
    course.register(destination, result)
    return result


def original_digest(path):
    """Версия для сравнения с архивом. Не использовать при регистрации новых запусков."""
    current = digest(path)
    revision = read(HERE/"phase-code-revision.json")
    revisions = {**revision["archived_code"], **revision["code"]}
    change = revisions.get(path.relative_to(HERE).as_posix())
    if change is None:
        return current
    if current != change["after"] or change["before"] is None:
        raise ValueError(f"Unregistered code revision: {path}")
    return change["before"]


def active_registration(path):
    """Get a version-checked view of an archived request for an input reader."""
    amendment=read(HERE/"phase-code-revision.json")
    linked=amendment["linked_registrations"].get(path.relative_to(HERE).as_posix())
    return read(path) if linked is None else course.linked_registration(path,HERE,linked)


def archived_files(path, spec):
    """Сопоставить сегодняшнюю проверку с условиями завершённого курса."""
    if any(sha != digest(HERE/name) for name,sha in spec["files"].items()):
        raise ValueError("Unexpected file in the current course")
    original = read(path)
    files = {name:original_digest(HERE/name) for name in spec["files"]}
    if dict(spec,files=files) != original:
        raise ValueError(f"Changed registered course: {path}")
    return original


def check_report(path, spec):
    """Сверить прежний результат проверки и отдельно версии обоих читателей."""
    revision = read(HERE/"phase-code-revision.json")
    if digest(path) != revision["reports"][path.parent.name]:
        raise ValueError(f"Changed report receipt: {path}")
    expected = read(path)
    driver = next(key for key in ("driver", "source", "code") if key in expected)
    replacements = {v["before"]:v["after"] for v in revision["code"].values() if v["before"]}
    expected[driver] = replacements[expected[driver]]
    readers = {k:revision["code"][k]["after"] for k in ("family_report.py","verify_series.py")}
    if "readers" in expected:
        expected["readers"] = readers
    else:
        expected["reporter" if "reporter" in expected else "publication"] = readers["family_report.py"]
        expected["full_audit"] = readers["verify_series.py"]
    if json.loads(json.dumps(spec)) != expected:
        raise ValueError(f"Archived report no longer reproduced: {path}")


def check_inventory(path, spec):
    """The cut, ordered folders, outputs and input hashes belong to that specific capture."""
    revision=read(HERE/"phase-code-revision.json")
    original=revision["inventories"].get(path.parent.name)
    if original is None:
        return course.register(path,spec)
    if digest(path)!=original:
        raise ValueError(f"Changed inventory: {path}")
    frozen=read(path)
    code=revision["code"]
    drivers={v["before"]:v["after"] for k,v in code.items() if k.startswith("verify_")}
    expected=dict(frozen,code=drivers[frozen["code"]],verifier=code["verify_series.py"]["after"])
    if spec!=expected:
        raise ValueError(f"Changed scope or sources of {path}")
