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
