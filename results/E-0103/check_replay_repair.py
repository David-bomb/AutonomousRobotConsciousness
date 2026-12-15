"""Проверка загрузки замороженного кандидата по его собственным весам."""
import ast
from pathlib import Path
import runpy
from unittest.mock import patch

import night
from protocol import HERE, course, digest, read


def main():
    archived = HERE / "verification-repair" / "night.original.py"
    # This check isolates the original replay repair, before the queue/cache fixes.
    current = HERE / "review-20261212/before/E-0103/night.py"
    assert digest(archived) == "fb6bea40f5f4cbcecbb6f9d196a522c2e0a13220f431d4a0e2edee9c48a3c039"
    bodies = []
    for path in (archived, current):
        module = ast.parse(path.read_text(encoding="utf-8-sig"))
        bodies.append([ast.dump(node) for node in module.body if getattr(node, "name", None) != "replay_dev"])
    assert bodies[0] == bodies[1]
    folder = HERE / "runs/grpo-g4-elite-warm-s95002-elite-transfer/65536"
    point = read(folder / "summary.json")
    config = point["config"]
    try:
        runpy.run_path(str(archived))["replay_dev"](config, point)
    except KeyError as error:
        assert error.args == (config["origin"],)
    else:
        raise AssertionError("Archived verifier unexpectedly found the donor")
    with patch.object(night, "initialize", side_effect=AssertionError("Donor lookup during replay")):
        try:
            night.replay_dev(config, dict(point, weights="bad-digest"))
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted incorrect weights")
        result = night.replay_dev(config, point)
    independent = read(folder / "dev-native-cpu-replay.json")
    assert all(result[field] == independent[field] for field in ("dev", "n", "commands", "bank", "weights", "tape"))
    assert result["dev"] == 28 and result["commands"] == 4600
    receipt = dict(original_sha=digest(archived), repaired_sha=digest(current), only_replay_dev_changed=True,
                   original_error=f"KeyError: {config['origin']}", corrupt_hash_rejected=True, donor_lookup=False,
                   cpu_reference=digest(folder / "dev-native-cpu-replay.json"), independent_native_cuda=result)
    course.register(HERE / "verification-repair/check.json", receipt)
    print(result["dev"], result["n"], result["commands"], flush=True)


if __name__ == "__main__":
    main()
