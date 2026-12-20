"""Собственные продолжения сети eachnativefull после GRPO фазы 176."""
from pathlib import Path
from unittest.mock import patch

from protocol import digest, read, HERE
import service_post49 as reader
import service_post176 as fresh
from service_turncredit49 import run


if __name__=="__main__":
    tag = "eachnativefull"
    info = read(fresh.OUT/tag/"registration.json")
    assert info["code"] == digest(Path(reader.__file__))
    assert info["wrapper"] == digest(Path(fresh.__file__))
    assert info["actor_collection"] == digest(fresh.TRIAL/"registration.json")
    assert info["actor"] == digest(fresh.PARENTS[tag]/"weights.pt")
    assert info["cache"] == digest(HERE/"service_post48.py")
    # Use the same verified loader as the collection, with its source and receipt directories.
    with patch.multiple(reader, OUT=fresh.OUT, PARENTS=fresh.PARENTS, TAGS=fresh.TAGS, TRIAL=fresh.TRIAL):
        run(tag,"doublegain49","credit176",__file__)
