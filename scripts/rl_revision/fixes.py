"""Self-contained routines embedded in the next revision of the registered drivers.

Each destination owns a copy of its routines so the driver's own source hash covers
the implementation. No run-time rewriting or imports from a previous run.
"""


def initial_ratio_error(net, data, actions, old, tensors, device="cuda"):
    """Check the complete rollout under the fixed, pre-update policy."""
    import torch

    count = len(actions)
    if not count or not data or len(old) != count or any(len(x) != count for x in data):
        raise ValueError("Misaligned PPO evidence")
    maximum = 0.0
    with torch.no_grad():
        for lo in range(0, count, 64):
            ix = slice(lo, lo + 64)
            x = tensors([field[ix] for field in data], device)
            a, previous = tensors([actions[ix], old[ix]], device)
            current = net(*x).log_softmax(-1).gather(1, a[:, None]).squeeze(1)
            if current.shape != previous.shape or not torch.isfinite(previous).all():
                raise ValueError("Invalid PPO likelihoods")
            error = ((current - previous).exp() - 1).abs()
            if not torch.isfinite(error).all():
                raise ValueError("Non-finite PPO ratio")
            maximum = max(maximum, error.max().item())
    if maximum > 1e-4:
        raise ValueError(f"PPO old likelihood mismatch {maximum}")
    return maximum, count


def record_restart(folder, position, rejected, unfinished, bind, put, pack, install):
    """Keep one immutable state identity and a separate record per attempt."""
    import json
    import uuid

    signature = dict(key=position.key, parts=position.receipt["parts"], **position.end)
    path = folder / (position.key + ".json")
    attempts = folder / "attempts" / position.key
    for target in (folder, path, attempts.parent, attempts):
        if (target.is_symlink() or target.is_junction()
                or target.resolve() != target.absolute()):
            raise ValueError("Redirected restart evidence")
    if any(p.exists() and not p.is_dir() for p in (folder, attempts.parent, attempts)):
        raise ValueError("Invalid restart directory")
    existing = path.exists()
    if existing:
        raw = path.read_bytes()
        previous = json.loads(raw)
        if not isinstance(previous, dict) or pack(previous) != raw:
            raise ValueError("Invalid restart receipt")
        # Only the old rejected list was variable. Preserve it byte for byte.
        diagnostics = previous.pop("rejected", [])
        if not isinstance(diagnostics, list) or pack(previous) != pack(signature):
            raise ValueError("Restart state changed")
    result = install(position.state)
    if not existing:
        bind(path, signature)
    attempt = uuid.uuid4().hex
    evidence = dict(key=position.key, attempt=attempt, seq=position.receipt["seq"],
                    rejected=rejected, unfinished=unfinished)
    put(attempts / (attempt + ".json"), pack(evidence))
    return result


def journal_patch(raw, expected):
    """Repair a subsequence, never move an existing entry or overwrite manual text."""
    import hashlib
    import re

    lines = raw.decode("utf-8").splitlines(keepends=True)
    plain = [line.rstrip("\r\n") for line in lines]
    first, last = "## Поэтапное обучение RL", "## Запуски новой серии"
    if plain.count(first) != 1 or plain.count(last) != 1 or plain.index(first) >= plain.index(last):
        raise ValueError("Missing or ambiguous E-0095 journal boundary")
    start, stop = plain.index(first) + 1, plain.index(last)
    eol = "\r\n" if lines[start - 1].endswith("\r\n") else "\n"
    marker = " | E-0095 | "
    if len(set(expected)) != len(expected) or any(
            marker not in row or row.splitlines() != [row] for row in expected):
        raise ValueError("Malformed or duplicate E-0095 event")
    body = plain[start:stop]
    opens = [start+i for i, line in enumerate(body) if line.strip() == "<details>"]
    ends = [start+i for i, line in enumerate(body) if line.strip() == "</details>"]
    if len(opens) != len(ends) or any(a >= b for a, b in zip(opens, ends)):
        raise ValueError("Broken E-0095 journal sections")
    if len(opens) > 1:
        # The folded archive is closed. IDs alone cannot locate a row: a later
        # table can contain validation or diagnostic events of earlier runs.
        # Each pair is (manual lines before this block, number of log rows).
        layout = ((12, 3), (20, 280), (28, 272), (36, 271), (44, 267),
                  (52, 70), (60, 70), (68, 71), (76, 69), (84, 34))
        target = [line for line in body if marker not in line]
        offset = 0
        for manual, count in layout:
            target[manual+offset:manual+offset] = expected[offset:offset+count]
            offset += count
        signature = hashlib.sha256("\n".join(target).encode("utf-8")).hexdigest()
        if offset != len(expected) or signature != "87fdb9cd3b8284bdcd5a66ddae4562401e1297d6eb776e6578b237a642168f15":
            raise ValueError("Unverified E-0095 journal layout or event log")
        at = start
        result = lines[:start]
        for row in target:
            if at < stop and plain[at] == row:
                result.append(lines[at])
                at += 1
            elif marker in row:
                result.append(row + eol)
            else:
                raise ValueError("Misplaced E-0095 journal entry")
        if at != stop:
            raise ValueError("Unexpected E-0095 journal entries")
        return "".join(result + lines[stop:]).encode("utf-8")

    cursor = 0
    after = None
    insertions = []
    for i in range(start, stop):
        row = plain[i]
        if marker not in row:
            if re.match(r"^\s*\|\s*C95-.*? · \d{4}-\d\d-\d\dT", row):
                raise ValueError("Malformed E-0095 journal entry")
            continue
        if opens and not opens[0] < i < ends[0]:
            raise ValueError("E-0095 entry outside the table")
        try:
            at = expected.index(row, cursor)
        except ValueError:
            raise ValueError("Conflicting E-0095 journal entry") from None
        if at > cursor:
            insertions.append((i, expected[cursor:at]))
        cursor, after = at + 1, i + 1
    if cursor < len(expected):
        if opens and after is None:
            dividers = [i for i in range(opens[0]+1, ends[0])
                        if re.fullmatch(r"\|(?:\s*:?-{3,}:?\s*\|)+", plain[i])]
            if len(dividers) != 1:
                raise ValueError("No unique E-0095 table")
            after = dividers[0] + 1
        insertions.append((after if after is not None else stop, expected[cursor:]))
    for pos, rows in reversed(insertions):
        lines[pos:pos] = [row + eol for row in rows]
    return "".join(lines).encode("utf-8")


def event_bytes(path):
    if path.is_symlink() or path.is_junction() or path.resolve() != path.absolute():
        raise ValueError("Redirected event log")
    return path.read_bytes() if path.exists() else b""


def preview_events(raw):
    """Match finish_tail without touching the old log until both sides agree."""
    import json

    index = raw.rfind(b"\n") + 1
    prefix, tail = raw[:index], raw[index:]
    records = [json.loads(line) for line in prefix.split(b"\n")[:-1]]
    if tail:
        try:
            last = json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
        else:
            records.append(last)
            prefix += tail + b"\n"
    return records, prefix


def reconcile_journal(journal, root, formatter, repair=False, *, addition=None):
    import json
    import os
    from uuid import uuid4

    events = root / "events.jsonl"
    if journal.resolve() != journal.absolute() or journal.is_symlink() or journal.is_junction():
        raise ValueError("Redirected E-0095 journal")
    log, original = event_bytes(events), journal.read_bytes()
    records, prefix = preview_events(log)
    if addition is None and not events.is_file():
        raise ValueError("Missing E-0095 event log")
    if addition is not None:
        records.append(addition)
    expected = []
    closed = False
    for record in records:
        if addition is None or addition["run"] == "C95-CLOSE" or record is addition:
            path = root / record["artifact"]
            if (not path.is_relative_to(root) or ".." in path.parts or
                    path.resolve() != path.absolute() or not path.is_file()):
                raise ValueError("Missing or foreign journal artifact")
        if record["run"] == "C95-CLOSE":
            if closed:
                raise ValueError("Duplicate closure in the E-0095 event log")
            closed = True
        expected.append(formatter(record))
    if addition is not None:
        # An unexplained Markdown entry must not become valid by a later append.
        journal_patch(original, expected[:-1])
    patched = journal_patch(original, expected)
    if not repair:
        if patched != original or prefix != log or addition is not None:
            raise ValueError("The E-0095 journal differs from its event log")
        return len(expected)
    if event_bytes(events) != log or journal.read_bytes() != original:
        raise ValueError("Journal changed during recovery")
    if addition is not None:
        append(events, addition)
        prefix += json.dumps(addition, ensure_ascii=False, separators=(",", ":")).encode() + os.linesep.encode()
    elif prefix != log:
        with events.open("rb+") as stream:
            finish_tail(stream, events)
    if event_bytes(events) != prefix:
        raise ValueError("Event log changed during recovery")
    if patched == original:
        return len(expected)
    tmp = journal.with_name(".c95-" + uuid4().hex + ".tmp")
    stream = tmp.open("xb")
    try:
        with stream:
            stream.write(patched)
            stream.flush()
            os.fsync(stream.fileno())
        if event_bytes(events) != prefix or journal.read_bytes() != original:
            raise ValueError("Journal changed during recovery")
        tmp.replace(journal)
    finally:
        tmp.unlink(missing_ok=True)
    if journal.read_bytes() != patched or event_bytes(events) != prefix:
        raise ValueError("E-0095 journal publication failed")
    return len(expected)


def check_group_map(rides):
    names = [r.get("name") for r in rides]
    if not names or not all(isinstance(n, str) and n.strip() and n == names[0] for n in names):
        raise ValueError("GRPO group contains missing or different maps")


def check_group_members(rows, width, draws):
    """Rides finish out of order. A group ID may be a sparse command counter."""
    groups = {}
    for row in rows:
        key, member = row.get("grpo_group"), row.get("grpo_member")
        if type(key) is not int or key < 0 or type(member) is not int or not 0 <= member < width:
            raise ValueError("Invalid GRPO index")
        group = groups.setdefault(key, {})
        if member in group:
            raise ValueError("Duplicate GRPO member")
        group[member] = row
    if len(groups) != draws or any(len(g) != width for g in groups.values()):
        raise ValueError("Incomplete GRPO groups")
    for group in groups.values():
        check_group_map(group.values())


def run_service_candidates(head, window, out, previous, columns, budgets, target, seed, register, nominate):
    """Shared procedure of the twenty drivers with the strict >48 repeat rule."""
    from unittest.mock import patch

    if target.exists() or (out / "complete.json").exists():
        return
    if not (head.HERE / previous / "complete.json").exists() or not head.torch.cuda.is_available():
        raise ValueError("Missing prerequisite or CUDA")
    head.torch.set_num_threads(1)
    register()
    check = head.read(out / "check.json")
    if (head.read(out / "admission.json")["check"] != head.digest(out / "check.json")
            or check["registration"] != head.digest(out / "registration.json")):
        raise ValueError("Service admission changed")
    with (patch.object(window, "COLUMNS", columns), patch.object(head, "OUT", out),
          patch.object(head, "limited", window.limit), patch.object(head, "diff", window.diff)):
        nominate()
        nominees = head.read(out / "nominations.json")["nominees"]
        results, repeat = [], []
        for budget in budgets:
            for tag, point in nominees.items():
                results.append(head.online(tag, point, budget, seed))
                if target.exists():
                    return
        best = max(results, key=lambda x: (x["dev"], x["stage"], -x["budget"]))
        if best["dev"] > 48:
            for budget in budgets:
                for tag in dict.fromkeys((f"{out.name}-direct-0", best["origin"])):
                    repeat.append(head.online(tag, nominees[tag], budget, seed + 1))
                    if target.exists():
                        return
                if budget == best["budget"]:
                    break
        head.course.register(out / "complete.json",
                             dict(registration=check["registration"], outcomes=results, repeat=repeat))


class TrainingTape:
    """One append-only train.jsonl stream per block under the existing writer lock."""

    def __init__(self, path, offset, expected, *, ensure_ascii=True):
        import hashlib

        self.check_path(path)
        self.path = path
        self.ensure_ascii = ensure_ascii
        self.size = offset
        self.hasher = hashlib.sha256()
        self.stamp = self._stat()
        if type(offset) is not int or offset < 0 or self.stamp[2] != offset:
            raise ValueError("Uncredited tape tail")
        if offset:
            with path.open("rb") as stream:
                self.hasher = hashlib.file_digest(stream, "sha256")
        if (offset or expected is not None) and self.hasher.hexdigest() != expected:
            raise ValueError("Wrong tape prefix after resume")
        self._check()

    @staticmethod
    def check_path(path):
        if path.is_symlink() or path.is_junction() or path.resolve() != path.absolute():
            raise ValueError("Redirected tape")

    @staticmethod
    def resume_prefix(path, state, digest):
        # resume_block already validated the registered checkpoint before restoring.
        # Only the historical, explicitly allowlisted tuple may lack a binding.
        if path.stat().st_size != state["records_size"]:
            raise ValueError("Bad resume offset")
        if "binding" in state:
            binding = state["binding"]
            if not isinstance(binding, dict) or not binding.get("tape"):
                raise ValueError("Missing tape binding")
            return binding["tape"]
        from block_restore import check_binding
        prefix = digest(path)
        check_binding(path.parent, state, None, prefix)
        return prefix

    def _stat(self):
        if self.path.is_symlink() or self.path.is_junction():
            raise ValueError("Redirected tape")
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return None, None, 0, None
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

    def _check(self):
        if self._stat() != self.stamp or self.size != self.stamp[2]:
            raise ValueError("Tape changed outside its writer")

    def append(self, rows):
        import json
        import os

        self._check()
        with self.path.open("ab") as stream:
            if stream.tell() != self.size:
                raise ValueError("Wrong tape offset")
            for row in rows:
                line = json.dumps(row, ensure_ascii=self.ensure_ascii, separators=(",", ":"))
                data = (line + os.linesep).encode("utf-8")
                if stream.write(data) != len(data):
                    raise OSError("Short tape write")
                self.hasher.update(data)
                self.size += len(data)
            stream.flush()
            st = os.fstat(stream.fileno())
        # On Windows the last write time may change on close.
        self.stamp = self._stat()
        if self.stamp[:3] != (st.st_dev, st.st_ino, self.size):
            raise ValueError("Tape replaced during append")

    def binding(self, path, size):
        self._check()
        if path != self.path or size != self.size:
            raise ValueError("Checkpoint for another tape or offset")
        return self.hasher.hexdigest()

    def verify(self, digest):
        actual = digest(self.path)
        if self.binding(self.path, self.size) != actual:
            raise ValueError("Final tape does not match the checkpoint")
        return actual
