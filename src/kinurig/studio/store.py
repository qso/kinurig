"""Append-only revisions, separate mutable review records and a pinned approval.

One short POSIX lock serializes metadata changes. Workers hold a different lock
while preparing an unexposed revision. Neither renders nor downloads block reads.
"""

import fcntl
import json
import re
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .. import WORKFLOW
from ..engine.config import project_root
from ..engine.pipeline import write_json


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def uid():
    return uuid.uuid4().hex[:16]


class Problem(Exception):
    def __init__(self, code, status=400):
        self.code = code
        self.status = status
        super().__init__(code)


def check(condition, code="invalid", status=400):
    if not condition:
        raise Problem(code, status)


def text(value, limit=120):
    check(isinstance(value, str) and 0 < len(value.strip()) <= limit)
    return value.strip()


def identifier(value):
    check(isinstance(value, str) and re.fullmatch("[0-9a-f]{16}", value), "not_found", 404)
    return value


def job(rid):
    return project_root() / "jobs" / identifier(rid)


def read(path):
    return json.loads(Path(path).read_bytes())


def library():
    home = project_root()
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    return home


@contextmanager
def locked(path, *, wait=True):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise Problem("busy", 409) from None
        yield


def projects():
    return sorted(
        (read(p) for p in library().glob("models/*.json")), key=lambda x: x["updated"], reverse=True
    )


def model_path(pid):
    return library() / "models" / (identifier(pid) + ".json")


def get(pid):
    path = model_path(pid)
    check(path.is_file(), "not_found", 404)
    return read(path)


@contextmanager
def edit(pid):
    path = model_path(pid)
    with locked(library() / ".catalog.lock"):
        model = get(pid)
        yield model
        model["updated"] = now()
        write_json(path, model)


def new(name, mode="half_body", profile="dancer"):
    check(mode in ("full_body", "half_body") and profile in ("calm", "lively", "dancer"))
    model = dict(
        schema=1,
        id=uid(),
        name=text(name, 60),
        mode=mode,
        profile=profile,
        head=None,
        approved=None,
        updated=now(),
        revisions=[],
        activity=[],
    )
    path = model_path(model["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, model)
    return model


def revision(model, rid):
    for rev in model["revisions"]:
        if rev["id"] == rid:
            return rev
    raise Problem("not_found", 404)


def reserve(pid, expected, kind, *, base=None, note="", author="Studio"):
    with edit(pid) as model:
        check(model["head"] == expected, "stale", 409)
        if expected:
            check(revision(model, expected)["state"] != "working", "busy", 409)
        if base:
            check(revision(model, base)["state"] not in ("working", "failed"), "unfinished", 409)
        rev = dict(
            id=uid(),
            number=len(model["revisions"]) + 1,
            kind=kind,
            parent=base,
            created=now(),
            note=text(note, 240) if note else "",
            author=text(author, 60),
            workflow=WORKFLOW,
            state="working",
            reviews=[],
            error=None,
        )
        model["revisions"].append(rev)
        model["head"] = rev["id"]
    return rev


def finish(pid, rid, state, error=None):
    with edit(pid) as m:
        rev = revision(m, rid)
        check(rev["state"] == "working", "stale", 409)
        rev.update(state=state, error=error, finished=now())


def review(pid, rid, action, author, *, layer=None, body="", thread=None, expected=None):
    """Human approval is local provenance. It never clears engine QA warnings."""
    author = text(author, 60)
    with edit(pid) as m:
        rev = revision(m, rid)
        check(rev["state"] not in ("failed", "working"), "unfinished", 409)
        event = dict(action=action, author=author, at=now(), revision=rid)
        threads = rev["reviews"]
        if action in ("comment", "pass"):
            if layer:
                path = job(rid) / "01_editable_sources/layout_manifest.json"
                check(
                    path.is_file()
                    and any(
                        row.get("id") == layer and not row.get("reference")
                        for row in read(path)["layers"]
                    )
                )
            item = dict(
                id=uid(),
                author=author,
                at=now(),
                layer=layer or None,
                body=text(body, 2000) if action == "comment" else "",
                done=action == "pass",
                kind=action,
            )
            threads.append(item)
            event["thread"] = item["id"]
        elif action in ("resolve", "reopen"):
            item = next((t for t in threads if t["id"] == thread and t["kind"] == "comment"), None)
            check(item, "not_found", 404)
            item.update(done=action == "resolve", by=author, changed=now())
            event["thread"] = thread
        elif action == "approve":
            check(expected == m["head"], "stale", 409)
            check(not any(not t["done"] for t in threads), "unresolved", 409)
            m["approved"] = rid
        else:
            raise Problem("invalid")
        if m["approved"] == rid and any(not t["done"] for t in threads):
            m["approved"] = None
            event["approval_withdrawn"] = True
        m["activity"].append(event)
    return m
