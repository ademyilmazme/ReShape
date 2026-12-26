"""The solid imported from STEP: the forms of its file are tried in order until one arrives as the
solid it is, which is measured here (``measure``) and not taken from what NX says about it."""

import time

from .measure import (
    better,
    measure,
    read_points,
    sample_faces,
    write_points,
)
from .session import (
    Fail,
    close,
    dress,
    import_step,
    new_part,
    open_part,
    save,
    show,
    solid_bodies,
)

SAME_REL = 1e-6  # of volume and area: a part before it was saved and after it was opened again
#: one more form, and then to save the best one and measure it again: as many times the slowest form
ONE_MORE = 2.5


def attempt_form(job, k, form, points, edge_points):
    """One form of the file in a part of its own: (part, its account). ``measure`` of the account
    holds the verdict."""
    q, t = job.q, time.time()
    job.stage("import")
    part = new_part(f"form{k}.prt")
    _, _, errors = import_step(part, form["file"], form.get("optimize", False))
    row = {"form": form["form"], "part": f"form{k}.prt", "import_errors": errors,
           "import_seconds": round(time.time() - t, 2)}
    job.r["attempts"].append(row)
    job.stage("measure")
    row["measure"] = measure(part, q["reference"], points, edge_points, q.get("limits"),
                             q.get("measure_seconds", 20.0))
    job.put()
    return part, row


def import_solid(job):
    """The best form as the displayed part, with its account. Stops at the first that is the same
    solid; one that is merely near, or about which something is open, is kept while the next is
    tried, if there is time: a good part must not be lost over a better one."""
    q = job.q
    points, edge_points = (read_points(q["reference"][k]) for k in ("points", "edge_points"))
    job.r["attempts"] = []
    best = row = None
    slowest = 0.0
    for k, form in enumerate(q["forms"]):
        begun = time.time()
        part, now = attempt_form(job, k, form, points, edge_points)
        slowest = max(slowest, time.time() - begun)
        if row is None or better(now["measure"], row["measure"]):
            if best is not None:
                close(best)
            best, row = part, now
        else:
            close(part)
        verdict = row["measure"]["verdict"]
        if verdict == "same" or verdict == "near" and job.working() > q.get("settle_seconds", 60.0):
            break
        if verdict != "wrong" and job.left() < ONE_MORE * slowest:
            break
    show(best)
    return best, row


def deliver(job, part, name, account, reference):
    """Save ``part`` (its file is ``name``), open it again and measure what is on the disk: the
    same body as before it was saved (``account``, measured against ``reference``). NX's own points
    on its faces go to ``nx_points.txt``, for the way back to ReShape's solid. The part as opened
    again is returned."""
    q, r = job.q, job.r
    job.stage("save")
    solids = solid_bodies(part)
    dress(part, q.get("attributes", {}), q.get("body_name", ""), solids[0] if solids else None)
    save(part)
    close(part)
    job.stage("reopen")
    part = open_part(name)
    ref = dict(reference, edge_length=0.0)
    ref.update({key: account["mass"][key] for key in ("volume", "area", "accuracy")})
    limits = dict(q.get("limits") or {}, volume_rel=SAME_REL, area_rel=SAME_REL)
    again = r["reopened"] = measure(part, ref, read_points(ref["points"])[:300], [], limits)
    if again["verdict"] == "wrong" or again["faces"] != account["faces"]:
        raise Fail("the part opened again is not the part that was saved: "
                   + "; ".join(again["reasons"] or ["other faces"]), "part_damaged")
    job.stage("sample")
    rows, bare = sample_faces(solid_bodies(part), q.get("sample", 1500))
    write_points("nx_points.txt", rows)
    r.update(part=name, nx_points="nx_points.txt", nx_points_n=len(rows), nx_faces_bare=len(bare))
    return part


def solid_job(job):
    """The whole job: import, measure, save, open again."""
    part, row = import_solid(job)
    m = row["measure"]
    job.r.update(form=row["form"], measure=m, verdict=m["verdict"])
    if m["verdict"] == "wrong":
        raise Fail("; ".join(m["reasons"]), "geometry_differs")
    close(deliver(job, part, row["part"], m, job.q["reference"]))
