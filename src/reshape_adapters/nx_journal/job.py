"""Where NX starts: ``run_journal job.py -args request.json``, in the folder of the job."""

import sys
import traceback

from .serve import serve_job
from .session import Fail, Job, reason, the_session
from .solid import solid_job
from .tree import features_job

JOBS = {"solid": solid_job, "features": features_job, "serve": serve_job}


def main(path):
    job = Job(path)
    try:
        s = the_session()
        job.begin()
        job.r["nx"] = "{} {}".format(s.GetEnvironmentVariableValue("UGII_VERSION") or "NX",
                                     s.FullReleaseNumber).strip()
        JOBS[job.q["job"]](job)
        job.r["ok"] = True
        job.stage("done")
    except Fail as exc:
        job.r.update(error=str(exc), code=exc.code or "nx_error", nx_code=exc.nx_code)
        job.put()
    except Exception as exc:
        job.r.update(error=reason(exc), code="nx_error", nx_code=getattr(exc, "ErrorCode", None),
                     trace=traceback.format_exc()[-3000:])
        job.put()


if __name__ == "__main__":
    main(sys.argv[-1])
