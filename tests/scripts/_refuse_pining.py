"""A run environment in which importing the pining loader raises (refit 4.144.0).

`refusing_env(tmp)` writes a ``sitecustomize.py`` whose meta-path finder refuses ``scripts._loader_pining`` and
returns an environment that puts it first on ``PYTHONPATH``: a pipeline run in a subprocess with it fails the moment
anything it runs imports the pining source, so a job that reads only its staged dataset passes and one that rebuilds
from pining fails."""

from __future__ import annotations

import os
import pathlib

_SITECUSTOMIZE = """
import sys


class _RefusePining:
    def find_spec(self, name, path=None, target=None):
        if name == "scripts._loader_pining":
            raise ImportError("this run must read its staged dataset, never the pining source")
        return None


sys.meta_path.insert(0, _RefusePining())
"""


def refusing_env(tmp: pathlib.Path) -> dict[str, str]:
    hook = pathlib.Path(tmp) / "refuse_pining"
    hook.mkdir(parents=True, exist_ok=True)
    (hook / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(hook), str(pathlib.Path.cwd()), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    return env
