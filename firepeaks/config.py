"""Settings and local secrets (eg API keys, gee project IDs)

load()      config/default.yaml as a dict, plus every `paths:` entry resolved to an absolute Path. With
            events.scope whole_record the event-dependent step folders (EVENT_STEPS) get events.out_suffix, so the
            whole-record and post-fire tables live side by side and neither overwrites the other
ee_init()   Earth Engine initialised with the project in .env (EE_PROJECT); if anyone other than me uses this, try not to 
            harde code project ID, a bot may scrape it from github and run up your limits

.env lives at the repo root, is gitignored, and holds KEY=VALUE lines (see .env.example) *the .env I use is gitignored sorry! 
"""
from __future__ import annotations
import os
from pathlib import Path
import yaml
import ee 
import time

REPO = Path(__file__).resolve().parents[1]
EVENT_STEPS = ("s02", "s04", "s05", "s06")      # outputs that depend on which peaks were searched for


def load(path: str | Path | None = None) -> tuple[dict, dict[str, Path]]:
    """(cfg, P): the yaml as a dict, and every `paths:` entry as an absolute Path"""
    path = Path(path) if path else REPO / "config" / "default.yaml"
    cfg = yaml.safe_load(path.read_text())
    P = {k: (REPO / v).resolve() for k, v in cfg["paths"].items()}
    ev = cfg.get("events", {})
    if ev.get("scope", "post_fire") == "whole_record":
        for k in EVENT_STEPS:
            P[k] = P[k].with_name(P[k].name + ev.get("out_suffix", "_whole_record"))
    return cfg, P


def load_env(path: str | Path | None = None) -> None:
    """read KEY=VALUE lines from .env into os.environ (blank lines and # comments ignored; quotes stripped)"""
    path = Path(path) if path else REPO / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))

def env(key: str) -> str:
    load_env()
    v = os.environ.get(key)
    if not v:
        raise RuntimeError(f"{key} is not set: add `{key}=...` to {REPO / '.env'} (see .env.example)")
    return v


def ee_init(project: str | None = None) -> None:
    """ee.Initialize with the given project, else EE_PROJECT from .env"""
    import ee
    ee.Initialize(project=project or env("EE_PROJECT"))

def get(obj, tries=6):
    """getInfo with backoff for GEE"""
    for k in range(tries):
        try:
            return obj.getInfo()
        except ee.EEException as e:
            if k == tries - 1 or not any(t in str(e) for t in ("concurrent", "Too many", "rate", "timed out")):
                raise
            time.sleep(5 * 2 ** k)

