"""input builders, run in order by scripts/001_build_inputs.py. A step is "module" (calls run) or "module:function";
modules are imported only when their step runs.

order: candidates -> geometry -> flow_catalog -> unaltered -> flow_pull -> study_set -> aorc -> snow -> tc; literature (own basins,
through the aorc / snow / tc pulls) after those
"""
import importlib

STEPS = {
    "candidates":   "firepeaks.inputs.candidates",
    "geometry":     "firepeaks.inputs.geometry",
    "flow_catalog": "firepeaks.inputs.flow_screen:run_catalog",
    "unaltered":    "firepeaks.inputs.unaltered",
    "flow_pull":    "firepeaks.inputs.flow_screen:run_pull",
    "study_set":    "firepeaks.inputs.study_set",
    "aorc":         "firepeaks.inputs.aorc",
    "snow":         "firepeaks.inputs.snow",
    "tc":           "firepeaks.inputs.tc:run_tc",
    "literature":   "firepeaks.inputs.literature",
    "tc_dem":       "firepeaks.inputs.tc:run_tc_dem",
    "nhdplus_attrs": "firepeaks.inputs.nhdplus_attrs",
    "statics":      "firepeaks.inputs.statics",
    "climate":      "firepeaks.inputs.climate",
    "burn":         "firepeaks.inputs.burn",
    "flowdist":     "firepeaks.inputs.flowdist",
}


def step(name: str):
    mod, _, fn = STEPS[name].partition(":")
    return getattr(importlib.import_module(mod), fn or "run")
