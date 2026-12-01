"""Run FIDDLE (msfiddle) formula prediction for the formula workflow.

FIDDLE runs in the MS-Emblator environment (requirements-extras.txt installs
msfiddle and CPU torch) and is called directly. Only when msfiddle is not
importable here, msemblator.sirius_free.run_fiddle is started with another
environment's Python (formula_prediction.fiddle.python, or conda_env via `conda run`).
"""
import importlib.util
import json
import os
import shutil
import subprocess

from msemblator.paths import PROJECT_ROOT

# Settings that select the environment; everything else is passed to FIDDLE.
ENVIRONMENT_KEYS = ("python", "conda_env")


def fiddle_python(settings):
    """Command prefix that starts Python in the FIDDLE environment."""
    if settings.get("python"):
        return [str(settings["python"])]
    env = settings.get("conda_env")
    if env:
        conda = os.environ.get("CONDA_EXE") or shutil.which("conda") or "conda"
        return [conda, "run", "--no-capture-output", "-n", str(env), "python"]
    raise RuntimeError(
        "msfiddle is not installed in this environment. Start MS-Emblator with msemblator.cmd / "
        "msemblator_gui.cmd (they update the environment), or run: python -m msemblator.fiddle_setup --run"
    )


def run_fiddle(input_msp, output_dir, settings=None):
    """Run FIDDLE on input_msp; candidates are written to <output_dir>/fiddle/fiddle_candidates.csv."""
    settings = dict(settings or {})
    params = {k: v for k, v in settings.items() if k not in ENVIRONMENT_KEYS}
    candidates = os.path.join(output_dir, "fiddle", "fiddle_candidates.csv")

    if importlib.util.find_spec("msfiddle") is not None:
        from msemblator.sirius_free.annotators import fiddle_runner
        fiddle_runner.run(input_msp, output_dir, params)
    else:
        command = fiddle_python(settings) + [
            "-m", "msemblator.sirius_free.run_fiddle",
            "--input", str(input_msp),
            "--output", str(output_dir),
            "--params", json.dumps(params),
        ]
        src_dir = str(PROJECT_ROOT / "src")
        python_path = os.pathsep.join(p for p in (src_dir, os.environ.get("PYTHONPATH")) if p)
        env = {**os.environ, "PYTHONPATH": python_path, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"}
        # Read the output through Python, so --parallel_tools can hold it back like the other tools'.
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end="")
            return_code = proc.wait()
        if return_code != 0:
            raise RuntimeError(f"FIDDLE failed with exit code {return_code}.")

    if not os.path.isfile(candidates):
        raise RuntimeError(f"FIDDLE did not write {candidates}")
    return candidates
