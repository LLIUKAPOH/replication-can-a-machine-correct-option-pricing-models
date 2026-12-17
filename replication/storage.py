"""Atomic aggregate-only checkpoints. Never overwrite a different specification."""

import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from .data import CONTROLS, OPTIONS, ROOT, TENS
from .network import SCG


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def begin(cfg):
    out = cfg.output.resolve()
    spec = {
        k: v
        for k, v in vars(cfg).items()
        if k not in ("workers", "output", "resume", "options", "controls")
    }
    spec["option_input"] = cfg.options.name
    spec["standard_options_path"] = cfg.options.resolve() == OPTIONS.resolve()
    spec["scg_sigma"], spec["scg_lambda"] = SCG[cfg.profile]
    spec["python"] = platform.python_version()
    spec["packages"] = {pkg: version(pkg) for pkg in ("numpy", "duckdb", "scipy")}
    files = sorted(Path(__file__).resolve().parent.rglob("*.py"))
    files.extend(ROOT / "data_tools" / p for p in ("prepare_options.py", "audit.py"))
    if getattr(cfg, "parity", "standard") != "standard":
        files.append(TENS)
    if cfg.stage == "panel":
        spec["control_input"] = cfg.controls.name
        spec["standard_controls_path"] = cfg.controls.resolve() == CONTROLS.resolve()
        files.extend(
            ROOT / "data_tools" / p
            for p in ("build_daily.py", "build_base_daily.py", "short_quotes.py")
        )
    spec["sha256"] = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}
    spec["sha256"]["input_options"] = sha256(cfg.options.read_bytes()).hexdigest()
    if cfg.stage == "panel":
        spec["sha256"]["input_controls"] = sha256(cfg.controls.read_bytes()).hexdigest()
    spec = json.loads(json.dumps(spec))
    manifest = out / "settings.json"
    if cfg.resume:
        if not manifest.exists() or read_json(manifest) != spec:
            raise ValueError(
                "Resume requires identical settings, source, input files and environment"
            )
    else:
        out.mkdir(exist_ok=False, parents=True)
        write_json(manifest, spec)
    return out
