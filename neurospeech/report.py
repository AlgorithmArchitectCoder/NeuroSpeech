"""Render an entirely offline HTML research report."""

import base64
import json
from pathlib import Path
import numpy as np
from . import SEED, WORDS


def render(data, results, output):
    traces = data["traces"]
    if np.max(np.abs(traces)) > 32767:
        raise ValueError("Display signals would overflow the report codec")
    payload = dict(words=WORDS, seed=SEED, models=results, channels=data["channels"].tolist(),
                   traces=base64.b64encode(traces.astype("<i2").tobytes()).decode("ascii"))
    package = Path(__file__).parent
    template = (package / "template.html").read_text(encoding="utf-8")
    html = template.replace("/* STYLE */", (package / "report.css").read_text(encoding="utf-8"))
    html = html.replace("/* SCRIPT */", (package / "report.js").read_text(encoding="utf-8"))
    html = html.replace("/* DATA */", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    Path(output).write_text(html, encoding="utf-8")
