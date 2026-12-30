"""Per-trial features and a small, offline replay of selected channel signals."""

from pathlib import Path
import numpy as np
from . import FS
from .source import read_events, read_fif

BANDS = ((4, 8), (8, 13), (13, 30), (30, 40))
WINDOW = slice(384, 896)
DISPLAY = [0, 15, 39, 47, 75, 91, 103, 119]


def bandpower(x):
    """Log power in V², computed from the action interval only. Return N × (4C)."""
    x = np.asarray(x[..., WINDOW], dtype=np.float64)
    if x.shape[-1] != 2 * FS or not np.isfinite(x).all():
        raise ValueError("Expected two seconds of finite samples per trial")
    hann = np.hanning(FS)
    psd = 0.
    for offset in (0, FS // 2, FS):
        segment = x[..., offset:offset + FS]
        tapered = (segment - segment.mean(axis=-1, keepdims=True)) * hann
        psd += abs(np.fft.rfft(tapered)) ** 2
    # One-sided non-DC frequencies, 1 Hz resolution.
    psd *= 2 / (3 * FS * (hann @ hann))
    powers = np.stack([psd[..., a:b].sum(-1) for a, b in BANDS], axis=-1)
    return np.log(np.maximum(powers, 1e-30)).reshape(len(x), -1)


def extract(root, dest):
    batches = []
    layout = None
    for session in (1, 2, 3):
        prefix = f"sub-01_ses-0{session}_"
        events, runs = read_events(root / (prefix + "events.dat"), session)
        eeg, ch = read_fif(root / (prefix + "eeg-epo.fif"), events, 128)
        exg, external = read_fif(root / (prefix + "exg-epo.fif"), events, 8)
        if external != [f"EXG{i}" for i in range(1, 9)] or (layout and layout != ch):
            raise ValueError("Inconsistent sensor order")
        layout = ch
        inner = events[:, 2] == 1
        visual = events[:, 2] == 2
        if not np.array_equal(np.bincount(events[inner, 1]), np.full(4, sum(inner) // 4)):
            raise ValueError("Unbalanced inner-speech trials")
        bipolar = exg[inner, 2::2] - exg[inner, 3::2]
        arrays = dict(
            eeg=bandpower(eeg[inner]), peripheral=bandpower(bipolar),
            visual=bandpower(eeg[visual]), y=events[inner, 1], visual_y=events[visual, 1],
            run=runs[inner], visual_run=runs[visual], session=events[inner, 3],
            visual_session=events[visual, 3], trial=np.flatnonzero(inner) + 1,
            visual_trial=np.flatnonzero(visual) + 1,
        )
        # Replay is deliberately separate from model inputs. Average pairs for display,
        # remove each channel's epoch mean, and store tenths of a microvolt.
        traces = np.concatenate((eeg[inner][:, DISPLAY], bipolar), axis=1)[..., :1152]
        traces = traces.reshape(len(traces), 11, 576, 2).mean(-1)
        arrays["traces"] = np.rint((traces - traces.mean(-1, keepdims=True)) * 1e7).astype("<i4")
        batches.append(arrays)
        print(f"Session {session}: {sum(inner)} inner / {sum(visual)} visual trials")
    data = {k: np.concatenate([batch[k] for batch in batches]) for k in batches[0]}
    data["channels"] = np.array([layout[i] for i in DISPLAY] + ["EXG3−4", "EXG5−6", "EXG7−8"])
    data["layout"] = np.array(layout)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **data)
