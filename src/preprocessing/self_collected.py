"""Read multiplexed BrainVision records in private manifest order (times in seconds)."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

KEYS = (1, 2, 7, 8)
FORMATS = {"IEEE_FLOAT_32": "<f4", "INT_16": "<i2", "INT_32": "<i4"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preprocess(x, mode):
    require(mode in ("basic", "enhanced"), "Unknown preprocessing mode")
    sos = butter(4, [2, 30], fs=250, btype="bandpass", output="sos")
    z = sosfiltfilt(sos, x, axis=-1).copy()
    if mode == "enhanced":
        z -= np.median(z, axis=1, keepdims=True)
        med = np.median(z, axis=2, keepdims=True)
        cutoff = 6 * 1.4826 * np.maximum(np.median(abs(z - med), axis=2, keepdims=True), 1e-8)
        z = np.clip(z, med - cutoff, med + cutoff)
        z -= z.mean(axis=1, keepdims=True)
    return z


def powers(x):
    f, p = welch(x, fs=250, nperseg=250, noverlap=125, axis=-1)
    return np.concatenate(
        [np.log(p[:, :, (f >= a) & (f < b)].sum(axis=-1) + 1e-12) for a, b in [(8, 13), (13, 30)]],
        axis=1,
    )


def read_record(header, names):
    head = header.read_text("utf-8-sig")

    def get(key):
        match = re.search("^" + key + "=(.*)", head, re.M)
        require(match, "Missing BrainVision field " + key)
        return match[1].strip()

    ch = int(get("NumberOfChannels"))
    fs = 1e6 / float(get("SamplingInterval"))
    require(get("DataOrientation") == "MULTIPLEXED" and fs in (250, 500), "Unexpected layout/rate")
    fs = int(fs)
    channels = [get(f"Ch{i + 1}").split(",") for i in range(ch)]
    labels = [c[0] for c in channels]
    names = names or labels[:32]
    require(
        len(names) == 32 and all(labels.count(k) == 1 for k in names), "Ambiguous or missing EEG channel"
    )
    ix = [labels.index(k) for k in names]
    require(all(channels[i][3].lower() in ("µv", "μv", "uv") for i in ix), "Expected microvolts")
    gain = np.array([float(channels[i][2]) for i in ix])
    require(np.isfinite(gain).all() and (gain > 0).all(), "Bad channel gain")
    binary = header.parent / get("DataFile")
    markers = header.parent / get("MarkerFile")
    x = np.memmap(binary, dtype=FORMATS[get("BinaryFormat")], mode="r").reshape(-1, ch)
    m = markers.read_text("utf-8-sig")
    events = sorted(
        (int(p) - 1, int(k), c)
        for c, k, p in re.findall(r",([RS])\s*(\d+),(\d+),", m)
        if 1 <= int(k) <= 12
    )
    loss = [int(i) - 1 for i in re.findall(r"LostSamples: [0-9]+,([0-9]+)", m)]
    breaks = set(loss) | {int(q) - 1 for q in re.findall(r"=New Segment,[^,]*,(\d+),", m) if int(q) > 1}
    hashes = {
        key: digest(path)
        for key, path in zip(("header", "binary", "markers"), (header, binary, markers))
    }
    return x, fs, names, ix, gain, events, breaks, hashes


def prepare(manifest, output):
    """Manifest rows encode acquisition order. Use the header's curated marker stream."""
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(
        all({"position", "role", "header", "binary_sha256"} <= r.keys() for r in rows),
        "Manifest must include position, role, header, binary_sha256",
    )
    require(
        [r["position"] for r in rows] == [str(i) for i in range(1, 18)],
        "Manifest order differs from the fixed acquisition roster",
    )
    require(
        [r["role"] for r in rows] == ["main"] * 6 + ["candidate"] * 11,
        "Expected six main then eleven candidate rows",
    )
    headers = [(manifest.parent / r["header"]).resolve(strict=True) for r in rows]
    require(len(set(headers)) == len(headers), "Repeated record")
    names, counts = None, dict.fromkeys(KEYS, 0)
    primary, pressure, qc, sources = [], [], [], []
    for subject, header in enumerate(headers, 1):
        data, fs, names, ix, gain, events, breaks, hashes = read_record(header, names)
        require(
            rows[subject - 1]["binary_sha256"].lower() == hashes["binary"],
            "Waveform digest does not match its position in the acquisition roster",
        )
        require(all(hashes["binary"] != s["binary"] for s in sources), "Duplicate waveform in manifest")
        sources.append(hashes)
        main = subject <= 6
        if main:
            require(fs == 250, "Main acquisition must be at 250 Hz")
        full = len({k for _, k, _ in events}) == 12
        flat = overlap = boundary = high = nonfinite = 0
        selected = []
        for j, (p, k, _) in enumerate(events):
            a, b = p - 3 * fs // 2, p + 7 * fs // 2
            if a < 0 or b > len(data):
                boundary += 1
                continue
            raw = data[a:b][:, ix]
            v = (raw * gain).T
            constant = bool(np.any(np.ptp(v, axis=-1) == 0))
            crossing = any(a <= q < b for q in breaks)
            flat += int(constant)
            overlap += int(crossing)
            if fs == 500:
                v = resample_poly(v, 1, 2, axis=-1)
            win = v[:, 500:1250]
            z = preprocess(win, "basic")
            pp = np.ptp(z - np.median(z, axis=0), axis=-1)
            is_finite = np.isfinite(pp).all()
            n_high = int((pp > 200).sum())
            high += int(n_high > 0)
            nonfinite += int(not is_finite)
            if not full or constant or crossing or not is_finite or k not in KEYS:
                continue
            if main:
                # Match the original unit conversion: calibrate to volts, then export µV.
                window = (raw[500:1250] * (gain * 1e-6)).T * 1e6
                source_index = counts[k]
                counts[k] += 1
            else:
                # The pressure cohort's original export quantized to float32 before filtering.
                window = win.astype(np.float32).astype(np.float64)
                source_index = j
            selected.append(((subject, k, source_index, j, n_high), window))
        if flat > len(events) * 0.25:
            selected.clear()
        (primary if main else pressure).extend(selected)
        qc.append(
            dict(
                record=subject,
                fs=fs,
                channels=data.shape[1],
                events=len(events),
                classes=len({k for _, k, _ in events}),
                out_of_bounds=boundary,
                flat=flat,
                crossing=overlap,
                high=high,
                nonfinite=nonfinite,
                retained=len(selected),
            )
        )
    require(
        (len(primary), len(pressure)) == (130, 224),
        "Unexpected cohort sizes. Check marker curation and ordering.",
    )
    meta, waves = zip(*(primary + pressure))
    write_data(
        output,
        np.ascontiguousarray(waves),
        np.asarray(meta),
        names,
        False,
        qc,
        sources,
        manifest_sha256=digest(manifest),
    )


def check_cohorts(meta, qc):
    """Aggregate protocol constraints. No individual mapping is embedded in the code."""
    require(len(qc) == 17 and sum(r["events"] for r in qc[:6]) == 390, "Main marker count changed")
    require(all(r["fs"] == 250 and r["channels"] == 32 for r in qc[:6]), "Main acquisition changed")
    require(
        all(r["fs"] == 500 and r["retained"] == 32 for r in qc[6:] if r["retained"]),
        "Unexpected pressure acquisition or trial count",
    )
    require(
        [int(np.sum(meta[:130, 1] == k)) for k in KEYS] == [28, 30, 36, 36], "Main class counts changed"
    )
    require(
        np.sum(meta[:130, 4] == 0) == 46 and len(set(meta[:130][meta[:130, 4] == 0, 0])) == 5,
        "Unexpected main amplitude flags",
    )
    require(
        np.all(meta[130:, 4] > 0), "Expected every pressure window to exceed the amplitude threshold"
    )
    require(
        all(
            np.sum((meta[130:, 0] == g) & (meta[130:, 1] == k)) == 8
            for g in np.unique(meta[130:, 0])
            for k in KEYS
        ),
        "Unbalanced pressure record",
    )


def write_data(output, x, meta, names, synthetic, qc, sources, manifest_sha256=None):
    require(x.shape == (354, 32, 750) and np.isfinite(x).all(), "Invalid EEG tensor")
    require(
        meta.shape == (354, 5) and set(meta[:130, 0]) == set(range(1, 7)), "Invalid subject metadata"
    )
    require(len(set(meta[130:, 0])) == 7 and min(meta[130:, 0]) > 6, "Pressure cohort overlaps main")
    require(all(np.count_nonzero(meta[130:, 1] == k) == 56 for k in KEYS), "Unbalanced pressure cohort")
    require(len(set(map(tuple, meta[:, [0, 3]]))) == len(meta), "Duplicate event")
    require(
        all(set(meta[meta[:, 0] == i, 1]) == set(KEYS) for i in np.unique(meta[:, 0])), "Missing class"
    )
    if not synthetic:
        check_cohorts(meta, qc)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "inputs.json").exists() or (output / "weights").exists():
        raise FileExistsError("Prepared data already exist. Use a new output directory.")
    path = output / "windows.npz"
    with path.with_suffix(".tmp").open("wb") as fp:
        np.savez(fp, x=x, meta=meta, channels=names)
    path.with_suffix(".tmp").replace(path)
    summary = dict(
        synthetic=synthetic,
        manifest_sha256=manifest_sha256,
        preparation_sha256=digest(Path(__file__)),
        sha256=digest(path),
        sources=sources,
        records=qc,
        main=len(meta[:130]),
        pressure=len(meta[130:]),
        main_below_threshold=int((meta[:130, 4] == 0).sum()),
        pressure_high=int((meta[130:, 4] > 0).sum()),
    )
    (output / "inputs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print({k: v for k, v in summary.items() if k not in ("records", "sources")}, flush=True)
