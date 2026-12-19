#!/usr/bin/env python3
"""Thirteenth version (registered in docs/DOD_V13_BLIND_PREREG.md): everything that is read from the pictures of an own
dash-cam clip for the ego speed from the marking geometry alone.

Input picture: 1920 x 1080 (a 2560 x 1440 file is scaled to it first; any other size is refused), every second picture
(12.5 per second of the 25), rows >= 906 black: they are cropped away and padded back inside ffmpeg before any frame is
encoded (the burned-in lines start at row 921). Every pixel of rows >= 912 (the next 16-row JPEG block edge) must be
exactly 0 in every written frame; this is checked on every frame and a clip that fails is not measured. Band bottom
0.8333 (row 900). The frames are temporary and are removed when the clip is done.

  horizon  first pass: tools/marking_geometry.py run with the tool's own detection rows (from 0.4 h). Kept: the clip's
           horizon row, how many windows keep it, whether the dash gate passes -> <tag>_p1.json
  measure  second pass, detection rows from 0.06 h above the horizon of the clip's camera state (tw_states.py states):
           the full marking run -> <tag>_run.json; the top-hat brightness along both lane lines for every picture (what
           the run's ego step reads; it does not depend on the camera constant) -> <tag>_prof.npz; the image motion of the
           road band per second (the measure of tools/v12/stationary.py, band from the state's horizon, at two picture
           widths) -> <tag>_motion.json

Reads only the pictures above row 906: never the burned-in text, the audio or a metadata value. No answer, no GPU.
usage: tw_measure.py horizon --list TAGS.tsv --raw DIR --out DIR --tmp DIR [--workers N]
       tw_measure.py measure --list TAGS.tsv --raw DIR --out DIR --tmp DIR --states STATES.json [--track state] [--workers N]
       TAGS.tsv: tab-separated with a header; columns file, tag, trip_id are used
"""
import argparse, csv, json, os, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

FF = str(Path.home() / ".local/bin/ffmpeg")
SIZES = ((1920, 1080), (2560, 1440))
MASK_Y, RULE_Y = 906, 912
FPS = 12.5                                   # every second picture of 25 per second
BAND = 0.8333
CYCLE_M, DUTY = 10.0, 0.4                    # Taiwan lane line: 4 m painted, 6 m gap
DET_ABOVE = 0.06                             # second pass: detection rows start this share of the height above the horizon
FLOW_W = (320, 640)
SIDES = ("left", "right")
VF = f"scale=1920:1080:flags=area,crop=1920:{MASK_Y}:0:0,pad=1920:1080:0:0:black,select='not(mod(n\\,2))'"


def source_size(path):
    c = cv2.VideoCapture(str(path))
    s = (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    c.release()
    return s


def extract(src, d, pictures=None):
    """Masked frames of one clip in d (emptied first); returns (frames, size) or raises. pictures: the clip's number of
    pictures when the list gives it; the frames written must then be every second one of them."""
    size = source_size(src)
    if size not in SIZES:
        raise ValueError(f"picture size {size} is not one of {SIZES}")
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    p = subprocess.run([FF, "-nostdin", "-v", "error", "-i", str(src), "-vf", VF, "-vsync", "vfr", "-q:v", "3",
                        str(d / "f%05d.jpg")])
    frames = sorted(d.glob("f*.jpg"))
    if p.returncode != 0 or len(frames) <= 100:
        raise ValueError(f"decoding stopped (code {p.returncode}, {len(frames)} frames)")
    if [f.name for f in frames] != [f"f{i:05d}.jpg" for i in range(1, len(frames) + 1)]:
        raise ValueError("the written frames are not numbered 1..n")
    if pictures and abs(len(frames) - (int(pictures) + 1) // 2) > 2:
        raise ValueError(f"{len(frames)} frames written, {int(pictures)} pictures in the clip")
    for f in frames:
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if g is None or g.shape != (1080, 1920) or int(g[RULE_Y:].max()) != 0:
            raise ValueError(f"mask check failed on {f.name}")
    return frames, size


def remove(tmp, tag):
    x = (tmp / tag).resolve()
    assert x.parent == tmp.resolve() and x.name == tag
    shutil.rmtree(x, ignore_errors=True)


def write_json(path, obj):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(obj))
    t.rename(path)


def do_horizon(job):
    r, raw, out, tmp = job
    tag = r["tag"]
    o = out / f"{tag}_p1.json"
    if o.exists():
        return tag, "have"
    import depth_dash_scale as D, marking_geometry as MG
    t0 = time.time()
    try:
        frames, size = extract(raw / r["file"], tmp / tag / "frames", r.get("pictures"))
        res = MG.run(str(tmp / tag / "frames"), FPS, CYCLE_M, DUTY, BAND, 1, dp=dict(D.PARAMS))
        keep = {k: res.get(k) for k in ("n_frames", "height", "width", "fps", "det_rows", "bonnet_row", "horizon", "status",
                                        "reason", "A", "lines_used", "sides")}
        keep.update(tag=tag, source_size=list(size), seconds=round(time.time() - t0, 1))
        write_json(o, keep)
        h = res.get("horizon") or {}
        msg = f"{res['status']} horizon {h.get('median')} kept {h.get('kept')}/{h.get('windows')}"
    except BaseException as e:               # noqa: BLE001  (the temporary frames must go in every case)
        msg = f"stopped: {type(e).__name__} {str(e)[:80]}"
    finally:
        remove(tmp, tag)
    return tag, msg


def line_profiles(run, frames, D, MG):
    """The brightness rows of marking_geometry.run's ego step, per picture: under the picture's own window and, where the
    window changes, under the previous picture's window. A row list always runs from y_near upward one row at a time, so
    only its length is kept."""
    dp, h = run["dash_params"], run["height"]
    idx = list(range(0, len(frames), run["step"]))
    track = dict(windows=run["windows"])
    y_near = run["det_rows"][1] - 1
    half_px = max(4, int(round(dp["band_half_px"] * h / 1080)))
    margin = dp["vp_margin"]
    win, vp, buf, table = [], [], [], []      # table rows: sample, kind (0 own, 1 under previous), side, offset, length
    lines = {}                               # window centre -> its two lines and horizon row
    off, prev = 0, None
    for n, i in enumerate(idx):
        g = MG.geometry(D.lines_for(track, n))
        th = D.white_tophat(MG._gray(frames[i]), run["tophat_px"])
        win.append(-1 if g is None else g["win"])
        vp.append(np.nan if g is None else g["vp"])
        todo = []
        if g is not None:
            lines[g["win"]] = g
            todo += [(0, s, g) for s in range(2)]
        if prev is not None and (g is None or g["win"] != prev["win"]):
            todo += [(1, s, prev) for s in range(2)]
        for kind, s, gg in todo:
            rows, B = MG.brightness_along(th, gg[SIDES[s]], gg["vp"], y_near, h, half_px, margin)
            if len(rows):
                assert rows[0] == y_near and rows[-1] == y_near - len(rows) + 1
            b = B.astype(np.uint8)
            assert np.array_equal(b, B)
            table.append((n, kind, s, off, len(b)))
            buf.append(b)
            off += len(b)
        prev = g
    return dict(frame=np.array(idx, np.int32), win=np.array(win, np.int32), vp=np.array(vp, np.float64),
                table=np.array(table, np.int64).reshape(-1, 5), B=np.concatenate(buf) if buf else np.zeros(0, np.uint8),
                y_near=np.int32(y_near))


def motion_seconds(frames, fps, top, bot, width, W):
    """tools/v12/stationary.py's measure (Farneback flow between a picture and the next, five starts per second, median
    and upper percentiles of the flow magnitude over the road band) at picture width W."""
    sc = W / width
    t0, t1 = int(top * sc), int(bot * sc)
    nsec = int(len(frames) / fps)
    if t1 - t0 < 1:
        return dict(width_px=W, band_rows_px=[t0, t1], no_band=True, seconds=[])

    def grey(i):
        g = cv2.imread(str(frames[i]), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(g, (W, int(round(g.shape[0] * sc))), interpolation=cv2.INTER_AREA)

    secs = []
    for b in range(nsec):
        vals = []
        for k in range(5):
            i = int(round(b * fps + k * fps / 5))
            if i + 1 >= len(frames):
                break
            a, c = grey(i), grey(i + 1)
            fl = cv2.calcOpticalFlowFarneback(a[t0:t1], c[t0:t1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            vals.append(np.percentile(np.hypot(fl[..., 0], fl[..., 1]), [50, 75, 90]))
        v = np.median(np.array(vals), axis=0) if vals else None
        secs.append(dict(second=b, pairs=len(vals), p50=None if v is None else round(float(v[0]), 4),
                         p75=None if v is None else round(float(v[1]), 4), p90=None if v is None else round(float(v[2]), 4)))
    return dict(width_px=W, band_rows_px=[t0, t1], seconds=secs)


def do_measure(job):
    r, raw, out, tmp, st, track = job
    tag = r["tag"]
    o = out / f"{tag}_run.json"
    if o.exists() and (out / f"{tag}_motion.json").exists():
        return tag, "have"
    if st is None:
        return tag, "no camera state for this clip's trip: not measured"
    import depth_dash_scale as D, marking_geometry as MG
    cv2.setNumThreads(1)
    t0 = time.time()
    try:
        frames, size = extract(raw / r["file"], tmp / tag / "frames", r.get("pictures"))
        tm = dict(frames=round(time.time() - t0, 1))
        det_top = round(st["horizon"] / 1080 - DET_ABOVE, 4)
        restore = None
        if track == "state":
            import tw_track
            restore = tw_track.use(MG, st["horizon"])
        try:
            res = MG.run(str(tmp / tag / "frames"), FPS, CYCLE_M, DUTY, BAND, 1, dp=dict(D.PARAMS, det_top=det_top))
        finally:
            if restore:
                restore()
        tm["run"] = round(time.time() - t0, 1)
        res["frames_dir"] = None
        res["v13"] = dict(tag=tag, source_size=list(size), state=st["id"], state_horizon=st["horizon"], det_top=det_top,
                          track=track)
        if res.get("windows") and (res.get("horizon") or {}).get("kept"):
            np.savez_compressed(out / f"{tag}_prof.tmp.npz", **line_profiles(res, frames, D, MG))
            (out / f"{tag}_prof.tmp.npz").rename(out / f"{tag}_prof.npz")
        tm["profiles"] = round(time.time() - t0, 1)
        top = int(st["horizon"] + 0.04 * res["height"])
        bot = min(int(res["band_bottom"] * res["height"]), int(res.get("bonnet_row") or res["height"])) - 2
        mo = dict(tag=tag, fps=res["fps"], band_rows=[top, bot],
                  widths={str(W): motion_seconds(frames, res["fps"], top, bot, res["width"], W) for W in FLOW_W})
        write_json(out / f"{tag}_motion.json", mo)
        tm["motion"] = round(time.time() - t0, 1)
        res["v13"]["seconds_after"] = tm
        write_json(o, res)
        msg = f"{res['status']} horizon {(res.get('horizon') or {}).get('median')} A {res.get('A')} lines {res.get('lines_used')}"
    except BaseException as e:               # noqa: BLE001
        msg = f"stopped: {type(e).__name__} {str(e)[:80]}"
    finally:
        remove(tmp, tag)
    return tag, msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("horizon", "measure"))
    ap.add_argument("--list", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--states")
    ap.add_argument("--track", choices=("clip", "state"), default="clip",
                    help="measure: lane-line pairs held against the clip's own median crossing row (the tool) or the state's horizon (tw_track.py)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    tmp = Path(a.tmp) / f"job{os.getpid()}"       # a folder of its own, so that no other run's clean-up can touch it
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.list), delimiter="\t") if (raw / r["file"]).exists()]
    if a.cmd == "horizon":
        jobs, fn = [(r, raw, out, tmp) for r in rows], do_horizon
    else:
        S = json.load(open(a.states))
        jobs, fn = [(r, raw, out, tmp, S["states"].get(S["trips"].get(r["trip_id"], {}).get("state") or ""), a.track)
                    for r in rows], do_measure
    print(a.cmd, "clips", len(jobs), flush=True)
    with Pool(a.workers) as pool:
        for n, (tag, msg) in enumerate(pool.imap_unordered(fn, jobs), 1):
            print(time.strftime("%H:%M:%S"), f"{n}/{len(jobs)}", tag, msg, flush=True)
    left = len(list(tmp.iterdir()))
    print("temporary folders left:", left, flush=True)
    if not left:
        tmp.rmdir()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
