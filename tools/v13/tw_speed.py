#!/usr/bin/env python3
"""Thirteenth version (registered in docs/DOD_V13_BLIND_PREREG.md): ego speed per second of an own dash-cam clip from what
tw_measure.py measure read from its pictures. No picture is read here, no answer, no GPU.

moving    the marking geometry's ego step (tools/marking_geometry.py: how far the paint along a lane line moved toward
          the camera between two pictures, by the best match of the two brightness profiles), with the metres along a
          line taken from the camera state (tw_states.py constants): Z = A_side / (row - horizon row), with the state's
          constant of that line and one horizon row for every picture of the clip (the row tw_states.py gives the clip:
          its trip's; params horizon "fixed". With "tracked": each picture's own tracked crossing row and the constants
          measured with those). With trip_A_min: a line's constant is the trip's own (the median over the trip's
          clips that carry it) when at least that many clips carry it. Lines: those the dash gate accepted when the clip's
          run passed, both lines otherwise. A pair's value is the mean over its lines; the run's own filter then drops
          values far from their neighbours. A second's raw value is the median of its pairs (>= min_pairs).
          A clip whose own horizon lies more than hz_tol rows from the state's horizon gets no moving value (a wrong
          horizon scales every distance), and neither does a clip whose state has no constant.
smoothed  kind "line": the value at the second of a straight line through the raw values within +-h_s seconds (>= 3 of
          them, else their mean); kind "median": their median. A second without a raw value gets the smoothed value when
          raw values exist on both sides of it within gap_s seconds (fill; never beyond the first or last raw value).
standing  a second whose road-band image motion (key, at picture width flow_w) is below stand_thr, in a run of >=
          stand_run such seconds, is 0 km/h (replacing any value), when the road band is at least min_band_px rows high
          at that width; with a lower band no standing-still decision is made.
range     with --ranges: each value gets half the width of its 95 % range from a table learned on opened clips against
          their overlay speed (by standing / moving, dash gate passed / refused, and the value itself), as half_kmh, lo, hi.

usage: tw_speed.py --run DIR --states STATES.json --constants CONSTANTS.json --list TAGS.tsv [--list ...] --out DIR
                   [--params FILE] [--ranges FILE] [--workers N]
"""
import argparse, csv, json, math, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import marking_geometry as MG  # noqa: E402

SIDES = ("left", "right")
VERSION = "v13"
PARAMS = dict(min_pairs=3, hz_tol=16.0, horizon="fixed", trip_A_min=3, smooth=dict(kind="line", h_s=6, gap_s=3),
              stand=dict(key="p90", flow_w=320, thr=0.2, run=3, min_band_px=30))


def fixed(P):
    return P["horizon"] in ("fixed", "state")           # "state": the name in the first development files


def half_width(R, source, passed, v):
    """Half of the 95 % range of a value (table of tw_speed's --ranges file), or None without a table."""
    if not R or v is None:
        return None
    if source.startswith("standing"):
        return R["standing"]["half_kmh"]
    for b in R["marking"]["passed" if passed else "refused"]:
        if (b["lo"] is None or v >= b["lo"]) and (b["hi"] is None or v < b["hi"]):
            return b["half"] * (v if b["kind"] == "rel" else 1.0)
    return None


def pair_speeds(run, prof, A, use, hz=None):
    """marking_geometry.run's ego step on the stored line profiles, each line in the metres of its own constant. hz: the
    horizon row used for every picture (the camera state's); None = each picture's own tracked row."""
    p, dp = run["params"], run["dash_params"]
    fps, L = run["fps"], run["cycle_m"]
    zcap, dz, smax = dp["zcap_cycles"] * L, dp["dz_model"], dp["shift_max"] * L
    y_near, frame, win, vp, B = int(prof["y_near"]), prof["frame"], prof["win"], prof["vp"], prof["B"]
    tab = {(int(n), int(k), int(s)): (int(o), int(ln)) for n, k, s, o, ln in prof["table"]}

    def get(n, kind, s):
        e = tab.get((n, kind, s))
        if e is None:
            return None
        return y_near - np.arange(e[1], dtype=float), B[e[0]: e[0] + e[1]].astype(float)

    speeds = []
    for n in range(len(frame) - 1):
        m = n + 1
        dt = float(frame[m] - frame[n]) / fps
        rec = dict(frame_i=int(frame[n]), frame_j=int(frame[m]), t_s=float(frame[n] + frame[m]) / 2 / fps, kmh_raw=None, per_side={})
        if win[n] >= 0:
            kind_b = 1 if (m, 1, 0) in tab else 0
            for sd in use:
                if A.get(sd) is None:
                    continue
                s = SIDES.index(sd)
                ra, rb = get(n, 0, s), get(m, kind_b, s)
                if ra is None or rb is None:
                    continue
                y_h = float(vp[n]) if hz is None else float(hz)
                pa = MG.u_profile(ra[0], ra[1], y_h, A[sd], zcap, dz)
                pb = MG.u_profile(rb[0], rb[1], y_h, A[sd], zcap, dz)
                if pa is None or pb is None:
                    continue
                sh, c = MG.shift_fwd(pa[0], pa[1], pb[0], pb[1], smax, dz, dp["min_corr"])
                if sh is not None:
                    rec["per_side"][sd] = dict(kmh=MG._f(sh / dt * 3.6, 3), corr=MG._f(c, 3))
            got = [v["kmh"] for v in rec["per_side"].values()]
            if got:
                rec["kmh_raw"] = float(np.mean(got))
        speeds.append(rec)
    MG.speed_filter(speeds, p["speed_med_s"], p["speed_dev"])
    return speeds


def per_second(speeds, nsec, min_pairs):
    by = {}
    for s in speeds:
        if s["kmh"] is not None:
            b = int(math.floor(s["t_s"]))
            if 0 <= b < nsec:
                by.setdefault(b, []).append(float(s["kmh"]))
    return {b: (float(np.median(v)), len(v), float(np.std(v, ddof=1))) for b, v in by.items() if len(v) >= min_pairs}


def smooth(raw, nsec, sm):
    """raw: second -> value. Returns second -> (value, n raw seconds used, filled?)."""
    ks = np.array(sorted(raw))
    if not len(ks):
        return {}
    vs = np.array([raw[int(k)] for k in ks])
    out = {}
    for b in range(nsec):
        have = b in raw
        if not have:
            lo, hi = ks[ks < b], ks[ks > b]
            if not (len(lo) and len(hi) and b - lo[-1] <= sm["gap_s"] and hi[0] - b <= sm["gap_s"]):
                continue
        m = np.abs(ks - b) <= sm["h_s"]
        u, y = (ks[m] - b).astype(float), vs[m]
        if sm["kind"] == "median":
            v = float(np.median(y))
        elif len(y) >= 3 and np.ptp(u) > 0:
            v = float(np.linalg.lstsq(np.vstack([np.ones_like(u), u]).T, y, rcond=None)[0][0])
        else:
            v = float(np.mean(y))
        out[b] = (v, int(m.sum()), not have)
    return out


def standing(motion, st):
    """Seconds decided as standing still, or None when the road band is too low for a decision."""
    mw = (motion.get("widths") or {}).get(str(st["flow_w"]))
    if not mw or mw.get("no_band"):
        return None, None
    band = mw["band_rows_px"][1] - mw["band_rows_px"][0]
    if band < st["min_band_px"]:
        return None, band
    low = [x["second"] for x in mw["seconds"] if x.get(st["key"]) is not None and x[st["key"]] < st["thr"]]
    low_set, out = set(low), set()
    for b in low:
        if b - 1 in low_set:
            continue
        e = b
        while e + 1 in low_set:
            e += 1
        if e - b + 1 >= st["run"]:
            out.update(range(b, e + 1))
    return out, band


def one(job):
    tag, rdir, sid, state, const, odir, P, hz_clip, trip_A, R, pictures = job
    rp = Path(rdir) / f"{tag}_run.json"
    if not rp.exists():                      # not measured (no camera state, unknown picture size, too short): no value
        nsec = int(int(pictures or 0) / 25)
        out = dict(version=VERSION, params=P, info=dict(tag=tag, state=sid, status=None, moving="no second-pass output",
                                                        stand_decided=False),
                   seconds=[dict(second=b, kmh=None, source=None, kmh_raw=None, n_pairs=0) for b in range(nsec)])
        t = Path(odir) / f"{tag}_ego.tmp"
        t.write_text(json.dumps(out))
        t.rename(Path(odir) / f"{tag}_ego.json")
        return tag, f"no second-pass output | values 0/{nsec}"
    run = json.loads(rp.read_text())
    nsec = int(run["n_frames"] / run["fps"])
    info = dict(tag=tag, state=sid, status=run.get("status"), lines_used=run.get("lines_used"),
                horizon=(run.get("horizon") or {}).get("median"), state_horizon=None if state is None else state["horizon"])
    raw, sm_ = {}, {}
    A = {sd: ((const or {}).get(sd) or {}).get("A" if fixed(P) else "A_tracked") for sd in SIDES}
    A_src = {sd: "state" for sd in SIDES}
    if fixed(P) and P.get("trip_A_min"):
        for sd in SIDES:
            t = (trip_A or {}).get(sd)
            if t and t["clips"] >= P["trip_A_min"]:
                A[sd], A_src[sd] = t["A"], "trip"
    pp = Path(rdir) / f"{tag}_prof.npz"
    if state is None:
        info["moving"] = "no camera state"
    elif not any(A.values()):
        info["moving"] = "the state has no constant"
    elif info["horizon"] is None or not pp.exists():
        info["moving"] = "no lane lines tracked"
    elif abs(info["horizon"] - state["horizon"]) > P["hz_tol"]:
        info["moving"] = "horizon away from the state's"
    elif fixed(P) and not hz_clip:
        info["moving"] = "no horizon row for the clip"
    else:
        use = list(run.get("lines_used") or SIDES) if run.get("status") == "ok" else list(SIDES)
        hz = (hz_clip or {}).get("row") if fixed(P) else None
        sp = pair_speeds(run, np.load(pp), A, use, hz)
        info.update(horizon_used=hz, horizon_source=(hz_clip or {}).get("source") if hz is not None else "tracked")
        raw = per_second(sp, nsec, P["min_pairs"])
        sm_ = smooth({b: v[0] for b, v in raw.items()}, nsec, P["smooth"])
        info.update(moving="measured", lines=use, A={sd: A[sd] for sd in use}, A_source={sd: A_src[sd] for sd in use}, pairs=len(sp),
                    pairs_with_value=sum(1 for s in sp if s["kmh"] is not None))
    mp = Path(rdir) / f"{tag}_motion.json"
    still, band = standing(json.loads(mp.read_text()), P["stand"]) if mp.exists() else (None, None)
    info.update(stand_band_px=band, stand_decided=still is not None)
    secs = []
    for b in range(nsec):
        e = dict(second=b, kmh=None, source=None, kmh_raw=None, n_pairs=0)
        if b in raw:
            e.update(kmh_raw=round(raw[b][0], 3), n_pairs=raw[b][1], sd_pairs=round(raw[b][2], 3))
        if b in sm_:
            e.update(kmh=round(sm_[b][0], 3), source="marking (fill)" if sm_[b][2] else "marking", n_seconds=sm_[b][1])
        if still and b in still:
            e.update(kmh_before_standing=e["kmh"], kmh=0.0, source="standing (image motion)")
        hw = half_width(R, e["source"] or "", run.get("status") == "ok", e["kmh"])
        if hw is not None:
            e.update(half_kmh=round(hw, 2), lo=round(max(0.0, e["kmh"] - hw), 2), hi=round(e["kmh"] + hw, 2))
        secs.append(e)
    out = dict(version=VERSION, params=P, info=info, seconds=secs)
    t = Path(odir) / f"{tag}_ego.tmp"
    t.write_text(json.dumps(out))
    t.rename(Path(odir) / f"{tag}_ego.json")
    return tag, f"{info.get('moving')} | values {sum(1 for e in secs if e['kmh'] is not None)}/{nsec}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--constants", required=True)
    ap.add_argument("--list", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params")
    ap.add_argument("--ranges", help="table of the 95 %% range (learned on opened clips)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    P = json.loads(Path(a.params).read_text()) if a.params else PARAMS
    S, C = json.loads(Path(a.states).read_text()), json.loads(Path(a.constants).read_text())
    R = json.loads(Path(a.ranges).read_text()) if a.ranges else None
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = []
    for f in a.list:
        for r in csv.DictReader(open(f), delimiter="\t"):
            sid = (S["trips"].get(r["trip_id"]) or {}).get("state")
            jobs.append((r["tag"], a.run, sid, S["states"].get(sid), C["states"].get(sid), a.out, P,
                         (C.get("horizons") or {}).get(r["tag"]), (C.get("trips") or {}).get(r["trip_id"]), R, r.get("pictures")))
    with Pool(a.workers) as pool:
        for tag, msg in pool.imap_unordered(one, jobs, chunksize=4):
            if not a.quiet:
                print(tag, msg, flush=True)
    print("clips", len(jobs), flush=True)


if __name__ == "__main__":
    main()
