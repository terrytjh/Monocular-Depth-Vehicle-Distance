#!/usr/bin/env python3
"""Thirteenth version (registered in docs/DOD_V13_BLIND_PREREG.md): the camera states of the own dash-cam clips and the
marking-geometry constants of each state. Nothing here is fixed in advance for a camera: a state is found from the clips.

A camera state is one picture size together with one horizon row (the mounting): the horizon row fixes where the road is
in the picture, and the camera constant A (distance = A / (row - horizon row)) belongs to the mounting.

states    from the first pass (tw_measure.py horizon, <tag>_p1.json):
  1. evidence = the horizon rows of the clips whose dash gate passed in the first pass (dashes of the legal cycle along
     two lines that meet at that row).
  2. per picture size the evidence rows are sorted; rows chained with gaps <= GAP form a cluster; a cluster of >=
     MIN_STATE clips is a state and its horizon is the median of its rows. Evidence outside a state is dropped (a pass
     on lines that are not the lane's: among 58 passes at rows 574-587 of the development clips there are single ones at
     518, 614, 640 and 699).
  3. a trip with evidence clips in a state takes the state most of them are in; a trip without takes the state of the
     trip of the same picture size nearest in time that has one; a picture size without any state gives its trips no
     state (those clips are not measured).
constants from the second pass (<tag>_run.json and <tag>_prof.npz):
     horizon   the horizon row of each clip (clip_horizons below; default rule "trip": the camera keeps its pitch
               within a trip, and the row moves by several rows between days of one state).
     A         per accepted line of a clip whose dash gate passed: the dash cycles that the far end of the brightness
               profile cannot have cut (z_near + (FIT + duty) L <= the profile's far end; the rule of
               tools/v11/eg_patch.py), each with the picture rows of its two dash edges; A_line = L / median(1 /
               (row_far - horizon) - 1 / (row_near - horizon)) with the clip's horizon row, when the line has >=
               MIN_CYCLES such cycles. Per trip and side the median; the state's value of a side is the median of the
               trip medians within [1/1.25, 1.25] of the median of all trip medians (the rule of
               tools/v12/car_a_sides.py), when >= MIN_A clips carry it; a side without a value takes the value over
               both sides, when there is one.
     trips     per trip and side the median A of its clips and how many carry it (tw_speed.py uses the trip's own value
               when enough clips carry it: the trip's horizon row and its constant then come from the same pictures, and
               an error of the row is taken up by the constant).
     A_tracked the same per-side rule on the runs' own A (all cycles, each picture's own tracked crossing row); kept for
               the comparison.

Reads only the two passes' outputs (no pictures, no answer).
usage: tw_states.py states --p1 DIR [--p1 ...] --list TAGS.tsv [--list ...] --out STATES.json
       tw_states.py constants --states STATES.json --run DIR [--run ...] --list TAGS.tsv [--list ...] --out CONSTANTS.json
                              [--horizon trip|state|clip]
"""
import argparse, csv, json, statistics as st
from collections import defaultdict
from pathlib import Path

MIN_STATE, GAP, MIN_A = 3, 10.0, 3
FIT, MIN_CYCLES = 1.25, 10
KEEP, MIN_TRIP, MIN_DAY = 0.30, 3, 2
SIDES = ("left", "right")


def find(dirs, name):
    """The file in the first of the folders that holds it (the opened clips' outputs and a new batch's live apart)."""
    for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
        p = Path(d) / name
        if p.exists():
            return p
    return None


def read_lists(files):
    rows = []
    for f in files:
        rows += list(csv.DictReader(open(f), delimiter="\t"))
    return rows


def states(a):
    rows = read_lists(a.list)
    trips = defaultdict(lambda: dict(size=None, start=None, ok=[], clips=0))
    for r in rows:
        p = find(a.p1, f"{r['tag']}_p1.json")
        if p is None:
            continue
        j = json.loads(p.read_text())
        t = trips[r["trip_id"]]
        t["clips"] += 1
        t["size"] = tuple(j["source_size"])
        t["start"] = min(t["start"] or r["start"], r["start"])
        h = j.get("horizon") or {}
        if j.get("status") == "ok" and h.get("median") is not None:
            t["ok"].append(float(h["median"]))
    out_states, out_trips, dropped = {}, {}, []
    for size in sorted({t["size"] for t in trips.values()}):
        ev = sorted((hz, k) for k, t in trips.items() if t["size"] == size for hz in t["ok"])
        clusters = []
        for hz, k in ev:
            if clusters and hz - clusters[-1][-1][0] <= GAP:
                clusters[-1].append((hz, k))
            else:
                clusters.append([(hz, k)])
        of_trip = defaultdict(list)                 # trip -> the states its evidence clips are in
        for c in clusters:
            if len(c) < MIN_STATE:
                dropped += [round(hz, 2) for hz, _ in c]
                continue
            hzs = [hz for hz, _ in c]
            sid = f"{size[1]}p-{round(st.median(hzs))}"            # named by what it is: picture height and horizon row
            out_states[sid] = dict(id=sid, size=list(size), horizon=round(st.median(hzs), 2), evidence_clips=len(c),
                                   horizon_range=[round(min(hzs), 2), round(max(hzs), 2)], trips=sorted({k for _, k in c}))
            for _, k in c:
                of_trip[k].append(sid)
        for k, sids in of_trip.items():
            sid = max(sorted(set(sids)), key=sids.count)
            out_trips[k] = dict(state=sid, how="passed clips", evidence_clips=sids.count(sid), clips=trips[k]["clips"])
        for k, t in trips.items():
            if t["size"] != size or k in out_trips:
                continue
            near = [(abs(_seconds(t["start"]) - _seconds(trips[q]["start"])), trips[q]["start"], q) for q in of_trip]
            sid = out_trips[min(near)[2]]["state"] if near else None
            out_trips[k] = dict(state=sid, how="nearest trip" if sid else None, evidence_clips=0, clips=t["clips"])
    res = dict(rule=dict(MIN_STATE=MIN_STATE, GAP=GAP), states=out_states, trips=out_trips, evidence_outside_a_state=dropped)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for s in out_states.values():
        print(s["id"], "size", s["size"], "horizon", s["horizon"], "range", s["horizon_range"], "evidence clips", s["evidence_clips"],
              "trips with evidence", len(s["trips"]), "| trips assigned", sum(1 for t in out_trips.values() if t["state"] == s["id"]))
    print("evidence outside a state:", dropped, "| trips without a state:", sum(1 for t in out_trips.values() if t["state"] is None))


def _seconds(s):
    import datetime as dt
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()


def _robust(per_trip):
    med = {k: st.median(v) for k, v in per_trip.items() if v}
    if not med:
        return None, {}, 0
    m0 = st.median(med.values())
    kept = {k: v for k, v in med.items() if m0 / 1.25 <= v <= m0 * 1.25}
    n = sum(len(per_trip[k]) for k in kept)
    return (st.median(kept.values()) if kept else None), kept, n


def _side_value(per_trip, both):
    A, kept, n = _robust(per_trip)
    if n >= MIN_A:
        return dict(A=A, clips=n, trips=len(kept), source="own side")
    return dict(A=both, clips=n, trips=len(kept), source="both sides" if both else None)


def clip_horizons(S, rows, run_dir, rule):
    """The horizon row used for each clip. From the second pass every clip has its own tracked row (the median crossing
    row of its kept windows); a clip is "good" when it keeps >= KEEP of its windows.
      state  the median over the good clips of the clip's state
      trip   the median over the good clips of the clip's trip when there are >= MIN_TRIP; otherwise over the good clips
             of the same state recorded on the same day when there are >= MIN_DAY; otherwise the state's
      clip   the clip's own row when it is good; otherwise as "trip"
    """
    own, info = {}, {}
    for r in rows:
        sid = (S["trips"].get(r["trip_id"]) or {}).get("state")
        p = find(run_dir, f"{r['tag']}_run.json")
        if sid is None or p is None:
            continue
        j = json.loads(p.read_text())
        h = j.get("horizon") or {}
        good = h.get("median") is not None and h.get("kept", 0) >= KEEP * h.get("windows", 1)
        own[r["tag"]] = float(h["median"]) if good else None
        info[r["tag"]] = (sid, r["trip_id"], r["start"][:10], j)
    by_state, by_trip, by_day = defaultdict(list), defaultdict(list), defaultdict(list)
    for tag, (sid, trip, day, _) in info.items():
        if own[tag] is not None:
            by_state[sid].append(own[tag])
            by_trip[trip].append(own[tag])
            by_day[(sid, day)].append(own[tag])
    out = {}
    for tag, (sid, trip, day, _) in info.items():
        if not by_state[sid]:
            continue
        if rule == "clip" and own[tag] is not None:
            row, src = own[tag], "clip"
        elif rule != "state" and len(by_trip[trip]) >= MIN_TRIP:
            row, src = st.median(by_trip[trip]), "trip"
        elif rule != "state" and len(by_day[(sid, day)]) >= MIN_DAY:
            row, src = st.median(by_day[(sid, day)]), "day"
        else:
            row, src = st.median(by_state[sid]), "state"
        out[tag] = dict(row=round(row, 2), source=src)
    return out, info, {sid: round(st.median(v), 2) for sid, v in by_state.items() if v}


def constants(a):
    import numpy as np
    S = json.loads(Path(a.states).read_text())
    rows = read_lists(a.list)
    hz_of, info, hz_state = clip_horizons(S, rows, a.run, a.horizon)
    trk, fix, ncyc, npass = {}, {}, defaultdict(int), defaultdict(int)
    for sid in S["states"]:
        trk[sid] = dict(left=defaultdict(list), right=defaultdict(list), both=defaultdict(list))   # the runs' own A
        fix[sid] = dict(left=defaultdict(list), right=defaultdict(list), both=defaultdict(list))   # against the clip's horizon row
    for tag, (sid, trip, day, j) in info.items():
        if j.get("status") != "ok" or tag not in hz_of:
            continue
        npass[sid] += 1
        hz = hz_of[tag]["row"]
        L, duty, A0 = j["cycle_m"], j["duty"], j["A0"]
        zcap = j["dash_params"]["zcap_cycles"] * L
        pp = find(a.run, f"{tag}_prof.npz")
        vp = np.load(pp)["vp"] if pp is not None else None
        for sd in SIDES:
            x = (j.get("sides") or {}).get(sd) or {}
            if not (x.get("accepted") and x.get("A")):
                continue
            trk[sid][sd][trip].append(float(x["A"]))
            trk[sid]["both"][trip].append(float(x["A"]))
            if vp is None:
                continue
            u = []
            for c in j["cycles"]:
                if c["side"] != sd or c["z_near"] + (FIT + duty) * L > zcap:
                    continue
                ya, yb = vp[c["n"]] + A0 / c["z_near"], vp[c["n"]] + A0 / (c["z_near"] + c["period_m"])
                if yb - hz > 5:
                    u.append(1.0 / (yb - hz) - 1.0 / (ya - hz))
            if len(u) >= MIN_CYCLES:
                fix[sid][sd][trip].append(L / st.median(u))
                fix[sid]["both"][trip].append(L / st.median(u))
                ncyc[sid] += len(u)
    out = dict(rule=dict(MIN_A=MIN_A, band=[1 / 1.25, 1.25], FIT=FIT, MIN_CYCLES=MIN_CYCLES, KEEP=KEEP, MIN_TRIP=MIN_TRIP,
                         MIN_DAY=MIN_DAY, horizon=a.horizon), states={}, horizons=hz_of)
    out["trips"] = {}
    for sid in S["states"]:
        for sd in SIDES:
            for trip, v in fix[sid][sd].items():
                out["trips"].setdefault(trip, {})[sd] = dict(A=round(float(st.median(v)), 1), clips=len(v))
    for sid, s in S["states"].items():
        c = dict(horizon_first_pass=s["horizon"], horizon=hz_state.get(sid), passed_clips=npass[sid], cycles_used=ncyc[sid])
        for name, src, key in (("tracked", trk[sid], "A_tracked"), ("fixed", fix[sid], "A")):
            Ab, keptb, nb = _robust(src["both"])
            both = Ab if nb >= MIN_A else None
            for sd in SIDES:
                v = _side_value(src[sd], both)
                c.setdefault(sd, {})
                c[sd][key] = v["A"]
                c[sd][f"clips_{name}"], c[sd][f"source_{name}"] = v["clips"], v["source"]
        out["states"][sid] = c
        srcs = [h["source"] for t, h in hz_of.items() if info[t][0] == sid]
        print(sid, "horizon of the state", c["horizon"], "(first pass", str(c["horizon_first_pass"]) + ")", "passed", c["passed_clips"],
              "| A, cycles not cut: left", _r(c["left"]["A"]), f"({c['left']['clips_fixed']})",
              "right", _r(c["right"]["A"]), f"({c['right']['clips_fixed']})",
              "| runs' own A: left", _r(c["left"]["A_tracked"]), "right", _r(c["right"]["A_tracked"]),
              "| clip horizons from", {k: srcs.count(k) for k in sorted(set(srcs))})
    Path(a.out).write_text(json.dumps(out, indent=1))


def _r(x):
    return None if x is None else round(x, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("states")
    s.add_argument("--p1", action="append", required=True)
    s.add_argument("--list", action="append", required=True)
    s.add_argument("--out", required=True)
    c = sp.add_parser("constants")
    c.add_argument("--states", required=True)
    c.add_argument("--run", action="append", required=True)
    c.add_argument("--list", action="append", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--horizon", choices=("state", "trip", "clip"), default="trip")
    a = ap.parse_args()
    {"states": states, "constants": constants}[a.cmd](a)


if __name__ == "__main__":
    main()
