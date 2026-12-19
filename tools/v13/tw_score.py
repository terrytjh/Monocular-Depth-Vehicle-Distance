#!/usr/bin/env python3
"""Thirteenth version: the per-second ego speed of own dash-cam clips against the speed the camera burns into its
pictures. A SCORING tool: it reads the overlay reader's output (tools/dod_osd.py), which no prediction program may read.
The overlay speed is a reference, not ground truth: what is reported is the difference (method minus overlay).

Per second, no time shift: a second of a clip is scored when the overlay reader gives it a valid speed r; the method's
value v is the second's `kmh` of <tag>_ego.json (tw_speed.py), or none.

classes   by the overlay speed: "60+" (r >= 60 km/h), "30-60", "5-30", "0" (r < 0.5).
numbers   per class: seconds, seconds with a value and their share; of the differences v - r: mean absolute, median
          absolute, mean (bias), 95th percentile of the absolute; how many of the values are standing-still calls; the
          share of the values whose 95 % range holds r. A standing-still call (0 km/h) counts as a value in every class.
groups    all clips; clips whose value uses a constant of their own trip ("own": info.A_source has "trip") and clips
          that only have the state's constants ("state"); clips whose dash gate passed / was refused; clips for which the
          standing decision is made ("decided": the road band is high enough, info.stand_decided) and the others
          ("undecided"); clips by the picture size of their camera state ("1080p", "1440p").
standing  seconds with r < 0.5 called standing; calls with r >= 5 and r >= 10 km/h, and the clips they are on.
interval  --boot: clip-level bootstrap of the "60+" class (2,000 resamples, seed 20261016): 95 % interval of the share
          with a value and of the mean absolute difference.
expect    --expect FILE: the registered expectations (a JSON list of {id, text, group, class, key, op, value,
          min_seconds}); each is evaluated when its seconds reach min_seconds, else reported as not evaluable.

usage: tw_score.py --ego DIR --osd DIR --list TAGS.tsv --out SCORE.json [--label TEXT] [--boot] [--expect FILE]
"""
import argparse, csv, json
from pathlib import Path

import numpy as np

CLASSES = (("60+", 60.0, 1e9), ("30-60", 30.0, 60.0), ("5-30", 5.0, 30.0), ("0", -1.0, 0.5))
SEED, NBOOT = 20261016, 2000


def overlay(osd, tag):
    out = {}
    f = Path(osd) / f"{tag}_osd_seconds.csv"
    if f.exists():
        for x in csv.DictReader(open(f)):
            if x["valid"] == "1" and x["kmh"] != "":
                out[int(x["second"])] = float(x["kmh"])
    return out


def load(ego, osd, lists):
    rows, clips = [], dict(listed=0, with_ego=0, with_overlay=0)
    for lf in lists:
        for r in csv.DictReader(open(lf), delimiter="\t"):
            clips["listed"] += 1
            p = Path(ego) / f"{r['tag']}_ego.json"
            if not p.exists():
                continue
            clips["with_ego"] += 1
            j = json.loads(p.read_text())
            info = j["info"]
            ref = overlay(osd, r["tag"])
            clips["with_overlay"] += bool(ref)
            own = "trip" in (info.get("A_source") or {}).values()
            for e in j["seconds"]:
                if e["second"] in ref:
                    rows.append(dict(tag=r["tag"], trip=r["trip_id"], second=e["second"], r=ref[e["second"]], v=e["kmh"],
                                     src=e.get("source") or "", half=e.get("half_kmh"), passed=info.get("status") == "ok",
                                     const="own" if own else "state", state=info.get("state"), moving=info.get("moving"),
                                     decided=bool(info.get("stand_decided")), size=str(info.get("state") or "").split("-")[0]))
    return rows, clips


def stat(rows):
    n = len(rows)
    w = [x for x in rows if x["v"] is not None]
    o = dict(seconds=n, with_value=len(w), share=round(len(w) / n, 4) if n else None, clips=len({x["tag"] for x in rows}))
    if w:
        d = np.array([x["v"] - x["r"] for x in w])
        r = np.array([x["r"] for x in w])
        o.update(mae=round(float(np.abs(d).mean()), 2), med_abs=round(float(np.median(np.abs(d))), 2),
                 bias=round(float(d.mean()), 2), p95_abs=round(float(np.percentile(np.abs(d), 95)), 2),
                 bias_rel=round(float(d.sum() / r.sum()), 4) if r.sum() > 0 else None,
                 standing_calls=sum(1 for x in w if x["src"].startswith("standing")),
                 standing_share=round(sum(1 for x in w if x["src"].startswith("standing")) / n, 4))
        h = [x for x in w if x["half"] is not None]
        if h:
            o.update(range_n=len(h), range_cover=round(sum(1 for x in h if abs(x["v"] - x["r"]) <= x["half"]) / len(h), 4))
    return o


def in_class(rows, name):
    lo, hi = [(a, b) for n, a, b in CLASSES if n == name][0]
    return [x for x in rows if lo <= x["r"] < hi]


def boot(rows):
    """Clip-level bootstrap of one class: 95 % interval of the share with a value and of the mean absolute difference."""
    by = {}
    for x in rows:
        by.setdefault(x["tag"], []).append(x)
    tags = sorted(by)
    if len(tags) < 5:
        return None
    n = np.array([len(by[t]) for t in tags], float)
    k = np.array([sum(1 for x in by[t] if x["v"] is not None) for t in tags], float)
    s = np.array([sum(abs(x["v"] - x["r"]) for x in by[t] if x["v"] is not None) for t in tags], float)
    rng = np.random.default_rng(SEED)
    sh, mae = [], []
    for _ in range(NBOOT):
        i = rng.integers(0, len(tags), len(tags))
        sh.append(k[i].sum() / n[i].sum())
        if k[i].sum() > 0:
            mae.append(s[i].sum() / k[i].sum())
    q = lambda v: [round(float(a), 4) for a in np.percentile(v, [2.5, 97.5])] if len(v) else None   # noqa: E731
    return dict(clips=len(tags), share=q(sh), mae=q(mae))


def groups(rows):
    g = dict(all=rows, own=[x for x in rows if x["const"] == "own"], state=[x for x in rows if x["const"] == "state"],
             passed=[x for x in rows if x["passed"]], refused=[x for x in rows if not x["passed"]],
             decided=[x for x in rows if x["decided"]], undecided=[x for x in rows if not x["decided"]])
    for size in ("1080p", "1440p"):
        g[size] = [x for x in rows if x["size"] == size]
    return g


def score(rows, with_boot):
    res = {}
    for gname, g in groups(rows).items():
        res[gname] = {c: stat(in_class(g, c)) for c, _, _ in CLASSES}
        res[gname]["30+"] = stat([x for x in g if x["r"] >= 30.0])
        w = [x for x in g if x["v"] is not None]
        res[gname]["any"] = stat(g)
        z = in_class(g, "0")
        st = [x for x in w if x["src"].startswith("standing")]
        res[gname]["standing"] = dict(zero_seconds=len(z), zero_called=sum(1 for x in z if x["src"].startswith("standing")),
                                      calls=len(st), calls_r5=sum(1 for x in st if x["r"] >= 5), calls_r10=sum(1 for x in st if x["r"] >= 10),
                                      clips_r5=len({x["tag"] for x in st if x["r"] >= 5}),
                                      zero_called_share=round(sum(1 for x in z if x["src"].startswith("standing")) / len(z), 4) if z else None,
                                      calls_r5_share=round(sum(1 for x in st if x["r"] >= 5) / len(st), 4) if st else None)
    if with_boot:
        res["all"]["60+"]["bootstrap"] = boot(in_class(rows, "60+"))
    return res


def fmt(o):
    if not o["seconds"]:
        return "no seconds"
    s = f"{o['with_value']:5d}/{o['seconds']:5d} ({o['share']:6.1%})"
    if o["with_value"]:
        s += (f"  mean abs {o['mae']:5.2f}  median {o['med_abs']:5.2f}  bias {o['bias']:+6.2f}  p95 {o['p95_abs']:6.2f}"
              f"  standing calls {o['standing_calls']}")
        if "range_cover" in o:
            s += f"  range holds {o['range_cover']:.1%}"
    return s


def expectations(res, items):
    out = []
    for e in items:
        o = res.get(e["group"], {}).get(e["class"], {})
        n = o.get(e.get("count", "seconds"), 0) or 0
        v = o.get(e["key"])
        if n < e.get("min_seconds", 0) or v is None:
            verdict = "not evaluable"
        elif e["op"] == "between":
            verdict = "met" if e["value"][0] <= v <= e["value"][1] else "not met"
        else:
            verdict = "met" if (v >= e["value"] if e["op"] == ">=" else v <= e["value"]) else "not met"
        out.append(dict(id=e["id"], text=e["text"], value=v, seconds=n, verdict=verdict))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ego", required=True)
    ap.add_argument("--osd", required=True)
    ap.add_argument("--list", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--boot", action="store_true")
    ap.add_argument("--expect")
    a = ap.parse_args()
    rows, clips = load(a.ego, a.osd, a.list)
    res = score(rows, a.boot)
    out = dict(label=a.label, clips=clips, scored_seconds=len(rows), scores=res)
    print(f"== {a.label or a.ego}: clips listed {clips['listed']}, with a prediction file {clips['with_ego']}, with overlay seconds "
          f"{clips['with_overlay']}; scored seconds {len(rows)}")
    for gname in ("all", "own", "state", "passed", "refused", "decided", "undecided", "1080p", "1440p"):
        g = res[gname]
        if not g["any"]["seconds"]:
            continue
        print(f"-- {gname}")
        for c in ("60+", "30-60", "5-30", "0", "30+", "any"):
            print(f"   {c:>5}: {fmt(g[c])}")
        s = g["standing"]
        print(f"   standing: overlay-0 seconds {s['zero_seconds']}, called {s['zero_called']}; calls {s['calls']}, of them at overlay >= 5 km/h "
              f"{s['calls_r5']} (on {s['clips_r5']} clips), >= 10 km/h {s['calls_r10']}")
    b = res["all"]["60+"].get("bootstrap")
    if b:
        print(f"   60+ (all), clip bootstrap over {b['clips']} clips: share with a value {b['share']}, mean abs {b['mae']}")
    if a.expect:
        out["expectations"] = expectations(res, json.loads(Path(a.expect).read_text()))
        print("-- registered expectations")
        for e in out["expectations"]:
            print(f"   {e['id']:>2} {e['verdict']:14s} value {e['value']}  seconds {e['seconds']}  | {e['text']}")
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
