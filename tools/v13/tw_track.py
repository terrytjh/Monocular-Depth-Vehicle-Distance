#!/usr/bin/env python3
"""Thirteenth version (registered in docs/DOD_V13_BLIND_PREREG.md): lane-line tracking held to the camera state's horizon.

tools/marking_geometry.py picks, per window, the pair of line candidates nearest the picture centre, takes the clip's
median crossing row of those pairs as the clip's horizon, and re-picks the pairs that miss it. When most windows of a
clip lock on something else (a kerb, a shadow edge, the lines of the next lane) the clip's median is wrong and the right
pairs are the ones re-picked away. The camera's horizon row is known from its other clips (tw_states.py), so here the
row every pair is held against is the state's horizon, and nothing else changes:

  track_lines     the same candidates and the same first choice; the second choice re-picks a window whose pair does not
                  cross within vp_dev x height of the STATE horizon (or whose lane width is off the median width of the
                  windows that do), among its candidate pairs, by the same rule as the tool. When no window crosses
                  there at first, no lane width can be formed and the pairs are re-picked on the crossing row alone.
  keep_horizons   drops the windows whose crossing row is more than vp_dev x height from the STATE horizon; the smoothing
                  of the kept rows is unchanged. Each kept window keeps its own crossing row (pitch still moves it).

use(MG, hz) installs both in the marking_geometry module for one run and returns a function that puts the originals back.
"""
import numpy as np


def use(MG, hz):
    D = MG.D
    orig = (MG.track_lines, MG.keep_horizons)

    def track_lines(frames, idx, fps, band_bottom, dp, vp_dev, width_dev):
        g0 = MG._gray(frames[0])
        h, w = g0.shape
        y0, y1 = int(dp["det_top"] * h), int(band_bottom * h)
        k = max(9, int(round(dp["tophat_px"] * h / 1080)))
        ds = dp["det_ds"]
        T = D.tophat_stack(frames, idx, y0, y1, k, ds)
        step = idx[1] - idx[0] if len(idx) > 1 else 1
        win = max(4, int(round(dp["win_s"] * fps / step)))
        hop = max(1, int(round(dp["win_hop_s"] * fps / step)))
        windows = []
        for c in range(0, len(idx), hop):
            lo, hi = max(0, c - win // 2), min(len(idx), c + win // 2 + 1)
            cands = D.lines_in_window(T[lo:hi], y0, ds, w, dp)
            L, R = D.ego_pair(cands, w, y1)
            windows.append(dict(center=c, frame=idx[c], left=L, right=R, vp_row=MG._crossing(L, R, y0, y1, h),
                                n_cands=len(cands), cands=cands, pair="nearest"))
        del T
        x_at = lambda ln: ln["a"] * y1 + ln["b"]              # noqa: E731
        vmed = float(hz)
        good = [wd for wd in windows if wd["vp_row"] is not None and abs(wd["vp_row"] - vmed) <= vp_dev * h]
        wmed = float(np.median([x_at(wd["right"]) - x_at(wd["left"]) for wd in good])) if good else None
        for wd in windows:
            ok = (wd["vp_row"] is not None and abs(wd["vp_row"] - vmed) <= vp_dev * h and wmed
                  and abs(x_at(wd["right"]) - x_at(wd["left"]) - wmed) <= width_dev * wmed)
            if ok:
                continue
            best = None
            for Lc in wd["cands"]:
                for Rc in wd["cands"]:
                    xl, xr = x_at(Lc), x_at(Rc)
                    if not xl < w / 2 <= xr:
                        continue
                    yv = MG._crossing(Lc, Rc, y0, y1, h)
                    if yv is None or abs(yv - vmed) > vp_dev * h or (wmed and abs(xr - xl - wmed) > width_dev * wmed):
                        continue
                    key = min(Lc["score"], Rc["score"])
                    if best is None or key > best[0]:
                        best = (key, Lc, Rc, yv)
            if best is not None:
                wd.update(left=best[1], right=best[2], vp_row=best[3], pair="reselected")
            else:
                wd["pair"] = "none"
                if wd["vp_row"] is not None:
                    wd["vp_row_rejected"], wd["vp_row"] = wd["vp_row"], None
        for wd in windows:
            wd.pop("cands")
        return dict(windows=windows, height=h, width=w, det_rows=[y0, y1], tophat_px=k, idx=list(idx))

    def keep_horizons(track, vp_dev, smooth):
        vps = [wd["vp_row"] for wd in track["windows"] if wd["vp_row"] is not None]
        if not vps:
            return None
        vmed = float(np.median(vps))
        for wd in track["windows"]:
            if wd["vp_row"] is not None and abs(wd["vp_row"] - hz) > vp_dev * track["height"]:
                wd["vp_row_rejected"] = wd["vp_row"]
                wd["vp_row"] = None
        kept = [wd for wd in track["windows"] if wd["vp_row"] is not None]
        if smooth and len(kept) > 1:
            hop = min(b["center"] - a["center"] for a, b in zip(track["windows"][:-1], track["windows"][1:]))
            c = np.array([wd["center"] for wd in kept])
            v = np.array([wd["vp_row"] for wd in kept])
            for wd in kept:
                wd["vp_raw"] = wd["vp_row"]
                wd["vp_row"] = float(np.median(v[np.abs(c - wd["center"]) <= smooth * hop]))
        return vmed

    MG.track_lines, MG.keep_horizons = track_lines, keep_horizons

    def restore():
        MG.track_lines, MG.keep_horizons = orig

    return restore
