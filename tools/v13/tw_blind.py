#!/usr/bin/env python3
"""Third blind test of the own dash-cam clips (docs/DOD_V13_BLIND_PREREG.md): the choice of clips, the copy from the
external drive, the tag table and the pin of the opened clips' outputs. Private outputs only; nothing here reads a
picture or the overlay. The trip rule, the copy and the tag table are those of tools/v12/dod_blind_prepare.py (copy
refuses unless the registration is committed as it is and on origin/main, and the private files of the manifest equal
their registered sha256).

  select    names only (the front-camera name list made 2026-10-25, name + bytes; no file is opened), no random draw:
            every file recorded on 2026-10-04, 10-05 and 2026-10-09 .. 10-15, that is every trip of those days whole.
            The days 10-07 and 10-08 hold the two trips opened in the second blind test and are left out; the files from
            10-16 on stay held out. Writes lists/blind3_files.txt and lists/blind3_draw.json.
  copy      --src DIR: the chosen files into raw_blind3, lists/blind3_sha256.txt.
  tags      container timing of the copies without decoding -> lists/tags_blind3.tsv. A copy without picture timing
            (not a readable video) is left out of the table and named in lists/blind3_no_timing.txt.
  manifest  the private files of tools/v13/tw_blind_manifest.json against their registered sha256.
  pin       --out SEAL.json DIR [DIR ...]: sha256 of every <tag>_p1.json, <tag>_run.json and <tag>_prof.npz of the folders
            (the opened clips' outputs that the states and constants are computed from, together with the new clips').
  pinned    --seal SEAL.json DIR [DIR ...]: the same files against the pin; exit 1 on any difference.
  again     --states STATES.json --run DEV_RUN --out DIR TAGS.tsv [TAGS.tsv ...]: the opened clips whose second pass has
            to be made again under the states found with the new clips: a clip is kept as it is when its stored second
            pass was made with the horizon row its trip's state has now (the second pass depends on the state through
            that row only); every other clip that has a state goes to DIR/again_<set>.tsv.
usage: tw_blind.py select | copy --src /mnt/e/front_norm | tags | manifest | pin --out F DIR... | pinned --seal F DIR...
       tw_blind.py again --states STATES.json --run DEV_RUN --out DIR TAGS.tsv [TAGS.tsv ...]
"""
import csv, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v12"))
import dod_blind_prepare as P  # noqa: E402

SET = "blind3"
P.SETS[SET] = dict(days=("2026_10_04", "2026_10_05") + tuple(f"2026_10_{d:02d}" for d in range(9, 16)),
                   prereg="docs/DOD_V13_BLIND_PREREG.md", manifest="tools/v13/tw_blind_manifest.json", label="K")
PIN_SUFFIX = ("_p1.json", "_run.json", "_prof.npz")


def cmd_select(a):
    pool, trips, trip_of = P.pool_and_trips()
    per = {i: len(t) for i, t in enumerate(trips)}
    P.write_choice(list(pool), pool, trips, per, __doc__.split("  select ")[1].split("  copy ")[0].strip(), a.force)


def cmd_tags(a):
    pool, trips, trip_of = P.pool_and_trips()
    n_want = json.loads((P.LISTS / f"{SET}_draw.json").read_text())["n"]
    names = [l.split("\t")[0] for l in (P.LISTS / f"{SET}_sha256.txt").read_text().splitlines() if l.strip().endswith("same")]
    if len(names) != n_want:
        sys.exit(f"{len(names)} verified copies, not {n_want}")
    rows, none = [], []
    for n in sorted(names, key=lambda x: (P.start(x), x)):
        m = P.NAME_RE.match(n)
        t = trip_of[n]
        tid = P.start(trips[t][0]).strftime("%Y-%m-%d--%H-%M-%S")
        tm = P.timing(P.RAW / n)
        if tm is None:
            none.append(n)
            continue
        rows.append([n, f"dod_{tid}_{m.group(4)}{m.group(5)}{m.group(6)}-{m.group(7)}", f"{P.CFG['label']}{t + 1:02d}", tid,
                     P.start(n).strftime("%Y-%m-%d %H:%M:%S"), f"{tm['duration']:.2f}", tm["pictures"]])
    if len({r[1] for r in rows}) != len(rows):
        sys.exit("duplicate tags")
    (P.LISTS / f"{SET}_no_timing.txt").write_text("".join(n + "\n" for n in none))
    out = P.LISTS / f"tags_{SET}.tsv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["file", "tag", "trip_label", "trip_id", "start", "duration_s", "pictures"])
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} clips, {len({r[2] for r in rows})} trips, pictures {min(r[6] for r in rows)}-{max(r[6] for r in rows)};"
          f" without picture timing {len(none)}")


def cmd_again(argv):
    opt = dict(zip(argv[0:6:2], argv[1:6:2]))
    if set(opt) != {"--states", "--run", "--out"} or len(argv) < 7:
        sys.exit(__doc__)
    S = json.loads(Path(opt["--states"]).read_text())
    out = Path(opt["--out"])
    out.mkdir(parents=True, exist_ok=True)
    for lf in argv[6:]:
        rows = list(csv.DictReader(open(lf), delimiter="\t"))
        again, same, none = [], 0, 0
        for r in rows:
            sid = (S["trips"].get(r["trip_id"]) or {}).get("state")
            if sid is None:
                none += 1
                continue
            p = Path(opt["--run"]) / f"{r['tag']}_run.json"
            v = json.loads(p.read_text()).get("v13") if p.exists() else None
            if v and v.get("track") == "state" and v.get("state_horizon") == S["states"][sid]["horizon"]:
                same += 1
            else:
                again.append(r)
        name = "again_" + Path(lf).name.replace("tags_", "")
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(again)
        print(f"{name}: {len(rows)} clips, second pass kept {same}, to be made again {len(again)}, without a state {none}")


def pin_table(dirs):
    out = {}
    for d in dirs:
        for p in sorted(Path(d).iterdir()):
            if p.name.endswith(PIN_SUFFIX):
                if p.name in out:
                    sys.exit(f"{p.name} is in two folders")
                out[p.name] = P.sha256_file(p)
    return out


def main():
    argv = sys.argv[1:]
    if argv and argv[0] in ("pin", "pinned"):
        if len(argv) < 4 or argv[1] not in ("--out", "--seal"):
            sys.exit(__doc__)
        f, dirs = Path(argv[2]), argv[3:]
        table = pin_table(dirs)
        if argv[0] == "pin":
            f.write_text(json.dumps(dict(files=table), indent=0))
            print(f"pinned {len(table)} files; sha256 of {f.name}: {P.sha256_file(f)}")
            return
        want = json.loads(f.read_text())["files"]
        bad = sorted(k for k in set(want) | set(table) if want.get(k) != table.get(k))
        print(f"{len(table)} files, {len(bad)} differ from the pin")
        sys.exit(1 if bad else 0)
    if argv and argv[0] == "again":
        return cmd_again(argv[1:])
    P.cmd_select, P.cmd_tags = cmd_select, cmd_tags
    sys.argv = [sys.argv[0], "--set", SET] + argv
    P.main()


if __name__ == "__main__":
    main()
