#!/usr/bin/env bash
# Third blind test of the own dash-cam clips, after the seal (docs/DOD_V13_BLIND_PREREG.md, section 5, step 6): the overlay
# speed of the blind clips is read only after tools/v12/dod_seal_check.py has confirmed the digest on origin/main, the
# private seal it pins and every sealed file; then the registered numbers and expectations.
set -u
REPO=/home/terry/Monocular-Depth-Vehicle-Distance
TW=/mnt/d/depth_work/tw_own
RUN=${RUN:-$TW/blind3_v13}
TAGS=$TW/lists/tags_blind3.tsv
P=/home/terry/venvs/depthbench/bin/python
[ -f "$HOME/miniconda3/lib/libstdc++.so.6" ] && export LD_PRELOAD=$HOME/miniconda3/lib/libstdc++.so.6
cd $REPO
LOG=$RUN/logs/after_seal.log
log () { echo "=== $* $(date '+%F %T')" | tee -a "$LOG"; }
stop () { log "$*: stopping"; exit 1; }
[ -e "$RUN/BLIND_SEALED" ] || stop "not sealed"
git diff --quiet HEAD -- tools/v13 tools/dod_osd.py tools/v12/dod_seal_check.py || stop "the scoring tools differ from HEAD"
DG=docs/seals/dod_blind3_v13_seal.json; PV=$RUN/seals/private/v13.json; PD=$RUN/ego
$P -B tools/v12/dod_seal_check.py check --tags $TAGS --seal $DG --seal-private $PV --pred-dir $PD >> "$LOG" 2>&1 || stop "seal check"
log "seal confirmed; reading the overlay of the blind clips"
if [ ! -e "$TW/osd_blind3/.ALL_DONE_rc0" ]; then
  nice -n 10 $P -B tools/dod_osd.py --set blind3 read --all --tags $TAGS --templates $TW/osd_templates/v1 --out $TW/osd_blind3 \
     --frames-csv --seal $DG --seal-private $PV --pred-dir $PD >> "$RUN/logs/osd_read.log" 2>&1 || stop "dod_osd.py read"
  touch "$TW/osd_blind3/.ALL_DONE_rc0"
fi
$P -B tools/v13/tw_score.py --ego "$RUN/ego" --osd $TW/osd_blind3 --list $TAGS --out "$RUN/score_blind3.json" --boot \
   --expect tools/v13/tw_expect.json --label "third blind test of the own dash-cam clips (every clip of 2026-10-04, 10-05 and 10-09 .. 10-15)" \
   | tee -a "$LOG"
log "scored: $RUN/score_blind3.json"
