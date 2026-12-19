#!/usr/bin/env bash
# Third blind test of the own dash-cam clips, predictions (docs/DOD_V13_BLIND_PREREG.md, section 5, steps 3-4): first pass of
# the new clips -> camera states over the opened and the new clips -> second pass -> horizon rows and constants -> speed
# per second -> private seal and its public digest. CPU only. Reads the pictures above row 906 and nothing else of a clip:
# no overlay value, no answer; no frame is kept.
# Before: tools/v13/tw_blind.py copy and tags (copy refuses unless the registration is on GitHub).
# Start:  setsid nohup bash tools/v13/tw_blind_run.sh > /dev/null 2>&1 &     (PID = process group, in RUN/PID_blind_run)
# Stop:   kill -- -$(cat RUN/PID_blind_run)     Resume: the same command (every step skips finished work).
set -u
REPO=/home/terry/Monocular-Depth-Vehicle-Distance
TW=/mnt/d/depth_work/tw_own
RUN=${RUN:-$TW/blind3_v13}
DEV=$TW/v13dev_20261202/v13            # the opened clips' two passes (pinned by opened_outputs_pin.json)
L=$TW/lists
TAGS=$L/tags_blind3.tsv
OPENED="dev blind1 blind2"
PREREG=docs/DOD_V13_BLIND_PREREG.md
W=${WORKERS:-11}
TMP=/dev/shm/tw_blind3
P=/home/terry/venvs/depthbench/bin/python
[ -f "$HOME/miniconda3/lib/libstdc++.so.6" ] && export LD_PRELOAD=$HOME/miniconda3/lib/libstdc++.so.6
mkdir -p "$RUN/logs" "$RUN/lists"; LOG=$RUN/logs/blind_run.log
echo $$ > "$RUN/PID_blind_run"
log () { echo "=== $* $(date '+%F %T')" >> "$LOG"; }
stop () { log "$*: stopping"; exit 1; }
cd $REPO
ALL=""; for s in $OPENED; do ALL="$ALL --list $L/tags_$s.tsv"; done; ALL="$ALL --list $TAGS"
# ---- 0. checks
git diff --quiet HEAD -- tools/v13 tools/v12/dod_blind_prepare.py tools/v12/dod_seal_check.py tools/dod_osd.py tools/seal_predictions.py \
   tools/marking_geometry.py tools/depth_dash_scale.py $PREREG || stop "the blind-test tools or the registration differ from HEAD"
[ -z "$(git ls-files --others --exclude-standard tools/v13)" ] || stop "an untracked file in tools/v13"
git fetch -q origin main || stop "git fetch failed"
git merge-base --is-ancestor "$(git log -1 --format=%H -- $PREREG tools/v13)" origin/main || stop "the registration or its tools are not on origin/main"
for f in blind3_files.txt blind3_sha256.txt tags_blind3.tsv; do [ -s "$L/$f" ] || stop "no lists/$f (tw_blind.py copy / tags first)"; done
$P -B tools/v13/tw_blind.py manifest >> "$LOG" 2>&1 || stop "a private file differs from the registered sha256"
$P -B tools/v13/tw_blind.py pinned --seal $DEV/opened_outputs_pin.json $DEV/p1 $DEV/run_state >> "$LOG" 2>&1 || stop "the opened clips' outputs differ from the pin"
ls $TW/osd_blind3/* > /dev/null 2>&1 && stop "an overlay output of the blind clips exists"
log "start (pid $$) HEAD $(git rev-parse --short HEAD), $(($(wc -l < $TAGS) - 1)) clips"
measure () {   # pass, list, raw folder, out folder, extra arguments; twice, so that a clip stopped by a passing fault is tried again
  local pass=$1 list=$2 raw=$3 out=$4; shift 4
  for i in 1 2; do
    nice -n 10 $P -B tools/v13/tw_measure.py $pass --list "$list" --raw "$raw" --out "$out" --tmp $TMP --workers $W "$@" \
       >> "$RUN/logs/$pass.log" 2>&1 || stop "tw_measure.py $pass ($list)"
  done
}
# ---- 1. first pass of the new clips
if [ ! -e "$RUN/done_p1" ]; then
  measure horizon $TAGS $TW/raw_blind3 "$RUN/p1"
  touch "$RUN/done_p1"; log "first pass: $(ls "$RUN/p1" | grep -c '_p1.json$') clips have an output"
fi
# ---- 2. camera states from every clip, opened and new
if [ ! -s "$RUN/states.json" ]; then
  $P -B tools/v13/tw_states.py states --p1 "$RUN/p1" --p1 $DEV/p1 $ALL --out "$RUN/states.json" >> "$LOG" 2>&1 || stop "states"
fi
# ---- 3. second pass: the new clips; and the opened clips whose state's horizon row is no longer the one they were measured with
if [ ! -e "$RUN/done_run" ]; then
  $P -B tools/v13/tw_blind.py again --states "$RUN/states.json" --run $DEV/run_state --out "$RUN/lists" \
     $(for s in $OPENED; do echo $L/tags_$s.tsv; done) >> "$LOG" 2>&1 || stop "list of the opened clips to measure again"
  for s in $OPENED; do
    measure measure "$RUN/lists/again_$s.tsv" $TW/raw_$s "$RUN/run" --states "$RUN/states.json" --track state
  done
  measure measure $TAGS $TW/raw_blind3 "$RUN/run" --states "$RUN/states.json" --track state
  touch "$RUN/done_run"; log "second pass: $(ls "$RUN/run" | grep -c '_run.json$') clips have an output (opened clips made again included)"
fi
# ---- 4. horizon row per clip and constants (the new batch's second pass first, then the opened clips' as stored)
if [ ! -s "$RUN/constants.json" ]; then
  $P -B tools/v13/tw_states.py constants --states "$RUN/states.json" --run "$RUN/run" --run $DEV/run_state $ALL \
     --out "$RUN/constants.json" --horizon trip >> "$LOG" 2>&1 || stop "constants"
fi
# ---- 5. speed per second of the new clips, with the registered parameters and range table
if [ ! -e "$RUN/done_ego" ]; then
  nice -n 10 $P -B tools/v13/tw_speed.py --run "$RUN/run" --states "$RUN/states.json" --constants "$RUN/constants.json" --list $TAGS \
     --out "$RUN/ego" --params tools/v13/tw_params.json --ranges tools/v13/tw_ranges.json --workers 8 >> "$RUN/logs/speed.log" 2>&1 || stop "tw_speed.py"
  touch "$RUN/done_ego"
fi
miss=0; : > "$RUN/not_measured.txt"
for t in $(awk -F'\t' 'NR>1{print $2}' $TAGS); do
  [ -s "$RUN/ego/${t}_ego.json" ] || { echo "missing $RUN/ego/${t}_ego.json" >> "$LOG"; miss=1; }
  [ -s "$RUN/run/${t}_run.json" ] || echo "$t" >> "$RUN/not_measured.txt"
done
[ $miss = 0 ] || stop "outputs incomplete"
log "speed files for every clip; clips without a second pass (no value): $(grep -c . "$RUN/not_measured.txt")"
# ---- 6. private seal and public digest (no overlay output may exist)
if [ ! -e "$RUN/BLIND_SEALED" ]; then
  mkdir -p "$RUN/seals/private" "$RUN/seals/public"
  $P tools/seal_predictions.py --files "$RUN/ego/*_ego.json" --also "$RUN/states.json" "$RUN/constants.json" "$RUN/p1/*_p1.json" \
     "$RUN/run/*_run.json" "$RUN/run/*_prof.npz" "$RUN/run/*_motion.json" "$RUN/lists/again_*.tsv" "$RUN/not_measured.txt" $TAGS \
     $L/blind3_sha256.txt tools/v13/tw_params.json tools/v13/tw_ranges.json --absent "$TW/osd_blind3/*" \
     --out "$RUN/seals/private/v13.json" >> "$RUN/logs/seal.log" 2>&1 || stop "seal"
  $P -B tools/v12/dod_seal_check.py digest --seal "$RUN/seals/private/v13.json" \
     --what "third blind test of the own dash-cam clips, thirteenth version, per-second ego speed" \
     --out "$RUN/seals/public/dod_blind3_v13_seal.json" >> "$LOG" 2>&1 || stop "digest"
  touch "$RUN/BLIND_SEALED"; log "sealed: digest in $RUN/seals/public (to be committed to docs/seals and pushed before any overlay read)"
fi
log "end"
