#!/usr/bin/env bash
# chain_ctl.sh -- start, pause, resume, stop and inspect the full chain.
#
#   bash scripts/chain_ctl.sh start [--from STAGE | --reset]
#   bash scripts/chain_ctl.sh pause      # freeze every process in place (SIGSTOP); nothing is lost
#   bash scripts/chain_ctl.sh resume     # SIGCONT
#   bash scripts/chain_ctl.sh stop       # graceful: exit after the current stage has written its checkpoint
#   bash scripts/chain_ctl.sh kill       # hard stop (SIGTERM to the group); `start` resumes from checkpoints
#   bash scripts/chain_ctl.sh status
#
# The chain runs in its own session and process group (macOS has no setsid, so
# python's os.setsid does it), under `caffeinate -i` so idle sleep does not
# suspend it. caffeinate does not stop a lid-closed sleep on battery. While the
# chain is paused the caffeinate assertion is still held, so the Mac stays awake.

set -uo pipefail
cd "$HOME/ML_Paper" || exit 1

STAGING="${CHAIN_STAGING:-results/staging}"
CHAIN_SCRIPT="${CHAIN_SCRIPT:-scripts/run_v3_full_chain.sh}"   # overridable for testing
PGID_FILE="$STAGING/chain.pgid"
STOP_FILE="$STAGING/STOP"
CURRENT_FILE="$STAGING/chain.current"
LOG="$STAGING/full_chain.log"
CKPT_DIR="$STAGING/checkpoints"
mkdir -p "$STAGING"

pgid() { [ -s "$PGID_FILE" ] && cat "$PGID_FILE"; }

alive() {      # a live process in the recorded group
    local g; g="$(pgid)" || return 1
    pgrep -g "$g" > /dev/null 2>&1
}

# running | paused | stopped
state() {
    alive || { echo stopped; return; }
    local g; g="$(pgid)"
    if ps -o stat= -g "$g" 2>/dev/null | grep -q '^T'; then echo paused; else echo running; fi
}

need_alive() { alive || { echo "no chain is running"; exit 1; }; }

case "${1:-}" in
  start)
    shift
    if alive; then echo "a chain is already running (pgid $(pgid), $(state)); use status"; exit 1; fi
    rm -f "$STOP_FILE" "$PGID_FILE"
    nohup python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
        caffeinate -i bash "$CHAIN_SCRIPT" "$@" >> "$LOG" 2>&1 &
    echo "$!" > "$PGID_FILE"          # the new session leader: its pid is the group id
    sleep 1
    if alive; then echo "started, pgid $(pgid), log $LOG"; else echo "failed to start; see $LOG"; exit 1; fi
    ;;
  pause)
    need_alive
    [ "$(state)" = paused ] && { echo "already paused"; exit 0; }
    kill -STOP -- "-$(pgid)" && echo "paused (SIGSTOP to group $(pgid))"
    ;;
  resume)
    need_alive
    kill -CONT -- "-$(pgid)" && echo "resumed"
    ;;
  stop)
    need_alive
    touch "$STOP_FILE"
    [ "$(state)" = paused ] && kill -CONT -- "-$(pgid)"
    echo "stop requested: the chain exits after the current stage writes its checkpoint"
    ;;
  kill)
    need_alive
    g="$(pgid)"
    kill -TERM -- "-$g"
    kill -CONT -- "-$g" 2>/dev/null       # a stopped process cannot act on TERM until continued
    echo "killed group $g; run 'start' to resume from the checkpoints"
    ;;
  status)
    st="$(state)"
    echo "state: $st"
    [ -e "$STOP_FILE" ] && echo "STOP file present: the chain will exit at the next stage boundary"
    [ "$st" != stopped ] && [ -s "$CURRENT_FILE" ] && echo "current stage: $(cat "$CURRENT_FILE")"
    echo "completed stages:"
    if ls "$CKPT_DIR"/*.done > /dev/null 2>&1; then
        for f in $(ls -tr "$CKPT_DIR"/*.done); do
            printf '  %-32s %s\n' "$(basename "$f" .done)" "$(sed -n 's/^done_at=//p' "$f")"
        done
    else
        echo "  (none)"
    fi
    echo "--- tail of $LOG"
    tail -8 "$LOG" 2>/dev/null
    ;;
  *)
    sed -n '2,12p' "$0"; exit 2 ;;
esac
