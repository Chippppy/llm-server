#!/usr/bin/env bash
# Calibrate the VRAM estimator: measure inkling's real GPU footprint at two
# context sizes. Chain: stop qwen-unc -> run inkling@32K (measure) ->
# run inkling@64K (measure, fall back to 48K) -> restore ctx 32K ->
# restart qwen-unc.
set -u -o pipefail

# Private (0700) work dir instead of predictable world-writable /tmp paths.
umask 077
WORK="${XDG_STATE_HOME:-$HOME/.local/state}/llm-server-indicator/calibrate"
mkdir -p -- "$WORK" && chmod 700 -- "$WORK" || { echo "cannot create $WORK" >&2; exit 1; }
RESULT="$WORK/result.txt"
DONE="$WORK/done"
QWEN_RESTARTED=0
rm -f -- "$DONE" "$WORK"/calib-*
: > "$RESULT"
echo "calibration work dir: $WORK"
log() { echo "$*" | tee -a "$RESULT"; }

ensure_qwen() {
  if [ "$QWEN_RESTARTED" -ne 1 ]; then
    log "[ensure] restarting qwen-unc"
    llm-server-ctl start --service qwen-unc --wait --timeout 240 >>"$RESULT" 2>&1
  fi
}
trap 'exit 129' INT
trap 'exit 143' TERM
trap 'ensure_qwen' EXIT

CFG=~/.config/llm-server-indicator/setups/inkling.toml
set_ctx() { sed -i "s/^ctx_size = .*/ctx_size = $1/" "$CFG"; log "  ctx_size -> $1"; }

# Clear the unit's failed state. `reset-failed` needs a password on this
# box (not in the NOPASSWD sudoers list), so fall back to waiting out the
# 60 s StartLimitIntervalSec window, after which a fresh start is allowed.
reset_failed() {
  local unit=llm-server@inkling.service
  sudo -n systemctl reset-failed "$unit" 2>/dev/null && return 0
  if [ "$(systemctl is-failed "$unit" 2>/dev/null)" = "failed" ]; then
    log "  reset-failed not allowed; waiting 65 s for the start-limit window"
    sleep 65
  fi
}

# Start inkling, waiting for health. Bails early if the unit goes failed.
start_inkling() {
  reset_failed
  llm-server-ctl start --service inkling --wait --timeout 240 2>&1 | tee -a "$RESULT"
}

log "=== calibration start $(date) ==="

# 1. stop qwen-unc
log "[1] stopping qwen-unc"
llm-server-ctl stop --service qwen-unc 2>&1 | tee -a "$RESULT" || true

# 2. wait for VRAM release
log "[2] waiting for VRAM release"
for i in $(seq 1 30); do
  sleep 3
  U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc '0-9') || U=99999
  [ "$U" -lt 1000 ] && break
done
log "  VRAM in use: ${U} MiB"
if [ "$U" -ge 1000 ]; then
  log "  ABORT: VRAM did not release"
  log "[6] restarting qwen-unc"
fi

measure() {
  # $1 = label. Samples the llama-server process's GPU memory 3x.
  local best=0 line
  sleep 5  # let any final allocations settle
  for i in 1 2 3; do
    line=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits | grep llama-server | head -n 1)
    v=$(echo "$line" | awk -F', *' '{print $3}')
    [ -n "$v" ] && [ "$v" -gt "$best" ] && best=$v
    sleep 2
  done
  log "  [$1] llama-server GPU memory: ${best} MiB ($line)"
  echo "$best" > "$WORK/calib-$1"
}

if [ "$U" -lt 1000 ]; then
  # 3. run at 32K
  log "[3] inkling @ 32768"
  set_ctx 32768
  if start_inkling; then
    measure "32k"
    llm-server-ctl stop --service inkling 2>&1 | tee -a "$RESULT" || true
  else
    log "  FAILED to load @ 32768 (unexpected)"
  fi

  # 4. run at 64K (fall back to 48K)
  log "[4] inkling @ 65536"
  set_ctx 65536
  sleep 5
  if start_inkling; then
    measure "64k"
  else
    log "  FAILED to load @ 65536 — retrying @ 49152"
    set_ctx 49152
    sleep 5
    if start_inkling; then
      measure "48k"
    else
      log "  FAILED to load @ 49152"
    fi
  fi
  llm-server-ctl stop --service inkling 2>&1 | tee -a "$RESULT" || true
fi

# 5. restore the known-good config
set_ctx 32768

# 6. restart qwen-unc
log "[6] restarting qwen-unc"
if llm-server-ctl start --service qwen-unc --wait --timeout 240 2>&1 | tee -a "$RESULT"; then
  QWEN_RESTARTED=1
  log "  qwen-unc healthy again"
else
  log "  WARNING: qwen-unc not healthy in time"
fi

log "=== calibration end $(date) ==="
log "  data: $(for f in "$WORK"/calib-*; do [ -f "$f" ] && echo "$(basename -- "$f")=$(cat -- "$f")"; done)"
touch -- "$DONE"
