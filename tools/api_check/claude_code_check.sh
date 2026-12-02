#!/usr/bin/env bash
# Claude Code as a client of the server's Messages API, with no card.
#
#   tools/api_check/claude_code_check.sh <gaudium binary> <model dir> [model id]
#
# Starts `gaudium --serve --mock-engine` on a free loopback port for the model directory (a Qwen3.5 /
# 3.8 checkpoint: only its config.json, tokenizer and chat template are read) and runs `claude -p` against
# it in an empty scratch directory, with a throwaway HOME and config directory, a dummy key and a clean
# environment (`env -i`): the user's own Claude Code settings, credentials and ANTHROPIC_* variables are
# never read, and no request leaves the machine. The mock calls the first tool Claude Code offers with no
# arguments; Claude Code answers with a tool result (an input error is a result too), and the mock's
# second reply quotes it. The check passes when Claude Code exits 0 and prints that second reply, so one
# whole tool round went through the server. The server is stopped with SIGTERM at the end.
set -u
BIN=${1:?gaudium binary}
MODEL_DIR=${2:?model directory}
MODEL=${3:-Qwen3.8-27B}
CLAUDE=$(command -v claude) || { echo "claude is not on PATH"; exit 2; }

WORK=$(mktemp -d "${TMPDIR:-/tmp}/cc-check.XXXXXX")
mkdir -p "$WORK/home" "$WORK/config" "$WORK/scratch"
echo "a note for the check" > "$WORK/scratch/note.txt"
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
LOG="$WORK/server.log"

"$BIN" --serve --mock-engine --mock-speed 2000 --host 127.0.0.1 --port "$PORT" \
    --model "$MODEL=$MODEL_DIR" --max-ctx 65536 --idle-park 0 --cache-ram 0 > "$LOG" 2>&1 &
SERVER=$!
stop() {
    # SIGTERM only: the server drains and exits on its own
    kill -TERM "$SERVER" 2>/dev/null && wait "$SERVER" 2>/dev/null
}
trap stop EXIT

for _ in $(seq 1 200); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
    kill -0 "$SERVER" 2>/dev/null || { echo "FAIL: the server exited early; log: $LOG"; exit 1; }
    sleep 0.3
done

OUT="$WORK/claude.out"
(cd "$WORK/scratch" && env -i HOME="$WORK/home" PATH="/usr/local/bin:/usr/bin:/bin:$(dirname "$CLAUDE")" \
    TERM=dumb LANG=C.UTF-8 CLAUDE_CONFIG_DIR="$WORK/config" \
    ANTHROPIC_BASE_URL="http://127.0.0.1:$PORT" ANTHROPIC_API_KEY=dummy \
    ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" \
    ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 \
    CLAUDE_CODE_MAX_CONTEXT_TOKENS=65504 \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_AUTOUPDATER=1 DISABLE_TELEMETRY=1 \
    timeout 300 "$CLAUDE" -p "Read the note in this directory and tell me what it says." \
    --model "$MODEL" --max-turns 4 < /dev/null) > "$OUT" 2>&1
RC=$?
cat "$OUT"
if [ "$RC" -eq 0 ] && grep -q "The tool answered (mock engine" "$OUT"; then
    echo "PASS: Claude Code finished a tool round through the server ($WORK)"
    exit 0
fi
echo "FAIL: claude exited $RC; server log: $LOG"
exit 1
