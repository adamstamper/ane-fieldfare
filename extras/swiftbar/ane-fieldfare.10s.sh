#!/bin/bash

# <swiftbar.title>ANE Fieldfare Server</swiftbar.title>
# <swiftbar.version>v1.0</swiftbar.version>
# <swiftbar.author>Adam Stamper</swiftbar.author>
# <swiftbar.desc>Start, stop and monitor the ANE Fieldfare OpenAI-compatible server</swiftbar.desc>
# <swiftbar.dependencies>curl,jq</swiftbar.dependencies>
# <swiftbar.hideRunInTerminal>true</swiftbar.hideRunInTerminal>

PLUGIN_NAME="ane-fieldfare"
STATE_DIR="$(cd "$(dirname "$0")" && pwd)/.ane-fieldfare"
CONFIG="$STATE_DIR/config"
PID_FILE="$STATE_DIR/server.pid"
ARGS_FILE="$STATE_DIR/running-args"
LOG="$STATE_DIR/server.log"
PROMPT_LOG="$STATE_DIR/prompts.log"

mkdir -p "$STATE_DIR"

if [ ! -f "$CONFIG" ]; then
    cat > "$CONFIG" <<'EOF'
# ANE Fieldfare SwiftBar settings.
# The menu edits BACKEND, DRAFTER, HOST, FAULT_POLICY, MAX_CONTEXT, LOG_PROMPTS and KEEP_CACHE.
# Edit the rest here.
# Changes apply the next time the server starts.
FIELDFARE_DIR="$HOME/ane-fieldfare"
MODEL="$FIELDFARE_DIR/checkpoints/gturbo/gemma4.gturbo"
HOST="127.0.0.1"
PORT="9876"
BACKEND="hybrid-ane"
FAULT_POLICY="failover-metal"
DRAFTER="auto"
MAX_CONTEXT="65536"
# Log full rendered prompts (system + tools + messages) to prompts.log: "on" or "off".
LOG_PROMPTS="off"
# Keep prompt-cache snapshots for the next start: "on" or "off". They contain your prompts' tokens.
KEEP_CACHE="on"
# Optional bearer token for /v1. Empty means no key is required.
API_KEY=""
# Any other ANEFieldfareServer flags, e.g. "--temperature 0 --max-queue 4"
EXTRA_ARGS=""
EOF
fi

# shellcheck source=/dev/null
. "$CONFIG"

# The server's default --kv-cache-dir.
KV_CACHE_DIR="${KV_CACHE_DIR:-$HOME/Library/Caches/ane-fieldfare/kv}"

SERVER_BIN="$FIELDFARE_DIR/.build/swift-hotpath/release/ANEFieldfareServer"
CURL_HOST="$HOST"
[ "$HOST" = "0.0.0.0" ] && CURL_HOST="127.0.0.1"
BASE="http://$CURL_HOST:$PORT"

notify() {
    osascript -e 'on run argv' \
              -e 'display notification (item 2 of argv) with title (item 1 of argv)' \
              -e 'end run' "$1" "$2" >/dev/null 2>&1
}

build_args() {
    ARGS=(--model "$MODEL" --host "$HOST" --port "$PORT" --backend "$BACKEND"
          --fault-policy "$FAULT_POLICY" --max-context "$MAX_CONTEXT")
    [ "$DRAFTER" = "off" ] && ARGS+=(--drafter off)
    [ "${LOG_PROMPTS:-off}" = "on" ] && ARGS+=(--log-prompts "$PROMPT_LOG")
    if [ "${KEEP_CACHE:-on}" = "off" ]; then
        ARGS+=(--kv-cache-dir off)
    else
        ARGS+=(--kv-cache-dir "$KV_CACHE_DIR")
    fi
    # shellcheck disable=SC2206
    [ -n "$EXTRA_ARGS" ] && ARGS+=($EXTRA_ARGS)
}

args_signature() {
    build_args
    printf '%s ' "${ARGS[@]}"
    printf 'key:%s\n' "$(printf '%s' "$API_KEY" | shasum | cut -c1-12)"
}

# Prints the server PID if it is running. Adopts a server started outside the menu
# with this port; one on another port, such as a benchmark's, is not ours.
server_pid() {
    local pid
    if [ -f "$PID_FILE" ]; then
        pid=$(cat "$PID_FILE" 2>/dev/null)
        if [ -n "$pid" ] && ps -p "$pid" -o command= 2>/dev/null | grep -q "ANEFieldfareServer"; then
            echo "$pid"
            return 0
        fi
        rm -f "$PID_FILE"
    fi
    pid=$(pgrep -f "/ANEFieldfareServer .*--port $PORT( |$)" 2>/dev/null | head -1)
    if [ -n "$pid" ]; then
        echo "$pid" > "$PID_FILE"
        rm -f "$ARGS_FILE"
        echo "$pid"
        return 0
    fi
    return 1
}

refresh_menu() {
    open -g "swiftbar://refreshplugin?name=$PLUGIN_NAME" >/dev/null 2>&1
}

start_server() {
    server_pid >/dev/null && return 0
    if [ ! -x "$SERVER_BIN" ]; then
        notify "ANE Fieldfare" "Server not built. Run Scripts/build.sh in $FIELDFARE_DIR"
        return 1
    fi
    if [ ! -d "$MODEL" ]; then
        notify "ANE Fieldfare" "Model not found at $MODEL"
        return 1
    fi
    if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
        notify "ANE Fieldfare" "Port $PORT is already in use by another process"
        return 1
    fi

    [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"
    if [ -n "$API_KEY" ]; then export ANE_FIELDFARE_API_KEY="$API_KEY"; else unset ANE_FIELDFARE_API_KEY; fi

    build_args
    cd "$FIELDFARE_DIR" || return 1
    nohup "$SERVER_BIN" "${ARGS[@]}" </dev/null >>"$LOG" 2>&1 &
    local pid=$!
    echo "$pid" > "$PID_FILE"
    args_signature > "$ARGS_FILE"

    # Redraw the menu once the model has loaded (or the process has died).
    (
        for _ in $(seq 1 600); do
            sleep 1
            ps -p "$pid" >/dev/null 2>&1 || break
            curl -s --max-time 1 "$BASE/health" >/dev/null 2>&1 && break
        done
        if ps -p "$pid" >/dev/null 2>&1; then
            notify "ANE Fieldfare" "Server ready at $BASE/v1"
        else
            notify "ANE Fieldfare" "Server exited during startup. See the log."
        fi
        refresh_menu
    ) </dev/null >/dev/null 2>&1 &
    disown
}

stop_server() {
    local pid
    pid=$(server_pid) || { rm -f "$ARGS_FILE"; return 0; }
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 40); do
        ps -p "$pid" >/dev/null 2>&1 || break
        sleep 0.25
    done
    ps -p "$pid" >/dev/null 2>&1 && kill -9 "$pid" 2>/dev/null
    rm -f "$PID_FILE" "$ARGS_FILE"
}

test_server() {
    local auth=() resp text tps path
    [ -n "$API_KEY" ] && auth=(-H "Authorization: Bearer $API_KEY")
    notify "ANE Fieldfare" "Sending test prompt…"
    resp=$(curl -s --max-time 180 "$BASE/v1/chat/completions" \
        -H 'Content-Type: application/json' "${auth[@]}" \
        -d '{"temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"In one short sentence, say hello and name the capital of France."}]}')
    if [ -z "$resp" ]; then
        notify "ANE Fieldfare" "No response from $BASE"
        return 1
    fi
    text=$(jq -r '.choices[0].message.content // .error.message // "Unreadable response"' <<<"$resp" 2>/dev/null)
    tps=$(jq -r '.timings.predicted_per_second // empty | floor' <<<"$resp" 2>/dev/null)
    path=$(jq -r '.timings.decode_path // empty' <<<"$resp" 2>/dev/null)
    notify "ANE Fieldfare${tps:+ · $tps tok/s}${path:+ · $path}" "$text"
}

# Snapshot files only: finished (.kv) and unfinished (.tmp).
cache_files() {
    [ -d "$KV_CACHE_DIR" ] && find "$KV_CACHE_DIR" -maxdepth 1 -type f \( -name '*.kv' -o -name '*.tmp' \) "$@"
}

# Prints "<count> <size>", e.g. "3 2.1 GB"; "0 0 MB" when empty.
cache_usage() {
    cache_files -exec stat -f '%z' {} + 2>/dev/null | awk '
        { n++; bytes += $1 }
        END {
            if (bytes >= 1e9) printf "%d %.1f GB\n", n, bytes / 1e9
            else printf "%d %.0f MB\n", n, bytes / 1e6
        }'
}

# Safe while the server runs: it notices the missing files on its next request.
clear_cache() {
    local count size
    read -r count size <<<"$(cache_usage)"
    cache_files -delete
    if [ -n "$(cache_files)" ]; then
        notify "ANE Fieldfare" "Some prompt cache files could not be deleted from $KV_CACHE_DIR"
        return 1
    fi
    if [ "$count" = "0" ]; then
        notify "ANE Fieldfare" "Prompt cache is already empty"
    else
        notify "ANE Fieldfare" "Cleared $size of prompt cache"
    fi
}

set_option() {
    local key="$1" value="$2"
    case "$key=$value" in
        BACKEND=hybrid-ane|BACKEND=metal) ;;
        DRAFTER=auto|DRAFTER=off) ;;
        HOST=127.0.0.1|HOST=0.0.0.0) ;;
        FAULT_POLICY=fail-closed|FAULT_POLICY=failover-metal) ;;
        MAX_CONTEXT=16384|MAX_CONTEXT=32768|MAX_CONTEXT=65536|MAX_CONTEXT=131072) ;;
        LOG_PROMPTS=on|LOG_PROMPTS=off) ;;
        KEEP_CACHE=on|KEEP_CACHE=off) ;;
        *) return 1 ;;
    esac
    if grep -q "^$key=" "$CONFIG"; then
        sed -i '' "s|^$key=.*|$key=\"$value\"|" "$CONFIG"
    else
        echo "$key=\"$value\"" >> "$CONFIG"
    fi
}

# ---------- actions ----------
if [ -n "$1" ]; then
    case "$1" in
        start)   start_server ;;
        stop)    stop_server ;;
        restart) stop_server; sleep 0.5; start_server ;;
        test)    test_server ;;
        set)     set_option "$2" "$3" ;;
        clear-cache) clear_cache ;;
        copy)    printf '%s' "$2" | pbcopy; notify "ANE Fieldfare" "Copied $2" ;;
    esac
    exit 0
fi

# ---------- menu ----------
pid=$(server_pid)
state="stopped"
health=""
if [ -n "$pid" ]; then
    health=$(curl -s --max-time 1 "$BASE/health" 2>/dev/null)
    if [ "$(jq -r '.status // empty' <<<"$health" 2>/dev/null)" = "ok" ]; then
        if [ "$(jq -r '.busy' <<<"$health")" = "true" ]; then state="busy"; else state="ready"; fi
    else
        state="loading"
    fi
elif [ -f "$ARGS_FILE" ]; then
    state="crashed"
fi

case "$state" in
    ready)   echo "🟢" ;;
    busy)    echo "🟠" ;;
    loading) echo "🟡" ;;
    crashed) echo "🔴" ;;
    *)       echo "⚡" ;;
esac
echo "---"

last_log_line() {
    tail -n 20 "$1" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -n 1 | tr '|' '¦' | cut -c1-90
}

case "$state" in
    ready|busy)
        model_id=$(jq -r '.model // empty' <<<"$health")
        queued=$(jq -r '.queued // 0' <<<"$health")
        if [ "$state" = "busy" ]; then
            echo "Generating${queued:+, $queued queued} | color=orange"
        else
            echo "Ready | color=green"
        fi
        echo "$model_id | size=12"
        ;;
    loading)
        echo "Loading model… | color=#B8860B"
        line=$(last_log_line "$LOG")
        [ -n "$line" ] && echo "$line | size=11 font=Menlo"
        ;;
    crashed)
        echo "Server stopped unexpectedly | color=red"
        line=$(last_log_line "$LOG")
        [ -n "$line" ] && echo "$line | size=11 font=Menlo"
        ;;
    *)
        echo "Server stopped"
        ;;
esac

if [ -n "$pid" ]; then
    rss_kb=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')
    up=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$rss_kb" ] && echo "PID $pid · up $up · $((rss_kb / 1024)) MB RSS | size=12"
fi

echo "---"
if [ -n "$pid" ]; then
    if [ "$state" = "ready" ] || [ "$state" = "busy" ]; then
        echo "Send Test Prompt | bash='$0' param1=test terminal=false refresh=false"
    fi
    echo "Restart Server | bash='$0' param1=restart terminal=false refresh=true"
    echo "Stop Server | bash='$0' param1=stop terminal=false refresh=true color=red"
else
    echo "Start Server | bash='$0' param1=start terminal=false refresh=true"
fi

if [ -n "$pid" ] && [ -f "$ARGS_FILE" ] && [ "$(cat "$ARGS_FILE")" != "$(args_signature)" ]; then
    echo "Restart to Apply Settings | bash='$0' param1=restart terminal=false refresh=true color=orange"
fi

echo "---"
echo "Copy Base URL ($BASE/v1) | bash='$0' param1=copy param2='$BASE/v1' terminal=false refresh=false"
if [ "$HOST" = "0.0.0.0" ]; then
    lan_ip=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null)
    if [ -n "$lan_ip" ]; then
        echo "Copy LAN URL (http://$lan_ip:$PORT/v1) | bash='$0' param1=copy param2='http://$lan_ip:$PORT/v1' terminal=false refresh=false"
    fi
fi

read -r cache_count cache_size <<<"$(cache_usage)"
if [ "$cache_count" -gt 0 ]; then
    echo "Clear Prompt Cache ($cache_size) | bash='$0' param1=clear-cache terminal=false refresh=true"
else
    echo "Prompt Cache Empty"
fi

tick() { [ "$1" = "$2" ] && echo "✓ " || echo "    "; }

echo "Settings"
echo "-- Backend"
echo "---- $(tick "$BACKEND" hybrid-ane)hybrid-ane (Neural Engine prefill) | bash='$0' param1=set param2=BACKEND param3=hybrid-ane terminal=false refresh=true"
echo "---- $(tick "$BACKEND" metal)metal (GPU only) | bash='$0' param1=set param2=BACKEND param3=metal terminal=false refresh=true"
echo "-- Speculative Decoding"
echo "---- $(tick "$DRAFTER" auto)On (DFlash drafter) | bash='$0' param1=set param2=DRAFTER param3=auto terminal=false refresh=true"
echo "---- $(tick "$DRAFTER" off)Off | bash='$0' param1=set param2=DRAFTER param3=off terminal=false refresh=true"
echo "-- Listen On"
echo "---- $(tick "$HOST" 127.0.0.1)This Mac only (127.0.0.1) | bash='$0' param1=set param2=HOST param3=127.0.0.1 terminal=false refresh=true"
echo "---- $(tick "$HOST" 0.0.0.0)Local network (0.0.0.0) | bash='$0' param1=set param2=HOST param3=0.0.0.0 terminal=false refresh=true"
echo "-- If the ANE Fails"
echo "---- $(tick "$FAULT_POLICY" failover-metal)Finish on GPU (failover-metal) | bash='$0' param1=set param2=FAULT_POLICY param3=failover-metal terminal=false refresh=true"
echo "---- $(tick "$FAULT_POLICY" fail-closed)Stop with an error (fail-closed) | bash='$0' param1=set param2=FAULT_POLICY param3=fail-closed terminal=false refresh=true"
echo "-- Context Window"
echo "---- $(tick "$MAX_CONTEXT" 16384)16k (16384) | bash='$0' param1=set param2=MAX_CONTEXT param3=16384 terminal=false refresh=true"
echo "---- $(tick "$MAX_CONTEXT" 32768)32k (32768) | bash='$0' param1=set param2=MAX_CONTEXT param3=32768 terminal=false refresh=true"
echo "---- $(tick "$MAX_CONTEXT" 65536)64k (65536) | bash='$0' param1=set param2=MAX_CONTEXT param3=65536 terminal=false refresh=true"
echo "---- $(tick "$MAX_CONTEXT" 131072)128k (131072) | bash='$0' param1=set param2=MAX_CONTEXT param3=131072 terminal=false refresh=true"
echo "-- Log Full Prompts"
echo "---- $(tick "${LOG_PROMPTS:-off}" off)Off | bash='$0' param1=set param2=LOG_PROMPTS param3=off terminal=false refresh=true"
echo "---- $(tick "${LOG_PROMPTS:-off}" on)On (prompts.log) | bash='$0' param1=set param2=LOG_PROMPTS param3=on terminal=false refresh=true"
echo "-- Keep Prompt Cache Between Restarts"
echo "---- $(tick "${KEEP_CACHE:-on}" on)On (faster first reply) | bash='$0' param1=set param2=KEEP_CACHE param3=on terminal=false refresh=true"
echo "---- $(tick "${KEEP_CACHE:-on}" off)Off (delete when the server stops) | bash='$0' param1=set param2=KEEP_CACHE param3=off terminal=false refresh=true"
echo "-----"
echo "-- Port $PORT · context $MAX_CONTEXT$([ "${LOG_PROMPTS:-off}" = "on" ] && echo ' · prompt log on')$([ -n "$API_KEY" ] && echo ' · API key set') | size=12"
echo "-- Edit Settings File… | bash=/usr/bin/open param1=-t param2='$CONFIG' terminal=false"

echo "---"
echo "Open Log | bash=/usr/bin/open param1=-a param2=Console param3='$LOG' terminal=false"
if [ "${LOG_PROMPTS:-off}" = "on" ] || [ -f "$PROMPT_LOG" ]; then
    echo "Open Prompt Log | bash=/usr/bin/open param1=-t param2='$PROMPT_LOG' terminal=false"
fi
echo "Open Project Folder | bash=/usr/bin/open param1='$FIELDFARE_DIR' terminal=false"
echo "Refresh | refresh=true"
