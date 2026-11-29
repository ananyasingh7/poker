#!/bin/bash
# ABOUTME: Durable local job runner: launches long commands under launchd, outside the agent process tree.
# ABOUTME: Subcommands: start NAME -- CMD..., status NAME, logs NAME, stop NAME. State lives in runs/jobs/NAME/.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
JOBS_DIR="${POKER_JOBS_DIR:-$REPO_ROOT/runs/jobs}"
LABEL_PREFIX="com.poker.job."
LLAMA_DEFAULT_PORT=9935

usage() {
    cat <<'USAGE'
usage: durable_job.sh start NAME [--cwd DIR] -- CMD...
       durable_job.sh status NAME     (exit 0 running/done, 1 failed, 3 unknown)
       durable_job.sh logs NAME [-f]
       durable_job.sh stop NAME
NAME must match [A-Za-z0-9._-]+ (max 64 chars).
USAGE
}

die() { echo "durable_job: $*" >&2; exit 2; }

valid_name() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]]; }

# Echo the llama-server port if CMD... launches llama-server, else nothing.
llama_port_of() {
    local has=0 port="$LLAMA_DEFAULT_PORT" prev="" a
    for a in "$@"; do
        [[ "$(basename -- "$a")" == "llama-server" ]] && has=1
        [[ "$prev" == "--port" ]] && port="$a"
        [[ "$a" == --port=* ]] && port="${a#--port=}"
        prev="$a"
    done
    [[ $has -eq 1 ]] && echo "$port"
    return 0
}

port_serving() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

# Compute job state from files in a job dir. Prints "<state> <exit_code|-> <pid|->".
# state: running | done | failed | stopped | unknown
job_state() {
    local dir="$1" pid="-" rc="-"
    [[ -d "$dir" ]] || { echo "unknown - -"; return; }
    [[ -f "$dir/pid" ]] && pid="$(cat "$dir/pid")"
    if [[ -f "$dir/exit_code" ]]; then
        rc="$(cat "$dir/exit_code")"
        if [[ -f "$dir/stopped" ]]; then echo "stopped $rc $pid"
        elif [[ "$rc" == "0" ]]; then echo "done 0 $pid"
        else echo "failed $rc $pid"; fi
        return
    fi
    if [[ "$pid" != "-" ]] && kill -0 "$pid" 2>/dev/null; then echo "running - $pid"; return; fi
    if [[ -f "$dir/stopped" ]]; then echo "stopped - $pid"; return; fi
    if [[ -f "$dir/submitted" && ! -f "$dir/pid" ]]; then
        # Submitted but wrapper has not written its pid yet; give launchd a moment.
        local age=$(( $(date +%s) - $(cat "$dir/submitted") ))
        [[ $age -lt 15 ]] && { echo "running - -"; return; }
    fi
    echo "failed lost $pid"   # wrapper died without recording an exit code
}

cmd_start() {
    local name="${1:-}"; shift || true
    valid_name "$name" || die "invalid or missing NAME"
    local cwd="$REPO_ROOT"
    while [[ $# -gt 0 && "$1" != "--" ]]; do
        case "$1" in
            --cwd) [[ $# -ge 2 ]] || die "--cwd needs a directory"; cwd="$2"; shift 2 ;;
            *) die "unexpected argument before --: $1" ;;
        esac
    done
    [[ "${1:-}" == "--" ]] || die "missing -- before command"
    shift
    [[ $# -gt 0 ]] || die "empty command"
    [[ -d "$cwd" ]] || die "cwd does not exist: $cwd"

    local dir="$JOBS_DIR/$name" label="$LABEL_PREFIX$name"
    if [[ -d "$dir" ]]; then
        read -r state rc pid <<<"$(job_state "$dir")"
        if [[ "$state" == "running" ]]; then
            echo "$name: already running (pid $pid); not starting a second copy"; return 0
        fi
    fi
    local lport; lport="$(llama_port_of "$@")"
    if [[ -n "$lport" ]] && port_serving "$lport"; then
        echo "$name: llama-server already serving on :$lport; not starting a second one"; return 0
    fi

    launchctl remove "$label" 2>/dev/null || true
    rm -rf "$dir"; mkdir -p "$dir"
    printf '%s\n' "$cwd" > "$dir/cwd"
    # cmd.sh holds the quoted command; run.sh records pid/exit code around it.
    { echo '#!/bin/bash'; printf 'cd %q || exit 126\n' "$cwd"; printf 'exec'; printf ' %q' "$@"; echo; } > "$dir/cmd.sh"
    cat > "$dir/run.sh" <<RUN
#!/bin/bash
# launchd restarts exited submit jobs; never rerun once an exit code is recorded.
[ -f "$dir/exit_code" ] && { launchctl remove "$label" 2>/dev/null; exit 0; }
echo \$\$ > "$dir/pid"
date '+%F %T' > "$dir/started_at"
echo "\$(date '+%F %T') START $name" >> "$dir/job.log"
/bin/bash "$dir/cmd.sh" >> "$dir/job.log" 2>&1
rc=\$?
echo "\$(date '+%F %T') END $name exit=\$rc" >> "$dir/job.log"
echo \$rc > "$dir/exit_code.tmp" && mv "$dir/exit_code.tmp" "$dir/exit_code"
date '+%F %T' > "$dir/finished_at"
launchctl remove "$label" 2>/dev/null
RUN
    chmod +x "$dir/cmd.sh" "$dir/run.sh"
    date +%s > "$dir/submitted"
    : > "$dir/job.log"

    if launchctl submit -l "$label" -o "$dir/launchd.out" -e "$dir/launchd.err" -- /bin/bash -lc "exec /bin/bash '$dir/run.sh'" 2>"$dir/submit.err"; then
        echo launchd > "$dir/launcher"
        echo "$name: submitted to launchd as $label (logs: $dir/job.log)"
    else
        command -v tmux >/dev/null 2>&1 || die "launchctl submit failed ($(cat "$dir/submit.err")) and tmux is unavailable"
        tmux kill-session -t "poker-job-$name" 2>/dev/null || true
        tmux new-session -d -s "poker-job-$name" "/bin/bash '$dir/run.sh'" || die "tmux fallback failed"
        echo tmux > "$dir/launcher"
        echo "$name: launched in tmux session poker-job-$name (logs: $dir/job.log)"
    fi
}

cmd_status() {
    local name="${1:-}"; valid_name "$name" || die "invalid or missing NAME"
    local dir="$JOBS_DIR/$name"
    [[ -d "$dir" ]] || { echo "$name: unknown (no such job)"; return 3; }
    read -r state rc pid <<<"$(job_state "$dir")"
    local started=""; [[ -f "$dir/started_at" ]] && started=" started=$(cat "$dir/started_at")"
    case "$state" in
        running) echo "$name: running pid=$pid$started"; return 0 ;;
        done)    echo "$name: done exit=0$started finished=$(cat "$dir/finished_at" 2>/dev/null)"; return 0 ;;
        stopped) echo "$name: stopped exit=$rc"; return 1 ;;
        *)       echo "$name: failed exit=$rc$started"; return 1 ;;
    esac
}

cmd_logs() {
    local name="${1:-}"; valid_name "$name" || die "invalid or missing NAME"
    local log="$JOBS_DIR/$name/job.log"
    [[ -f "$log" ]] || { echo "$name: no log" >&2; return 3; }
    if [[ "${2:-}" == "-f" ]]; then tail -n 50 -f "$log"; else tail -n 50 "$log"; fi
}

cmd_stop() {
    local name="${1:-}"; valid_name "$name" || die "invalid or missing NAME"
    local dir="$JOBS_DIR/$name"
    [[ -d "$dir" ]] || { echo "$name: unknown (no such job)"; return 3; }
    read -r state rc pid <<<"$(job_state "$dir")"
    touch "$dir/stopped"
    launchctl remove "$LABEL_PREFIX$name" 2>/dev/null || true
    tmux kill-session -t "poker-job-$name" 2>/dev/null || true
    if [[ "$pid" != "-" ]] && kill -0 "$pid" 2>/dev/null; then
        pkill -TERM -P "$pid" 2>/dev/null || true   # the job command
        kill -TERM "$pid" 2>/dev/null || true
    fi
    [[ -f "$dir/exit_code" ]] || echo 143 > "$dir/exit_code"
    echo "$name: stopped"
}

main() {
    local sub="${1:-}"; shift || true
    case "$sub" in
        start) cmd_start "$@" ;;
        status) cmd_status "$@" ;;
        logs) cmd_logs "$@" ;;
        stop) cmd_stop "$@" ;;
        _llama-port) llama_port_of "$@" ;;     # test hook
        _state) job_state "$1" ;;              # test hook
        -h|--help|help|"") usage; [[ -n "$sub" ]] || return 2 ;;
        *) usage >&2; die "unknown subcommand: $sub" ;;
    esac
}
main "$@"
