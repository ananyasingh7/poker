#!/bin/bash
# ABOUTME: Durable local job runner. One-shot LaunchAgent in gui/$UID, outside the agent process tree.
# ABOUTME: Subcommands: start NAME -- CMD..., status NAME, logs NAME, stop NAME. State is outside the task worktree.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# State must not live under a swarm task worktree: merge/cancel deletes that tree, and the
# reaper matches processes whose cwd is that tree (see under_task_worktree).
JOBS_DIR="${POKER_JOBS_DIR:-$HOME/.poker-durable-jobs/jobs}"
# Program path must not sit inside a task worktree either: reap also matches argv.
RUNTIME_ROOT="${POKER_JOB_RUNTIME_DIR:-$HOME/.poker-durable-jobs/runtime}"
LABEL_PREFIX="com.poker.job."
LLAMA_DEFAULT_PORT=9935

usage() {
    cat <<'USAGE'
usage: durable_job.sh start NAME [--cwd DIR] -- CMD...
       durable_job.sh status NAME     (exit 0 running/done, 1 failed, 3 unknown)
       durable_job.sh logs NAME [-f]
       durable_job.sh stop NAME
NAME must match [A-Za-z0-9._-]+ (max 64 chars).
Stop and bootout touch only gui/$UID/com.poker.job.NAME (the exact label).
Default --cwd is the primary git worktree, never a swarm task worktree.
Default state is ~/.poker-durable-jobs/jobs/NAME (not runs/jobs in the worktree).
USAGE
}

die() { echo "durable_job: $*" >&2; exit 2; }

valid_name() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]]; }

uid_of() { id -u; }

label_of() { printf '%s%s' "$LABEL_PREFIX" "$1"; }

# Exact launchd service target. A shorter name must not match a longer label.
service_target() { printf 'gui/%s/%s' "$(uid_of)" "$(label_of "$1")"; }

# Physical path, matching what lsof reports for cwd (symlinks resolved).
physical_path() {
    local path="$1" rest="" base
    base="$path"
    while [[ ! -d "$base" && "$base" != "/" ]]; do
        rest="/$(basename "$base")$rest"
        base="$(dirname "$base")"
    done
    if [[ -d "$base" ]]; then
        printf '%s%s\n' "$(cd "$base" && pwd -P)" "$rest"
    else
        printf '%s\n' "$path"
    fi
}

# Swarm reap (procs.left_behind) signals a pid when either:
#   argv contains root+"/" or endswith root, or
#   lsof cwd is root or startswith root+"/".
# root is the task worktree, under ~/swarm-data/worktrees/<project>/<task>.
under_task_worktree() {
    local path
    path="$(physical_path "$1")"
    case "$path" in
        */swarm-data/worktrees|*/swarm-data/worktrees/*) return 0 ;;
    esac
    return 1
}

primary_worktree() {
    git -C "$REPO_ROOT" worktree list --porcelain 2>/dev/null \
        | awk '/^worktree /{print substr($0,10); exit}'
}

# Where the job process may cd. Never the task worktree: that cwd is a reap match.
default_cwd() {
    if ! under_task_worktree "$REPO_ROOT"; then
        printf '%s\n' "$REPO_ROOT"
        return 0
    fi
    local main
    main="$(primary_worktree)"
    if [[ -z "$main" || ! -d "$main" ]] || under_task_worktree "$main"; then
        die "this repo is a swarm task worktree and has no primary checkout outside swarm-data/worktrees"
    fi
    printf '%s\n' "$(physical_path "$main")"
}

reject_reaped_path() {
    local what="$1" path="$2"
    if under_task_worktree "$path"; then
        die "$what ($path) is under a swarm task worktree. Reap matches lsof cwd (path == root or path starts with root/) and argv (root/ in the command). Put it outside swarm-data/worktrees."
    fi
}

# State and the program path are never allowed under a task worktree.
# The cwd escape hatch is explicit and still a reap match.
reject_job_cwd() {
    if [[ "${POKER_JOB_ALLOW_WORKTREE_CWD:-}" == "1" ]]; then
        return 0
    fi
    reject_reaped_path "job cwd" "$1"
}

xml_escape() {
    local s=$1
    s=${s//&/&amp;}
    s=${s//</&lt;}
    s=${s//>/&gt;}
    s=${s//\"/&quot;}
    printf '%s' "$s"
}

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

# Unload exactly one label. Never a prefix, never a glob.
bootout_exact() {
    local name="$1" target
    target="$(service_target "$name")"
    launchctl bootout "$target" 2>/dev/null || true
    # Legacy submitted jobs are not bootstrapped plists. remove takes one exact label.
    # Only call it when that exact service is loaded, so a shorter name cannot sweep a longer one.
    if launchctl print "$target" >/dev/null 2>&1; then
        launchctl remove "$(label_of "$name")" 2>/dev/null || true
        launchctl bootout "$target" 2>/dev/null || true
    fi
    # Do not disable the label. disable persists in the gui domain override
    # database after the job is gone.
}

# Fill RESOLVED_CMD from the user command with worktree paths removed from argv.
# A regular file under a task worktree (absolute, or relative to the caller's cwd) is
# copied to $runtime/files/<n>/<basename> and the arg points at the copy. A KEY=path
# value is handled the same. Any other arg that still names the worktree is refused,
# because the reaper matches argv. Scripts that import siblings by __file__ must be
# launched from the primary checkout instead.
resolve_worktree_args() {
    local runtime="$1"; shift
    RESOLVED_CMD=()
    local a prefix val abs n=0 dest
    for a in "$@"; do
        prefix=""; val="$a"
        if [[ "$a" == *=* && "$a" != /* ]]; then prefix="${a%%=*}="; val="${a#*=}"; fi
        abs=""
        if [[ "$val" == /* ]]; then abs="$val"
        elif [[ -e "$val" ]]; then abs="$PWD/$val"; fi
        if [[ -n "$abs" ]] && under_task_worktree "$abs"; then
            [[ -f "$abs" ]] || die "argument $a names a non-file under a swarm task worktree; reap matches argv. Use a path outside swarm-data/worktrees."
            n=$((n + 1))
            dest="$runtime/files/$n"
            mkdir -p "$dest"
            cp -p "$abs" "$dest/$(basename "$abs")"
            RESOLVED_CMD+=("$prefix$dest/$(basename "$abs")")
        elif [[ "$a" == *swarm-data/worktrees* ]]; then
            die "argument contains a swarm task worktree path ($a); reap matches argv. Use a path outside swarm-data/worktrees."
        else
            RESOLVED_CMD+=("$a")
        fi
    done
}

write_job_files() {
    local name="$1" cwd="$2" dir="$3" runtime="$4"
    shift 4
    local label target
    label="$(label_of "$name")"
    target="$(service_target "$name")"
    mkdir -p "$dir" "$runtime"
    resolve_worktree_args "$runtime" "$@"
    set -- "${RESOLVED_CMD[@]}"
    printf '%s\n' "$cwd" > "$dir/cwd"
    printf '%s\n' "$runtime" > "$dir/runtime_dir"
    printf '%s\n' "$label" > "$dir/label"
    # cmd.sh holds the quoted command. The file and the cd target both sit outside the
    # task worktree, so neither argv nor lsof cwd matches that tree.
    {
        echo '#!/bin/bash'
        printf 'cd %q || exit 126\n' "$cwd"
        printf 'exec'
        printf ' %q' "$@"
        echo
    } > "$runtime/cmd.sh"
    cat > "$runtime/run.sh" <<RUN
#!/bin/bash
# One-shot wrapper. KeepAlive is off; bootout the exact label after exit so nothing reruns.
set -u
dir=$(printf '%q' "$dir")
runtime=$(printf '%q' "$runtime")
target=$(printf '%q' "$target")
name=$(printf '%q' "$name")
# Bootout from a detached process. Calling launchctl bootout in this process
# SIGTERMs the job and waits for it, which deadlocks and overwrites the exit code.
bootout_later() {
    python3 -c 'import os,sys,time
try:
    os.setsid()
except OSError:
    pass
if os.fork() > 0:
    os._exit(0)
time.sleep(0.5)
os.execv("/bin/launchctl", ["launchctl", "bootout", sys.argv[1]])' "\$target" >/dev/null 2>&1 || true
}
# A relaunch after exit_code exists must not run the command again.
if [[ -f "\$dir/exit_code" ]]; then bootout_later; exit 0; fi
# New session when launchd did not already make this process the session leader.
if [[ -z "\${POKER_JOB_SESSION:-}" ]]; then
    export POKER_JOB_SESSION=1
    if command -v python3 >/dev/null 2>&1; then
        exec python3 -c 'import os,sys
try:
    os.setsid()
except OSError:
    pass
os.execv("/bin/bash", ["/bin/bash", sys.argv[1]])' "\$0"
    fi
fi
echo \$\$ > "\$dir/pid"
date '+%F %T' > "\$dir/started_at"
echo "\$(date '+%F %T') START \$name" >> "\$dir/job.log"
wrote=0
finish() {
    [[ "\$wrote" == 1 ]] && return 0
    wrote=1
    local rc=\$1
    echo "\$(date '+%F %T') END \$name exit=\$rc" >> "\$dir/job.log"
    echo "\$rc" > "\$dir/exit_code.tmp" && mv "\$dir/exit_code.tmp" "\$dir/exit_code"
    date '+%F %T' > "\$dir/finished_at"
    bootout_later
}
on_signal() { finish 143; exit 143; }
trap on_signal TERM INT HUP
/bin/bash "\$runtime/cmd.sh" >> "\$dir/job.log" 2>&1
rc=\$?
finish "\$rc"
exit "\$rc"
RUN
    chmod +x "$runtime/cmd.sh" "$runtime/run.sh"
    # PATH captured at submit time. A login shell inherited the agent session and
    # sourced .profile from a launchd daemon, so the program is non-interactive bash.
    local path_val="${PATH:-/usr/bin:/bin:/usr/sbin:/sbin}"
    local home_val="${HOME:-/}"
    local user_val="${USER:-$(id -un)}"
    local lang_val="${LANG:-en_US.UTF-8}"
    {
        echo '<?xml version="1.0" encoding="UTF-8"?>'
        echo '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">'
        echo '<plist version="1.0"><dict>'
        echo '  <key>Label</key>'
        printf '  <string>%s</string>\n' "$(xml_escape "$label")"
        echo '  <key>ProgramArguments</key>'
        echo '  <array>'
        printf '    <string>%s</string>\n' "$(xml_escape "/bin/bash")"
        printf '    <string>%s</string>\n' "$(xml_escape "$runtime/run.sh")"
        echo '  </array>'
        echo '  <key>WorkingDirectory</key>'
        printf '  <string>%s</string>\n' "$(xml_escape "$runtime")"
        echo '  <key>StandardInPath</key><string>/dev/null</string>'
        echo '  <key>StandardOutPath</key>'
        printf '  <string>%s</string>\n' "$(xml_escape "$dir/launchd.out")"
        echo '  <key>StandardErrorPath</key>'
        printf '  <string>%s</string>\n' "$(xml_escape "$dir/launchd.err")"
        # Default is false: when the root dies, launchd SIGTERMs the process group.
        # That second signal is what llama-server logged as "second interrupt".
        echo '  <key>AbandonProcessGroup</key><true/>'
        echo '  <key>KeepAlive</key><false/>'
        # Bootstrap only loads the job. RunAtLoad starts it once; KeepAlive stays off.
        echo '  <key>RunAtLoad</key><true/>'
        echo '  <key>EnvironmentVariables</key><dict>'
        printf '    <key>PATH</key><string>%s</string>\n' "$(xml_escape "$path_val")"
        printf '    <key>HOME</key><string>%s</string>\n' "$(xml_escape "$home_val")"
        printf '    <key>USER</key><string>%s</string>\n' "$(xml_escape "$user_val")"
        printf '    <key>LANG</key><string>%s</string>\n' "$(xml_escape "$lang_val")"
        printf '    <key>POKER_DURABLE_JOB</key><string>%s</string>\n' "$(xml_escape "$name")"
        if [[ -n "${POKER_LOCAL_MODELS:-}" ]]; then
            printf '    <key>POKER_LOCAL_MODELS</key><string>%s</string>\n' "$(xml_escape "$POKER_LOCAL_MODELS")"
        fi
        echo '  </dict>'
        echo '</dict></plist>'
    } > "$runtime/job.plist"
}

# Sets START_NAME, START_CWD, START_CMD. Bash 3.2 has no namerefs.
parse_start_args() {
    START_NAME="${1:-}"; shift || true
    valid_name "$START_NAME" || die "invalid or missing NAME"
    local cwd_set=0
    START_CWD=""
    while [[ $# -gt 0 && "$1" != "--" ]]; do
        case "$1" in
            --cwd) [[ $# -ge 2 ]] || die "--cwd needs a directory"; START_CWD="$2"; cwd_set=1; shift 2 ;;
            *) die "unexpected argument before --: $1" ;;
        esac
    done
    [[ "${1:-}" == "--" ]] || die "missing -- before command"
    shift
    [[ $# -gt 0 ]] || die "empty command"
    if [[ "$cwd_set" -eq 0 ]]; then
        START_CWD="$(default_cwd)"
    else
        [[ -d "$START_CWD" ]] || die "cwd does not exist: $START_CWD"
        if under_task_worktree "$START_CWD" && [[ "${POKER_JOB_ALLOW_WORKTREE_CWD:-}" != "1" ]]; then
            die "refusing --cwd under a swarm task worktree ($START_CWD). Reap matches that cwd. Primary checkout is $(primary_worktree). Set POKER_JOB_ALLOW_WORKTREE_CWD=1 only if you accept the kill."
        fi
    fi
    [[ -d "$START_CWD" ]] || die "cwd does not exist: $START_CWD"
    START_CMD=("$@")
}

# Pointer only. The job never opens this file; canonical state stays outside the worktree.
mirror_location() {
    local name="$1" dir="$2" mirror="$REPO_ROOT/runs/jobs/$name"
    under_task_worktree "$REPO_ROOT" || return 0
    mkdir -p "$mirror" 2>/dev/null || return 0
    printf '%s\n' "$dir" > "$mirror/location" 2>/dev/null || true
}

cmd_start() {
    parse_start_args "$@"
    local name="$START_NAME" cwd="$START_CWD"
    local dir="$JOBS_DIR/$name" runtime="$RUNTIME_ROOT/$name"
    reject_reaped_path "POKER_JOBS_DIR" "$JOBS_DIR"
    reject_reaped_path "POKER_JOB_RUNTIME_DIR" "$RUNTIME_ROOT"
    reject_job_cwd "$cwd"
    if [[ -d "$dir" ]]; then
        read -r state rc pid <<<"$(job_state "$dir")"
        if [[ "$state" == "running" ]]; then
            echo "$name: already running (pid $pid); not starting a second copy"; return 0
        fi
    fi
    local lport; lport="$(llama_port_of "${START_CMD[@]}")"
    if [[ -n "$lport" ]] && port_serving "$lport"; then
        echo "$name: llama-server already serving on :$lport; not starting a second one"; return 0
    fi

    bootout_exact "$name"
    tmux kill-session -t "poker-job-$name" 2>/dev/null || true
    rm -rf "$dir" "$runtime"
    write_job_files "$name" "$cwd" "$dir" "$runtime" "${START_CMD[@]}"
    mirror_location "$name" "$dir"
    date +%s > "$dir/submitted"
    : > "$dir/job.log"

    local target; target="$(service_target "$name")"
    launchctl enable "$target" 2>/dev/null || true
    if launchctl bootstrap "gui/$(uid_of)" "$runtime/job.plist" 2>"$dir/submit.err"; then
        echo launchd > "$dir/launcher"
        echo "$name: bootstrapped $target (logs: $dir/job.log)"
    else
        command -v tmux >/dev/null 2>&1 || die "launchctl bootstrap failed ($(cat "$dir/submit.err")) and tmux is unavailable"
        tmux new-session -d -s "poker-job-$name" -c "$runtime" "/bin/bash $(printf '%q' "$runtime/run.sh")" \
            || die "tmux fallback failed"
        echo tmux > "$dir/launcher"
        echo "$name: launched in tmux session poker-job-$name (logs: $dir/job.log)"
    fi
}

cmd_plist() {
    # Test hook: write the plist and wrapper, do not bootstrap.
    parse_start_args "$@"
    local name="$START_NAME" cwd="$START_CWD"
    local dir="$JOBS_DIR/$name" runtime="$RUNTIME_ROOT/$name"
    reject_reaped_path "POKER_JOBS_DIR" "$JOBS_DIR"
    reject_reaped_path "POKER_JOB_RUNTIME_DIR" "$RUNTIME_ROOT"
    reject_job_cwd "$cwd"
    rm -rf "$dir" "$runtime"
    write_job_files "$name" "$cwd" "$dir" "$runtime" "${START_CMD[@]}"
    cat "$runtime/job.plist"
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
    bootout_exact "$name"
    tmux kill-session -t "poker-job-$name" 2>/dev/null || true
    local runtime=""; [[ -f "$dir/runtime_dir" ]] && runtime="$(cat "$dir/runtime_dir")"
    if [[ "$pid" != "-" ]] && kill -0 "$pid" 2>/dev/null; then
        local cmd=""; cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
        # Recycled pids are left alone. Only the wrapper we started (its path is outside the worktree).
        if [[ -n "$runtime" && "$cmd" == *"$runtime"* ]]; then
            pkill -TERM -P "$pid" 2>/dev/null || true   # the job command, children of this pid only
            kill -TERM "$pid" 2>/dev/null || true
        fi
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
        _llama-port) llama_port_of "$@" ;;
        _state) job_state "$1" ;;
        _plist) cmd_plist "$@" ;;
        _service-target) valid_name "${1:-}" || die "invalid or missing NAME"; service_target "$1" ;;
        _defaults) printf 'cwd=%s\njobs=%s\nruntime=%s\n' "$(default_cwd)" "$JOBS_DIR" "$RUNTIME_ROOT" ;;
        -h|--help|help|"") usage; [[ -n "$sub" ]] || return 2 ;;
        *) usage >&2; die "unknown subcommand: $sub" ;;
    esac
}
main "$@"
