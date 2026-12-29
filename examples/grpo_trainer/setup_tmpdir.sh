# Per-run TMPDIR on local disk. Source it from a run_*.sh after TIMESTAMP is set (and after any
# nohup re-exec, so the exiting launcher's trap does not delete the child's TMPDIR):
#     source "$(dirname "$0")/setup_tmpdir.sh"
# Run it directly (bash examples/grpo_trainer/setup_tmpdir.sh) to only sweep stale dirs;
# add SHM_SWEEP_DRY_RUN=1 to list them instead of deleting.
#
# /home is a JuiceFS network FS; mmap'ed files served from it can SIGBUS. Put all temp files
# (Ray session dir, and fast_downward's libdownward.so copies -- its load_lib() in site-packages is
# patched to copy into $TMPDIR) on local tmpfs instead. Set TMP_BASE to use another local dir.
# Keep this path short: Ray puts unix sockets under $TMPDIR/ray/session_<ts>_<pid>/sockets/,
# and AF_UNIX paths are capped at 107 bytes (e.g. dash_MetricsHead fails otherwise).
#
# The EXIT trap removes the directory on normal shell exit, but does not fire on kill -9 / OOM kill,
# so every launch also removes dirs left by earlier runs that no live process uses any more.

TMP_BASE=${TMP_BASE:-/tmp}

# Top-level dirs under /dev/shm or $TMP_BASE that a live process (of ours) still uses: as its TMPDIR,
# through an mmap'ed file (e.g. a loaded libdownward.so), an open fd, or its cwd.
_tmp_dirs_in_use() {
    {
        cat /proc/[0-9]*/environ 2>/dev/null | tr '\0' '\n' | sed -n 's/^TMPDIR=//p'
        cat /proc/[0-9]*/maps 2>/dev/null | awk '{print $6}'
        find /proc/[0-9]*/fd /proc/[0-9]*/cwd -maxdepth 1 -type l -printf '%l\n' 2>/dev/null
    } | grep -oE "^($TMP_BASE|/dev/shm)/[^/]+" | sort -u
}

# Candidates: ${USER}_<timestamp> = TMPDIRs of earlier launches; tmp*/libdownward.so = fast_downward
# copies made directly under /dev/shm (TMPDIR unset or not local). -mmin +10 skips dirs a concurrent
# launch has just created and not started using yet.
_stale_tmp_dirs() {
    {
        find "$TMP_BASE" -maxdepth 1 -mindepth 1 -type d -user "$USER" -name "${USER}_[0-9]*" -mmin +10
        find /dev/shm -mindepth 2 -maxdepth 2 -user "$USER" -path '/dev/shm/tmp*/libdownward.so' -mmin +10 -printf '%h\n'
    } 2>/dev/null | sort -u | grep -vxF -f <(_tmp_dirs_in_use)
}

_sweep_stale_tmp_dirs() {
    local d n=0
    # Process substitution, not a here-string: bash writes here-strings to a file in $TMPDIR, which
    # may still be on JuiceFS here and makes a per-dir lookup take ~0.1s.
    while read -r d; do
        if [ -n "$SHM_SWEEP_DRY_RUN" ]; then echo "would remove $d"; else rm -rf "$d"; fi
        n=$((n + 1))
    done < <(_stale_tmp_dirs)
    echo "[setup_tmpdir] $n stale temp dirs $([ -n "$SHM_SWEEP_DRY_RUN" ] && echo found || echo removed)" >&2
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    _sweep_stale_tmp_dirs
    exit 0
fi

# The run scripts use `set -x`; don't trace the sweep loop.
{ _xtrace_state=$(set +o | grep xtrace); set +x; } 2>/dev/null
_sweep_stale_tmp_dirs
eval "$_xtrace_state"

export TMPDIR="$TMP_BASE/${USER}_${TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
