#!/usr/bin/env bash
# Resume the experiment processes paused with SIGSTOP. Screening (67413) is resumed separately
# by a watcher once the salmon run finishes, so the two don't fight for memory.
for p in 21206 71842 88798; do kill -CONT "$p" 2>/dev/null && echo "resumed $p"; done
