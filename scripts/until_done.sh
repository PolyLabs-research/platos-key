#!/bin/bash
# Run a command until it succeeds. The GPU libraries on this machine crash now
# and then (docs/decisions.md, D3); every long command here picks up where it
# stopped, so the cure is to start it again, after a pause for the driver.
#
#   scripts/until_done.sh LOG TRIES COMMAND...
log=$1; tries=$2; shift 2
for i in $(seq 1 "$tries"); do
  echo "start $i $(date -u +%H:%M:%S)" >> "$log"
  if "$@" >> "$log" 2>&1; then echo "done $(date -u +%H:%M:%S)" >> "$log"; exit 0; fi
  echo "died with $? $(date -u +%H:%M:%S)" >> "$log"
  sleep 30
done
echo "gave up after $tries tries $(date -u +%H:%M:%S)" >> "$log"
exit 1
