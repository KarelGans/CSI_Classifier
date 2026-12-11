#!/bin/bash
# Refresh LEADERBOARD.md every 60 s while any training job runs or is queued; then a final refresh and exit.
WS=/home/user1/CSI_Classifier
source $WS/env.sh
while pgrep -f "$WS/code/train.py" >/dev/null || grep -q '[^[:space:]]' $WS/jobs/par.txt 2>/dev/null; do
  python $WS/code/leaderboard.py 2>>$WS/logs/leaderboard_errors.log
  sleep 60
done
python $WS/code/leaderboard.py
