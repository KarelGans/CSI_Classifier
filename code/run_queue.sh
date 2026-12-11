#!/bin/bash
# Sequential GPU job queue. Each line of jobs/<queue>.txt is a train.py argument string.
# Lines are consumed in order; append lines while it runs. Done lines move to jobs/<queue>.done
WS=/home/user1/CSI_Classifier
Q=${1:-main}
source $WS/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $WS/jobs $WS/logs
touch $WS/jobs/$Q.txt $WS/jobs/$Q.done
while true; do
  line=$(grep -v '^\s*$' $WS/jobs/$Q.txt | head -1)
  [ -z "$line" ] && { echo "queue $Q empty, exiting"; break; }
  # remove first non-empty line
  python3 -c "import sys;p='$WS/jobs/$Q.txt';L=open(p).read().splitlines();i=next(i for i,l in enumerate(L) if l.strip());del L[i];open(p,'w').write('\n'.join(L)+('\n' if L else ''))"
  name=$(echo "$line" | tr ' ' '_' | tr -d '-' | cut -c1-120)
  echo "$(date +%T) START $line"
  python $WS/code/train.py $line > $WS/logs/$name.log 2>&1
  echo "$(date +%T) END($?) $line" | tee -a $WS/jobs/$Q.done
  grep "^DONE" $WS/logs/$name.log
done
