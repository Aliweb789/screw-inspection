#!/usr/bin/env bash
# Smoke test: does the project still work on this machine? Takes about 1 minute. Run: ./check.sh
# Needs the data in data/ and the fitted model in results/models/ (both git-ignored). Missing files are reported as SKIP, not as a pass.
cd "$(dirname "$0")" || exit 1
PY=${PY:-.venv/bin/python}
export SSL_CERT_FILE=$($PY -c "import certifi;print(certifi.where())" 2>/dev/null)
pass=0; fail=0; skip=0
run() {  # run <name> <command...>
  name=$1; shift
  if out=$("$@" 2>&1); then echo "PASS  $name"; pass=$((pass+1))
  else echo "FAIL  $name"; echo "$out" | tail -8 | sed 's/^/        /'; fail=$((fail+1)); fi
}
need() { [ -e "$1" ] || { echo "SKIP  $2 (missing $1)"; skip=$((skip+1)); return 1; }; }

run "python + core imports" $PY -c "import torch, torchvision, numpy, sklearn, cv2, gradio; from src import patchcore, infer, eval"
run "metrics self-test (AUROC / pixel AUROC / PRO)" $PY src/eval.py
run "config has threshold_default" $PY -c "import json; d=json.load(open('results/m6_config.json')); assert 0.5 < d['threshold_default'] < 3, d"
if need data/mvtec_screw/screw/test "data-dependent checks" && need results/models/screw_L2_256.pt "model checks"; then
  run "data loader sees 320 train / 160 test (41 good)" $PY -c "
import sys; sys.path.insert(0,'src'); from data import list_split
tr=list_split('data/mvtec_screw/screw','train'); te=list_split('data/mvtec_screw/screw','test')
assert len(tr)==320 and len(te)==160 and sum(t[1]=='good' for t in te)==41, (len(tr),len(te))"
  run "demo self-test (runs both backends end to end)" $PY src/demo.py --selftest
  run "known answers: thread_top/000 scores 1.313 (+-0.01) > threshold; good/000 below" $PY -c "
import numpy as np, torch
from PIL import Image; from src.infer import Detector
d=Detector('mps' if torch.backends.mps.is_available() else 'cpu')
sc=lambda f: d(np.array(Image.open(f)))[2]
bad=sc('data/mvtec_screw/screw/test/thread_top/000.png'); good=sc('data/mvtec_screw/screw/test/good/000.png')
print('bad',bad,'good',good,'thr',d.threshold)
assert abs(bad-1.313)<0.01 and bad>d.threshold>good, (bad,good)"
fi
echo "---- $pass passed, $fail failed, $skip skipped"
[ $fail -eq 0 ]
