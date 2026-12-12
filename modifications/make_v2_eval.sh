#!/bin/bash
# Makes *_v2.py copies of three evaluation scripts that use our alpha rule. Originals are not changed.
cd ~/PETALface
for f in validation_hq/validate_hq_iqa.py validation_lq/validate_tinyface_iqa.py validation_ijb/eval_ijb_iqa.py; do
  g=${f%.py}_v2.py
  cp $f $g
  grep -q "^import pyiqa" $g || echo "WARNING: no line 'import pyiqa' in $g - tell Claude"
  sed -i 's/^def generate_alpha(/def generate_alpha_orig(/' $g
  sed -i '0,/^import pyiqa/s//import pyiqa\nfrom alpha_v2 import generate_alpha/' $g
  echo "== $g"; grep -n "alpha_v2\|def generate_alpha" $g
done
