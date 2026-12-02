#!/bin/bash
# Linux/CPU reproduction: pip `bpy` instead of Blender.app, reduced resolution + samples, then the original comp + encode.
# usage: bash src/render_cpu.sh [pct=33] [spp=10]
set -e
cd "$(dirname "$0")/.."
PCT=${1:-33}; SPP=${2:-10}
PY=.venv/bin/python
export KW_DEVICE=CPU KW_OCIO=$(ls $($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")/bpy/5.*/datafiles/colormanagement/config.ocio | head -1)
mkdir -p renders/final output
declare -A LEN=([1]=78 [2]=74 [3]=56 [4]=84 [5]=104 [6]=84)
for s in 5 3 4 2 6 1; do
  for try in 1 2 3; do
    $PY src/bpyrun.py src/rend.py -- $s renders/final/s$s $SPP $PCT 1-${LEN[$s]} exr 2>&1 | grep --line-buffered -E "FRAME|rror|Trace" || true
  done
done
$PY src/final.py renders/final renders/graded
(cd renders/.. && $PY src/qc.py) || true
ffmpeg -y -loglevel error -framerate 24 -i renders/graded/f_%04d.png -i audio/mix.wav \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -c:v libx264 -preset slow -crf 16 -tune grain \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -c:a aac -b:a 320k -movflags +faststart output/Keep_Warm_repro.mp4
echo ALL DONE
