#!/bin/bash
# Linux/CPU reproduction: pip `bpy` instead of Blender.app, reduced resolution + samples, then the original comp + encode.
# usage: bash src/render_cpu.sh [pct=33] [spp=10]          (KW_TAG=kitten renders the kitten variant from build_kitten/)
set -e
cd "$(dirname "$0")/.."
PCT=${1:-33}; SPP=${2:-10}
PY=.venv/bin/python
TAG=${KW_TAG:-}; SUF=${TAG:+_$TAG}
export KW_DEVICE=CPU KW_OCIO=$(ls $($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")/bpy/5.*/datafiles/colormanagement/config.ocio | head -1)
export KW_BUILD=$PWD/build$SUF
FIN=renders/final$SUF; GRD=renders/graded$SUF
MIX=audio/mix$SUF.wav; [ -f $MIX ] || MIX=audio/mix.wav
mkdir -p $FIN output
declare -A LEN=([1]=78 [2]=74 [3]=56 [4]=84 [5]=104 [6]=84)
for s in 5 3 4 2 6 1; do
  for try in 1 2 3; do
    $PY src/bpyrun.py src/rend.py -- $s $FIN/s$s $SPP $PCT 1-${LEN[$s]} exr 2>&1 | grep --line-buffered -E "FRAME|rror|Trace" || true
  done
done
$PY src/final.py $FIN $GRD
$PY src/qc.py $GRD || true
ffmpeg -y -loglevel error -framerate 24 -i $GRD/f_%04d.png -i $MIX \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -c:v libx264 -preset slow -crf 16 -tune grain \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -c:a aac -b:a 320k -movflags +faststart output/Keep_Warm$SUF.mp4
echo ALL DONE output/Keep_Warm$SUF.mp4
