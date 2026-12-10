#!/usr/bin/env bash
# Web clips for the project page, re-encoded from the recorded demo videos ([chase view | bird's-eye view], 960x1080
# each): chase view cropped to 4:3 and the middle strip of the bird's-eye view side by side, 800x432, plus a poster.
#   bash carla/viz/make_web_videos.sh <out_dir>
set -uo pipefail
WSP_ROOT=${WSP_ROOT:-/opt/wsp-drive}; B=$WSP_ROOT/data/sims/b2d; FF=${FFMPEG:-$WSP_ROOT/envs/lead/bin/ffmpeg}
OUT=${1:?out dir}; mkdir -p "$OUT"
VF="[0:v]split[a][b];[a]crop=960:720:0:290,scale=576:432[l];[b]crop=560:1080:1160:0,scale=224:432[r];[l][r]hstack=inputs=2,format=yuv420p"
one() {  # route  trial-group  tag
  local r=$1 g=$2 tag=$3 f="" c
  for s in "" _ne1 _ne2 _ne3 _ne4 _ne5; do   # the first recording that decodes (a crashed attempt leaves a broken file)
    c="$B/clean_trial_$g$s/$r/${r}_demo.mp4"; [ -f "$c" ] || continue
    nice -n 10 "$FF" -y -loglevel error -i "$c" -filter_complex "$VF" -c:v libx264 -preset slow -crf 30 -an -movflags +faststart "$OUT/${r}_$tag.mp4" 2>/dev/null && { f=$c; break; }
  done
  [ -n "$f" ] || { echo "missing $r $g"; return; }
  nice -n 10 "$FF" -y -loglevel error -ss "${4:-6}" -i "$OUT/${r}_$tag.mp4" -frames:v 1 -q:v 4 "$OUT/${r}_$tag.jpg"
  echo "$r $tag $(du -k "$OUT/${r}_$tag.mp4" | cut -f1) KB <- $f"
}
for r in S7_h_11 S7_h_05 S7_h_06 S7_h_01 S7_h_08 S7_h_10 S7_h_02; do one $r rec_base_F base; one $r rec_r3_F edit; done
one K_083 rec_r1_K base 15; one K_083 rec_r3_K edit 15
