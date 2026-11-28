#!/usr/bin/env bash
# Downloads the Mixamo character and animation clips used by index.html into assets/.
# They come from the Hugging Face dataset Leeoo/mixamo-rigs-clips and are not committed to git
# (Adobe's Mixamo terms allow using them in your own videos, not redistributing the raw files).
set -euo pipefail
cd "$(dirname "$0")"
BASE=https://huggingface.co/datasets/Leeoo/mixamo-rigs-clips/resolve/main
mkdir -p assets/anim
curl -fL -o assets/Adam.glb "$BASE/char/Adam.glb"
for a in Idle Walking Running Running_To_Stop Surprised Look_Around Nervously_Look_Around Standing_Yell \
         Sad_Idle Looking Standing_Idle_02_Looking Kneeling_Down Texting_While_Standing; do
  curl -fL -o "assets/anim/$a.glb" "$BASE/anim/$a.glb"
done
