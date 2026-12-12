#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
# ai repo root (colab -> anc1_slim -> research -> ai -> repo)
AI_ROOT="$(cd "$DIR/../../../.." && pwd)"
OUT="$DIR/upload_to_drive"
mkdir -p "$OUT"

CODE_ONLY=0
if [[ "${1:-}" == "--code-only" ]]; then
  CODE_ONLY=1
fi

echo "[1/3] Packing colab_code.zip and notebook..."
rm -f "$OUT/colab_code.zip"
(
  cd "$DIR"
  zip -q -r "$OUT/colab_code.zip" \
    colab_utils.py \
    train_stage1_coco.py \
    train_stage2_ppe.py \
    yamls/ANC1_Slim_coco80.yaml \
    yamls/ANC1_Slim_ppe6.yaml
)
cp -f "$DIR/ANC1_Slim_Colab_Pro_Standard_YOLO.ipynb" "$OUT/ANC1_Slim_Colab_Pro_Standard_YOLO.ipynb"

if [[ "$CODE_ONLY" -eq 1 ]]; then
  (cd "$OUT" && sha256sum colab_code.zip ANC1_Slim_Colab_Pro_Standard_YOLO.ipynb > SHA256SUMS.txt)
  ls -lh "$OUT"
  echo "PACK_CODE_ONLY_OK"
  exit 0
fi

echo "[2/3] Packing ppe_6class.tar (dereferencing raw symlinks, excluding raw/ and *.cache)..."
tar -chf "$OUT/ppe_6class.tar" \
  --exclude='*.cache' \
  --exclude='raw' \
  -C "$AI_ROOT/data" ppe_6class

echo "[3/3] Packing ppe_6class_4x3_trainval.tar (train+valid only, excluding *.cache and calib_576x768)..."
tar -cf "$OUT/ppe_6class_4x3_trainval.tar" \
  --exclude='*.cache' \
  --exclude='ppe_6class_4x3/calib_576x768' \
  --exclude='ppe_6class_4x3/test' \
  -C "$AI_ROOT/data" ppe_6class_4x3

(
  cd "$OUT"
  sha256sum colab_code.zip ANC1_Slim_Colab_Pro_Standard_YOLO.ipynb ppe_6class.tar ppe_6class_4x3_trainval.tar > SHA256SUMS.txt
)
ls -lh "$OUT"
echo "PACK_FULL_OK"
