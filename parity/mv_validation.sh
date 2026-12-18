#!/bin/bash
# Dev-only multi-view validation + benchmark suite for the hy3d CLI (Hunyuan3D-2mv turbo).
# Usage: parity/mv_validation.sh <hy3d binary> <mv weights dir> <testdata dir> <out dir>
# Runs sequentially (one model resident at a time on a 16 GB Mac); each run writes NDJSON.
set -u
H="$1"; W="$2"; T="$3"; O="$4"
mkdir -p "$O"
COMMON=(--weights "$W" --seed 12345 --octree 256 --json)

run() {  # name, args...
  local name="$1"; shift
  echo "=== $name"
  /usr/bin/time -l "$H" shape "$@" -o "$O/$name.glb" "${COMMON[@]}" > "$O/$name.ndjson" 2> "$O/$name.time"
  echo "exit=$?" >> "$O/$name.time"
  grep -E '"event":"(result|error|cancelled)"' "$O/$name.ndjson" | cut -c1-300
  grep -E "maximum resident|peak memory footprint|real" "$O/$name.time" | head -3
}

run v1_front        --front "$T/front.png"
run v2_front_back   --front "$T/front.png" --back "$T/back.png"
run v3_front_left_back --front "$T/front.png" --left "$T/left.png" --back "$T/back.png"
run v4_all          --front "$T/front.png" --left "$T/left.png" --back "$T/back.png" --right "$T/view_right.png"
# ablation: same images, left/right labels swapped (the model must react to view identity)
run v3_swapped_labels --front "$T/front.png" --right "$T/left.png" --back "$T/back.png"
# image sheet: shuffled 2x2 with OCR labels -> split -> generate
run sheet_2x2_ocr   --sheet "$T/sheet_2x2_labeled.png" --save-views "$O/sheet_2x2_views"
# memory modes (benchmark)
run v4_lowmem_on    --front "$T/front.png" --left "$T/left.png" --back "$T/back.png" --right "$T/view_right.png" --low-memory
run v4_lowmem_off   --front "$T/front.png" --left "$T/left.png" --back "$T/back.png" --right "$T/view_right.png" --no-auto-low-memory
run v4_q8           --front "$T/front.png" --left "$T/left.png" --back "$T/back.png" --right "$T/view_right.png" --quantize 8

# cancellation: SIGINT 25 s into a run -> expect exit 130 + {"event":"cancelled"} and no output file
echo "=== cancel"
rm -f "$O/cancel.glb"
"$H" shape --front "$T/front.png" --back "$T/back.png" -o "$O/cancel.glb" "${COMMON[@]}" > "$O/cancel.ndjson" 2>&1 &
PID=$!
sleep 25; kill -INT $PID; wait $PID; echo "cancel exit=$?"
tail -2 "$O/cancel.ndjson" | cut -c1-200
[ -f "$O/cancel.glb" ] && echo "cancel: output file exists (unexpected)" || echo "cancel: no output file (ok)"

# error reporting: unlabeled sheet without --order -> exit 4 + sheet_order_needed
echo "=== sheet without order"
"$H" shape --sheet "$T/sheet_1x4_unlabeled.png" -o "$O/never.glb" "${COMMON[@]}" > "$O/sheet_noorder.ndjson" 2>/dev/null
echo "exit=$?"; cut -c1-200 "$O/sheet_noorder.ndjson"
echo "ALL DONE"
