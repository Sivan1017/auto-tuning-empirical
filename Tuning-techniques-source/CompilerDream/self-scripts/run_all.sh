#!/bin/bash
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
CLASSIFY="$HERE/classify_final.sh"

SRC="${SRC:-compilerdream_data}"
DST="${DST:-time_compilerdream_data}"
DATASETS="${DATASETS:-formai codecontest angha objc}"
JOBS="${JOBS:-160}"
RESDIR="${RESDIR:-$DST/_results}"
export WORKROOT="${WORKROOT:-${TMPDIR:-/tmp}/bcfilter_work}"

mkdir -p "$DST" "$RESDIR" "$WORKROOT"
echo "[$(date +%H:%M:%S)] SRC=$SRC DST=$DST JOBS=$JOBS"

for d in $DATASETS; do
  echo "[$(date +%H:%M:%S)] 分类 $d ..."
  find "$SRC/$d" -name '*.bc' \
    | xargs -P "$JOBS" -I{} "$CLASSIFY" {} > "$RESDIR/full_$d.txt" 2>/dev/null
  echo "[$(date +%H:%M:%S)] $d 完成,状态分布:"
  cut -f1 "$RESDIR/full_$d.txt" | sort | uniq -c | sort -rn | sed 's/^/    /'
done

echo "[$(date +%H:%M:%S)] 复制 KEEP 文件并生成 manifest/metadata ..."
SUMMARY="$DST/_summary.txt"; : > "$SUMMARY"
for d in $DATASETS; do
  mkdir -p "$DST/$d"
  grep '^KEEP' "$RESDIR/full_$d.txt" | cut -f3 | xargs -r -P 16 -n 200 cp -t "$DST/$d/"
  grep '^KEEP' "$RESDIR/full_$d.txt" \
    | awk -F'\t' '{n=$3; sub(/.*\//,"",n); print $2"\t"n}' | sort -n > "$DST/${d}_manifest.tsv"
  python3 -c "import os,json; fs=sorted(x for x in os.listdir('$DST/$d') if x.endswith('.bc')); json.dump(fs, open('$DST/$d/metadata.json','w'))"
  echo "$d: KEEP=$(grep -c '^KEEP' "$RESDIR/full_$d.txt") / total=$(wc -l < "$RESDIR/full_$d.txt")" | tee -a "$SUMMARY"
done

echo "[$(date +%H:%M:%S)] 全部完成。KEEP 总数: $(cat "$DST"/*_manifest.tsv 2>/dev/null | wc -l)"
echo "==== 各状态汇总(全量)====" | tee -a "$SUMMARY"
cat "$RESDIR"/full_*.txt | cut -f1 | sed -E 's/RUN_RC[0-9]+/RUN_RCx/' | sort | uniq -c | sort -rn | tee -a "$SUMMARY"
