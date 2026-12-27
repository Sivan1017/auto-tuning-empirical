#!/bin/bash
set -u
f="$1"
CLANGXX="${CLANGXX:-clang++-14}"
WORKROOT="${WORKROOT:-${TMPDIR:-/tmp}/bcfilter_work}"
RUN_WALL="${RUN_WALL:-5}"
mkdir -p "$WORKROOT"

STDIN_RE='@scanf|@__isoc99_scanf|@__isoc99_fscanf|@getchar|@gets|@stdin|@_ZSt3cin|@_ZSt4wcin|@_ZSt5wcin'

if llvm-dis -o - "$f" 2>/dev/null | grep -qE "$STDIN_RE"; then
  printf 'NEEDS_INPUT\t0\t%s\n' "$f"; exit 0
fi

tmp=$(mktemp -d "$WORKROOT/work.XXXXXX")
out="$tmp/a.out"

if ! timeout 40 "$CLANGXX" -no-pie -w "$f" -o "$out" -lm -lpthread >/dev/null 2>&1; then
  printf 'COMPILE_FAIL\t0\t%s\n' "$f"; rm -rf "$tmp"; exit 0
fi

start=$(date +%s%N)
( cd "$tmp"
  ulimit -t 8        2>/dev/null
  ulimit -v 2000000  2>/dev/null
  ulimit -f 100000   2>/dev/null
  timeout -s KILL "$RUN_WALL" "$out" </dev/null >/dev/null 2>&1 )
rc=$?
ms=$(( ($(date +%s%N) - start) / 1000000 ))
rm -rf "$tmp"

case $rc in
  0)        printf 'KEEP\t%s\t%s\n'      "$ms" "$f";;
  124|137)  printf 'RUN_HANG\t%s\t%s\n'  "$ms" "$f";;
  139)      printf 'RUN_SEGV\t%s\t%s\n'  "$ms" "$f";;
  *)        printf 'RUN_RC%s\t%s\t%s\n'  "$rc" "$ms" "$f";;
esac
