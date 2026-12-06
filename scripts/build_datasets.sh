#!/usr/bin/env bash
# GEN=/path/to/generator bash scripts/build_datasets.sh ec3k
# bash scripts/build_datasets.sh wikipedia
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
WHAT=${*:-"ec3k wikipedia"}

for w in $WHAT; do
  case $w in
    ec3k)
      GEN=${GEN:-}
      if [ -z "$GEN" ] || [ ! -x "$GEN/bench_expand" ]; then
        echo "ec3k: set GEN to the directory of the compiled Greene generator (bench_expand not found in '${GEN}')"
        exit 1
      fi
      GEN=$(cd "$GEN" && pwd)
      dir=$ROOT/data/generated/ec3k
      mkdir -p "$dir"; rm -f "$dir"/*.edges "$dir"/*.comm "$dir"/*.stats
      cmd="bench_expand -seed 21111983 -s 10 -N 3000 -k 14 -maxk 28 -muw 0.6 -p 0 -minc 25 -maxc 300 -expand 1 -contract 1 -r 0.1"
      echo "== ec3k: $cmd"
      ( cd "$dir" && "$GEN/"$cmd > generate.log 2>&1 )
      rm -f "$dir"/*.stats
      echo "$cmd" > "$dir/PARAMS.txt"
      echo "   $(ls "$dir"/*.edges | wc -l) snapshots, $(cat "$dir"/*.edges | wc -l) edges -> $dir"
      ;;
    wikipedia)
      cd "$ROOT" && $PY scripts/prepare_wikipedia.py
      ;;
    *) echo "unknown dataset $w (ec3k | wikipedia)"; exit 1 ;;
  esac
done
