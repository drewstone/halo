#!/usr/bin/env bash
# Installed as reproduce.sh at the root of the self-contained release archive.
set -euo pipefail

release_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
python=${PYTHON:-python3}
judge_dir="$release_dir/dataset/judge"
file_url() {
  "$python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())' "$1"
}

case "${1-}" in
  "") driver=run_command.py; set -- --workers 3 ;;
  --retention)
    shift
    driver=run_retention_command.py
    set -- "$@" --story-url "$(file_url "$judge_dir/story_loss.py")" --workers 6
    ;;
  *) echo 'Usage: bash reproduce.sh [--retention [--device cpu|cuda] [--validation-url URL]]' >&2; exit 2 ;;
esac

"$python" "$release_dir/tools/$driver" "$@" \
  --url "$(file_url "$judge_dir/december-primary-clean-scorer.tar.gz")" \
  --sha256 43697413207e54049d2ff1ee8df58f2ba5016dbf4922574179d872dbd6a509d3 \
  --model "$release_dir/model" --compare-with "$release_dir/base-model" |
  env -u BASH_ENV bash --noprofile --norc -eu
