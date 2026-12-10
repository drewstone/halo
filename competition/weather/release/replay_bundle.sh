#!/usr/bin/env bash
# Installed as reproduce.sh at the root of the self-contained release archive.
set -euo pipefail

release_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
python=${PYTHON:-python3}
judge="$release_dir/dataset/judge/december-primary-clean-scorer.tar.gz"
judge_url=$("$python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())' "$judge")

"$python" "$release_dir/tools/run_command.py" \
  --url "$judge_url" \
  --sha256 43697413207e54049d2ff1ee8df58f2ba5016dbf4922574179d872dbd6a509d3 \
  --model "$release_dir/model" --compare-with "$release_dir/base-model" --workers 3 |
  env -u BASH_ENV bash --noprofile --norc -eu
