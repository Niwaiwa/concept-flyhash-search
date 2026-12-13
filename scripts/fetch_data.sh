#!/usr/bin/env bash
# 評価に使う外部データを external/ に取ってくる（版は固定）。
set -euo pipefail
mkdir -p external && cd external
curl -sSL -o synonyms.txt \
  https://raw.githubusercontent.com/WorksApplications/SudachiDict/v20261015/src/main/text/synonyms.txt
echo "0b0c80c0505015fa6bd625b5f3b1ad4f5dcd15d4cf3e5215790ff86efe98a716  synonyms.txt" | sha256sum -c -
fetch() {  # $1=リポジトリ $2=コミット
  rm -rf "$1" && git init -q "$1" && cd "$1"
  git fetch -q --depth 1 "https://github.com/Niwaiwa/$1" "$2" && git checkout -q FETCH_HEAD && cd ..
}
fetch grounded-graphrag 641b208adb3d4c5c051b3914b7e7d224f65b1d72
fetch ja-en-hybrid-search 3d0eb20369db326aa722890b4d61bbfe6a1a6a2f
