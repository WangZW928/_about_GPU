#!/usr/bin/env bash
# Clone independent repositories; preserve existing directories and local changes.
set -euo pipefail
root="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repos=(
  A-simply-CUDA-tutorial
  csc-CUDA-c
  cuda-samples
  LeetCUDA
  Programming-Massively-Parallel-Processors
  HPC-course-C-
  summerschool-csc-hpc
  tiny-gpu
  tiny-cuda-nn
)
for repo in "${repos[@]}"; do
  dest="$root/$repo"
  if [[ -e "$dest" || -L "$dest" ]]; then
    if [[ -d "$dest/.git" || -f "$dest/.git" ]]; then
      printf 'Keep existing repository: %s\n' "$repo"
    else
      printf 'Existing path is not an independent Git repository: %s\n' "$dest" >&2
      exit 1
    fi
  else
    git clone "https://github.com/WangZW928/$repo.git" "$dest"
  fi
done
