#!/bin/bash
# Kodiak: pull the project without git refusing. Results made here are copied to the Mac and committed there, so on
# the next pull git finds untracked copies of files it wants to create, and stops ("untracked working tree files
# would be overwritten by merge"). This finds exactly those files: a copy identical to the committed one is removed
# (the pull puts back the same file); a copy that differs is moved to ~/kodiak_pull_backup/<date>/ under the same path,
# so nothing made here is lost. Then it pulls (fast-forward only: nothing is ever committed on Kodiak).
# Usage, from the project folder on Kodiak: bash kodiak/pull.sh
set -e
cd "$(git rev-parse --show-toplevel)"
git fetch origin
UP=$(git rev-parse --abbrev-ref --symbolic-full-name @{u} 2>/dev/null || echo origin/main)
BACKUP=~/kodiak_pull_backup/$(date +%Y%m%d_%H%M%S)
same=0; moved=0
while IFS= read -r f; do
  git cat-file -e "$UP:$f" 2>/dev/null || continue
  if [ "$(git hash-object -- "$f")" = "$(git rev-parse "$UP:$f")" ]; then
    rm -- "$f"; same=$((same + 1))
  else
    mkdir -p "$BACKUP/$(dirname "$f")"; mv -- "$f" "$BACKUP/$f"; moved=$((moved + 1))
    echo "  differs from the committed version, moved: $BACKUP/$f"
  fi
done < <(git ls-files --others --exclude-standard)
echo "files in the way of the pull: $same identical (removed), $moved different (moved to $BACKUP)"
git pull --ff-only
