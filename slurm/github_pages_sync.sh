#!/bin/bash
# User, Nov 20: host the final results page (TETCN Final Overview) on GitHub Pages as well as on claude.ai (the Stanford
# web space, web.stanford.edu, no longer serves pages). Every 15 minutes this wraps results/final_overview.html (an
# artifact fragment) as a full document and force-pushes it as a single commit to the repository's main branch, so the
# history stays one commit. Push access: the repository's deploy key ~/.ssh/tetcn_pages_deploy (ssh host alias
# github-tetcn in ~/.ssh/config). Usage:
#   setsid nohup bash slurm/github_pages_sync.sh <owner>/<repo> >> logs/drivers/github_pages.out 2>&1 < /dev/null &
REPO=${1:?usage: github_pages_sync.sh owner/repo}
SRC=/home/users/azq/tetcn/results/final_overview.html
WORK=/home/users/azq/tetcn/pages_repo
OWNER=${REPO%%/*}
mkdir -p "$WORK"
cd "$WORK" || exit 1
while true; do
  if [ -f "$SRC" ]; then
    rm -rf .git
    git init -q -b main
    git config user.name "$OWNER"
    git config user.email "$OWNER@users.noreply.github.com"
    {
      printf '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
      printf '<meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="300"></head><body>\n'
      cat "$SRC"
      printf '\n</body></html>\n'
    } > index.html
    touch .nojekyll
    git add index.html .nojekyll
    git commit -q -m "TETCN final results, $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M %Z')"
    if git push -q -f "git@github-tetcn:$REPO.git" main 2>&1; then
      echo "$(date '+%F %T') pushed"
    else
      echo "$(date '+%F %T') push failed"
    fi
  fi
  sleep 900
done
