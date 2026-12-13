#!/bin/bash
# User, Nov 20: host the final results page (TETCN Final Overview) on GitHub Pages as well as on claude.ai (the Stanford
# web space, web.stanford.edu, no longer serves pages). Every 15 minutes this wraps results/final_overview.html (an
# artifact fragment) as a full document and force-pushes it as a single commit to the repository's gh-pages branch, so
# that branch's history stays one commit. User, Dec 12: the page has its own branch (gh-pages) and the code lives on main
# (pushed from ~/tetcn/github); until then this loop overwrote main. GitHub Pages must be set to serve gh-pages
# (repository Settings -> Pages -> Branch). Push access: the repository's deploy key ~/.ssh/tetcn_pages_deploy (ssh host alias
# github-tetcn in ~/.ssh/config). Usage:
#   setsid nohup bash slurm/github_pages_sync.sh <owner>/<repo> >> logs/drivers/github_pages.out 2>&1 < /dev/null &
REPO=${1:?usage: github_pages_sync.sh owner/repo}
source "$(dirname "$(readlink -f "$0")")/env.sh"
SRC=$TETCN_HOME/results/final_overview.html
WORK=$TETCN_HOME/pages_repo
OWNER=${REPO%%/*}
mkdir -p "$WORK"
cd "$WORK" || exit 1
while true; do
  if [ -f "$SRC" ]; then
    rm -rf .git
    git init -q -b main || exit 1  # Never fall through to git commands that would act on the code checkout around this folder.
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
    if git push -q -f "git@github-tetcn:$REPO.git" main:gh-pages 2>&1; then
      echo "$(date '+%F %T') pushed"
    else
      echo "$(date '+%F %T') push failed"
    fi
  fi
  sleep 900
done
