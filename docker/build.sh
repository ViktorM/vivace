#!/usr/bin/env bash
# Build vivace:test from the last commit, not from the folder you work in.
#
# Usage:
#   docker/build.sh                          # further options go to `docker build`
#   docker/build.sh --build-arg MAX_JOBS=4
#
# The Dockerfile copies everything in the folder it is given. A work folder also holds
# runs, private notes and branches that were never pushed, and .dockerignore lists only
# the ones somebody thought of. A fresh clone holds the commit and nothing else.
#
# The image gets the commit as a label. docker/push.sh pushes no image without it.
# `git pull` still works in the container: the clone's remote is the one of this repo.
set -euo pipefail
cd "$(dirname "$0")/.."

commit=$(git rev-parse HEAD)
remote=$(git config remote.origin.url) || { echo "Error: no remote called origin." >&2; exit 1; }
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Note: files that are changed or new and not committed will not be in the image."
fi

clone=$(mktemp -d)
trap 'rm -rf "$clone"' EXIT
git clone --quiet --depth 1 "file://$PWD" "$clone"
# The address of the remote, without a login or a token.
git -C "$clone" remote set-url origin "$(sed -E 's#^(https?://)[^/@]*@#\1#' <<< "$remote")"
# `git fetch` in the container gets every branch that was pushed, not only this one.
git -C "$clone" remote set-branches origin '*'
# The logs hold the path of this folder and your e-mail address.
rm -rf "$clone/.git/logs"

docker build -t vivace:test --label "vivace.commit=$commit" \
    -f "$clone/docker/Dockerfile" "$@" "$clone"
