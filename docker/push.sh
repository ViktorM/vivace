#!/usr/bin/env bash
# Tag the locally-built vivace:test image and push it to GHCR.
#
# Usage:
#   docker/push.sh v0.1.0                  # push :v0.1.0 and :<git-sha>
#   docker/push.sh v0.1.0 --latest         # also push :latest
#   docker/push.sh v0.1.0 --yes            # skip the question about a commit that is not public
#                                          #   (for unattended build && push chains)
#   docker/push.sh v0.1.0 --latest --yes
#   GH_USER=foo docker/push.sh v0.1.0      # different GitHub user
#
# Requires: vivace:test built with docker/build.sh, `docker login ghcr.io` already done.
# An image that was built in another way is refused: it may hold private files.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="${1:?Usage: $0 <version> [--latest] [--yes]  (e.g. $0 v0.1.0)}"
PUSH_LATEST=false
ASSUME_YES=false
for arg in "${@:2}"; do
    case "$arg" in
        --latest) PUSH_LATEST=true ;;
        --yes|-y) ASSUME_YES=true ;;
        *) echo "Unknown flag: $arg" >&2; exit 2 ;;
    esac
done

# GHCR image paths are lowercase-only, regardless of GitHub username casing.
# Force lowercase to survive env vars set for `docker login` (which is case-sensitive).
GH_USER="$(echo "${GH_USER:-viktorm}" | tr '[:upper:]' '[:lower:]')"
IMAGE="ghcr.io/${GH_USER}/vivace"

if ! docker image inspect vivace:test >/dev/null 2>&1; then
    echo "Error: vivace:test not found locally. Build it first:"
    echo "  docker/build.sh"
    exit 1
fi

# docker/build.sh writes the commit on the image, as a label.
# Without the label docker prints an empty line or "<no value>".
COMMIT=$(docker image inspect -f '{{index .Config.Labels "vivace.commit"}}' vivace:test || true)
if [[ ! "$COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Error: vivace:test was not built with docker/build.sh, so it may hold private files."
    echo "Build it again:"
    echo "  docker/build.sh"
    exit 1
fi
GITSHA=${COMMIT:0:7}
if [[ "$COMMIT" != "$(git rev-parse HEAD)" ]]; then
    echo "Note: the image holds commit ${GITSHA}, not the current one, $(git rev-parse --short HEAD)."
fi
if [[ -z "$(git branch -r --contains "$COMMIT" 2>/dev/null)" ]]; then
    echo "Warning: commit ${GITSHA} is on no branch of the remote. The push makes it public."
    if $ASSUME_YES; then
        echo "  --yes given, continuing anyway."
    else
        read -rp "Continue? [y/N] " ans
        [[ "$ans" == "y" || "$ans" == "Y" ]] || { echo "Aborted."; exit 1; }
    fi
fi

docker tag vivace:test "${IMAGE}:${VERSION}"
docker tag vivace:test "${IMAGE}:${GITSHA}"
$PUSH_LATEST && docker tag vivace:test "${IMAGE}:latest"

docker push "${IMAGE}:${VERSION}"
docker push "${IMAGE}:${GITSHA}"
$PUSH_LATEST && docker push "${IMAGE}:latest"

echo
echo "Pushed:"
echo "  ${IMAGE}:${VERSION}"
echo "  ${IMAGE}:${GITSHA}"
if $PUSH_LATEST; then echo "  ${IMAGE}:latest"; fi
