#!/bin/sh
# Checks this checkout on Ubuntu in Docker, then leaves the .deb and .tar.gz in dist/.
#   sh tests/linux.sh          # this computer's architecture
#   sh tests/linux.sh amd64    # Intel and AMD, emulated on an Apple chip and much slower
# Logs and a screenshot of the installed app are in dist/linux-test. Give Docker at least 8 cores.
set -e
cd "$(dirname "$0")/.."
ARCH="${1:-$(docker version --format '{{.Server.Arch}}')}"
OUT="$PWD/dist/linux-test/$ARCH"
# Each checkout has its own images, so two can run at once without testing each other's code.
TAG="$ARCH-$(pwd | cksum | cut -d' ' -f1)"
rm -rf "$OUT" && mkdir -p "$OUT" && chmod 777 "$OUT"
# Tracked and new files only, so no runs, environments or secrets reach the image.
image() {
  target=$1; shift
  git ls-files -coz --exclude-standard | xargs -0 tar --format=ustar -cf - |
    docker build --quiet --platform "linux/$ARCH" -f tests/linux.Dockerfile --target "$target" "$@" -
}
image test -t "mlagent-test:$TAG"
image installed -t "mlagent-installed:$TAG"
image files -o dist

# Chromium's sandbox stays on; Docker's own filter would block it.
part() {
  name=$1 cores=$2 image=$3; shift 3
  if docker run --rm --init --platform "linux/$ARCH" --cpuset-cpus="$cores" --shm-size=512m --security-opt seccomp=unconfined \
    -v "$OUT:/out" "mlagent-$image:$TAG" "$@" > "$OUT/$name.log" 2>&1; then echo "ok    $name"
  else echo "FAIL  $name: see $OUT/$name.log"; touch "$OUT/failed"; fi
}
desktop() { part "$1" "$2" test dbus-run-session -- xvfb-run -a -s '-screen 0 1600x1000x24' gui/node_modules/electron/dist/electron "tests/$1-electron.cjs"; }
heavy='tests/test_loop.py tests/test_ensemble.py tests/test_smarter_search.py tests/test_developer.py'

# Four lanes of two cores each. The parts share nothing.
part python-loop 0-1 test uv run --frozen pytest -q tests/test_loop.py &
part python-ensemble 2-3 test uv run --frozen pytest -q tests/test_ensemble.py tests/test_developer.py &
part python-search 4-5 test uv run --frozen pytest -q tests/test_smarter_search.py &
{ part python-rest 6-7 test uv run --frozen pytest -q $(printf -- '--ignore=%s ' $heavy)
  part node 6-7 test sh -c 'node --test tests/*.test.cjs'; } &
wait
{ desktop replay 0-1; desktop production 0-1; } &
{ desktop workspace 2-3; desktop queue 2-3; } &
{ desktop developer 4-5; desktop training 4-5; } &
part installed 6-7 installed dbus-run-session -- xvfb-run -a -s '-screen 0 1600x1000x24' node /linux-installed.cjs &
wait
[ ! -e "$OUT/failed" ]
