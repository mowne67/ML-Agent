#!/bin/sh
# Packages the Electron runtime plus this folder's GUI files.
# macOS: MLAgent.app (default: /Applications). Built here, it uses this checkout.
# Linux: MLAgent-<version>-linux-<arch>.deb and .tar.gz (default: ../dist).
# On another computer the app offers to set up its own copy of the Python engine, which it carries
# along with uv. Re-run after changing GUI code, the engine or electron.
set -e
cd "$(dirname "$0")"
npm run build:code
node node_modules/electron/install.js   # npm ci leaves the runtime out until it is first needed
APP_VERSION=$(node -p 'require("./package.json").version')
if [ "$(uname)" = Darwin ]; then
  APP="${1:-/Applications}/MLAgent.app"
  RESOURCES="$APP/Contents/Resources"
  rm -rf "$APP"
  cp -R node_modules/electron/dist/Electron.app "$APP"
else
  OUT="${1:-../dist}"
  mkdir -p "$OUT"
  STAGE=$(mktemp -d)
  trap 'rm -rf "$STAGE"' EXIT
  chmod 755 "$STAGE"
  APP="$STAGE/opt/MLAgent"
  RESOURCES="$APP/resources"
  mkdir "$STAGE/opt"
  cp -R node_modules/electron/dist "$APP"
  mv "$APP/electron" "$APP/mlagent"
fi
mkdir "$RESOURCES/app"
cp -R compiled setup.cjs engines.cjs update.cjs replay.cjs replay.css replay.js production.cjs production.css production.js developer.cjs runtime.py index.html main.js preload.js renderer.js analysis.js features.js research.js composer.js follow.js workspace.js settings.js workspace.cjs journal.cjs agent.cjs agent.js agent.css network.js experiments.js experiments.css evaluation.js evaluation.css studio.js studio.cjs studio.css theme.js themes.cjs chat-context.cjs connections.cjs keys.cjs style.css icon.svg fonts "$RESOURCES/app/"
node -e 'const fs = require("node:fs"); const pkg = require("./package.json"); fs.writeFileSync(process.argv[1], JSON.stringify({name: pkg.name, productName: "MLAgent", desktopName: "mlagent.desktop", main: pkg.main, version: pkg.version}) + "\n");' "$RESOURCES/app/package.json"
ENGINE="$RESOURCES/engine"
if UV=$(command -v uv); then
  mkdir -p "$ENGINE/docs"
  cp -R ../mlagent ../pyproject.toml ../uv.lock "$ENGINE/"
  cp -R ../docs/guide.md ../docs/skills "$ENGINE/docs/"
  find "$ENGINE" -name __pycache__ -prune -exec rm -rf {} +
  cp -L "$UV" "$ENGINE/uv" && chmod 755 "$ENGINE/uv"
else
  echo "uv was not found, so this build needs a source checkout on every computer." >&2
fi

if [ "$(uname)" != Darwin ]; then
  NAME="MLAgent-$APP_VERSION-linux-$(node -p process.arch)"
  chmod -R u=rwX,go=rX "$STAGE/opt"
  tar -C "$STAGE/opt" --owner=0 --group=0 -czf "$OUT/$NAME.tar.gz" MLAgent
  # Ubuntu 24.04 blocks the sandbox Chromium sets up by itself, so the installed helper needs its setuid bit.
  chmod 4755 "$APP/chrome-sandbox"
  mkdir -p "$STAGE/DEBIAN" "$STAGE/usr/share/applications" "$STAGE/usr/share/icons/hicolor/scalable/apps"
  cp icon.svg "$STAGE/usr/share/icons/hicolor/scalable/apps/mlagent.svg"
  # The windows carry this name, which is how a desktop finds their icon.
  cat > "$STAGE/usr/share/applications/mlagent.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=MLAgent
Comment=Agentic AutoML for tables
Exec=/opt/MLAgent/mlagent
Icon=mlagent
Categories=Science;
StartupWMClass=mlagent
DESKTOP
  # The t64 names come first because Ubuntu 24.04 also offers an incompatible libasound2.
  # libgomp1 serves LightGBM, procps has pgrep, and libglib2.0-bin has the gio command that moves runs to the Trash.
  cat > "$STAGE/DEBIAN/control" <<CONTROL
Package: mlagent
Version: $APP_VERSION
Architecture: $(dpkg --print-architecture)
Maintainer: mowne67 <mowne67@users.noreply.github.com>
Homepage: https://github.com/mowne67/ML-Agent
Installed-Size: $(du -sk "$STAGE/opt" | cut -f1)
Depends: libgtk-3-0t64 | libgtk-3-0, libnss3, libasound2t64 | libasound2, libgbm1, libxss1, libxtst6, libatspi2.0-0t64 | libatspi2.0-0, libnotify4, libsecret-1-0, libgomp1, libglib2.0-bin, procps, xdg-utils, ca-certificates
Section: science
Priority: optional
Description: Agentic AutoML for tables
 The planner proposes experiments and deterministic code picks the winner.
CONTROL
  dpkg-deb -Zxz --root-owner-group --build "$STAGE" "$OUT/$NAME.deb"
  echo "Built $OUT/$NAME.deb and $NAME.tar.gz"
  exit
fi

cp icon.icns "$RESOURCES/electron.icns"
for key in CFBundleName CFBundleDisplayName; do plutil -replace $key -string MLAgent "$APP/Contents/Info.plist"; done
plutil -replace CFBundleShortVersionString -string "$APP_VERSION" "$APP/Contents/Info.plist"
plutil -replace CFBundleVersion -string "$APP_VERSION" "$APP/Contents/Info.plist"
plutil -replace CFBundleIdentifier -string local.mlagent.gui "$APP/Contents/Info.plist"
codesign --force --deep --sign - "$APP" 2>/dev/null
touch "$APP"
# Remember this checkout so the local build never has to ask.
mkdir -p "$HOME/Library/Application Support/MLAgent"
(cd .. && pwd) > "$HOME/Library/Application Support/MLAgent/checkout.txt"
echo "Built $APP"
