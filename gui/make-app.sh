#!/bin/sh
# Builds MLAgent.app (default: /Applications) from the Electron runtime plus this folder's
# GUI files. Built here, it uses this checkout. On another Mac it offers to set up its own copy
# of the Python engine, which it carries along with uv. Re-run after changing GUI code, the
# engine or electron.
set -e
cd "$(dirname "$0")"
APP="${1:-/Applications}/MLAgent.app"
npm run build:code
APP_VERSION=$(node -p 'require("./package.json").version')
rm -rf "$APP"
cp -R node_modules/electron/dist/Electron.app "$APP"
mkdir "$APP/Contents/Resources/app"
cp -R compiled setup.cjs update.cjs replay.cjs replay.css replay.js production.cjs production.css production.js developer.cjs runtime.py index.html main.js preload.js renderer.js analysis.js features.js research.js workspace.js workspace.cjs agent.cjs agent.js agent.css experiments.js experiments.css evaluation.js evaluation.css studio.js studio.cjs studio.css theme.js chat-context.cjs style.css icon.svg fonts "$APP/Contents/Resources/app/"
node -e 'const fs = require("node:fs"); const pkg = require("./package.json"); fs.writeFileSync(process.argv[1], JSON.stringify({name: pkg.name, productName: "MLAgent", main: pkg.main, version: pkg.version}) + "\n");' "$APP/Contents/Resources/app/package.json"
ENGINE="$APP/Contents/Resources/engine"
if UV=$(command -v uv); then
  mkdir -p "$ENGINE/docs"
  cp -R ../mlagent ../pyproject.toml ../uv.lock "$ENGINE/"
  cp ../docs/guide.md "$ENGINE/docs/"
  find "$ENGINE" -name __pycache__ -prune -exec rm -rf {} +
  cp -L "$UV" "$ENGINE/uv" && chmod 755 "$ENGINE/uv"
else
  echo "uv was not found, so this build needs a source checkout on every Mac." >&2
fi
cp icon.icns "$APP/Contents/Resources/electron.icns"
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
