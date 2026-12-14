#!/bin/sh
# Builds MLAgent.app (default: /Applications) from the Electron runtime plus this folder's
# GUI files. The app finds the Python checkout on its own: the one it was built from, or it
# asks once. Re-run after changing GUI code or upgrading electron.
set -e
cd "$(dirname "$0")"
APP="${1:-/Applications}/MLAgent.app"
npm run build:code
APP_VERSION=$(node -p 'require("./package.json").version')
rm -rf "$APP"
cp -R node_modules/electron/dist/Electron.app "$APP"
mkdir "$APP/Contents/Resources/app"
cp -R compiled replay.cjs replay.css replay.js production.cjs production.css production.js developer.cjs runtime.py index.html main.js preload.js renderer.js analysis.js features.js research.js workspace.js workspace.cjs agent.cjs agent.js agent.css experiments.js experiments.css evaluation.js evaluation.css studio.js studio.cjs studio.css theme.js chat-context.cjs style.css icon.svg fonts "$APP/Contents/Resources/app/"
node -e 'const fs = require("node:fs"); const pkg = require("./package.json"); fs.writeFileSync(process.argv[1], JSON.stringify({name: pkg.name, productName: "MLAgent", main: pkg.main, version: pkg.version}) + "\n");' "$APP/Contents/Resources/app/package.json"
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
