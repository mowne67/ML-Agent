#!/bin/sh
# Builds MLAgent.app (default: /Applications) from the Electron runtime plus this folder's
# GUI files. The app finds the Python checkout on its own: the one it was built from, or it
# asks once. Re-run after changing GUI code or upgrading electron.
set -e
cd "$(dirname "$0")"
APP="${1:-/Applications}/MLAgent.app"
rm -rf "$APP"
cp -R node_modules/electron/dist/Electron.app "$APP"
mkdir "$APP/Contents/Resources/app"
cp -R index.html main.js preload.js renderer.js style.css icon.svg "$APP/Contents/Resources/app/"
echo '{"name": "mlagent-gui", "productName": "MLAgent", "main": "main.js"}' > "$APP/Contents/Resources/app/package.json"
cp icon.icns "$APP/Contents/Resources/electron.icns"
for key in CFBundleName CFBundleDisplayName; do plutil -replace $key -string MLAgent "$APP/Contents/Info.plist"; done
plutil -replace CFBundleIdentifier -string local.mlagent.gui "$APP/Contents/Info.plist"
codesign --force --deep --sign - "$APP" 2>/dev/null
touch "$APP"
# Remember this checkout so the local build never has to ask.
mkdir -p "$HOME/Library/Application Support/MLAgent"
(cd .. && pwd) > "$HOME/Library/Application Support/MLAgent/checkout.txt"
echo "Built $APP"
