#!/usr/bin/env bash
# Builds "Сделай себя" APK with plain Android SDK tools (no Gradle).
# Usage: ANDROID_SDK=/path/to/sdk ./build.sh   -> out/sdelai-sebya.apk
set -euo pipefail
cd "$(dirname "$0")"
SDK="${ANDROID_SDK:-${ANDROID_HOME:-$HOME/android-sdk}}"
BT="$SDK/build-tools/36.0.0"
JAR="$SDK/platforms/android-34/android.jar"
VERSION_CODE="${VERSION_CODE:-1}"
VERSION_NAME="${VERSION_NAME:-1.0}"

rm -rf build && mkdir -p build/classes build/dex out

"$BT/aapt2" compile --dir res -o build/res.zip
"$BT/aapt2" link -o build/base.apk -I "$JAR" --manifest AndroidManifest.xml -A assets \
  --min-sdk-version 24 --target-sdk-version 34 \
  --version-code "$VERSION_CODE" --version-name "$VERSION_NAME" build/res.zip

javac --release 8 -classpath "$JAR" -encoding UTF-8 -nowarn -Xlint:-options \
  -d build/classes $(find src -name '*.java')
"$BT/d8" --min-api 24 --lib "$JAR" --output build/dex $(find build/classes -name '*.class')
(cd build/dex && zip -q ../base.apk classes.dex)

"$BT/zipalign" -f -p 4 build/base.apk build/aligned.apk

KS="${KEYSTORE:-debug.keystore}"
if [ ! -f "$KS" ]; then
  keytool -genkeypair -keystore "$KS" -storepass android -keypass android -alias app \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Sdelai Sebya" >/dev/null 2>&1
fi
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
  --out out/sdelai-sebya.apk build/aligned.apk
"$BT/apksigner" verify out/sdelai-sebya.apk
echo "OK -> $(pwd)/out/sdelai-sebya.apk"
