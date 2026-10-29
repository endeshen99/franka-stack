#!/usr/bin/env bash
# Keep the Meta Quest awake for teleop and prove it.
#
# oculus_reader reads the controller through the teleop APK over adb; the headset must stay awake even
# when nobody wears it. This sets the screen/sleep timeouts, keeps it on while plugged in, fakes the
# proximity sensor ("prox_close" = headset on a head), then checks dumpsys power for mWakefulness=Awake.
#
# Usage: scripts/quest_awake.sh [-s SERIAL]      (ADB=/path/to/adb overrides the binary)
# Exit codes: 0 awake, 1 no/ambiguous device or a failed adb command, 2 commands sent but not Awake.
set -u
ADB=${ADB:-adb}
SERIAL=""
while getopts "s:h" opt; do
    case $opt in
        s) SERIAL=$OPTARG ;;
        h) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "usage: $0 [-s SERIAL]" >&2; exit 1 ;;
    esac
done

if ! command -v "$ADB" >/dev/null 2>&1; then
    echo "quest_awake: adb not found ($ADB); install android-tools-adb or set ADB=" >&2
    exit 1
fi

echo "+ $ADB devices"
LIST=$("$ADB" devices 2>&1 | tr -d '\r')
echo "$LIST"
# rows after the header: "<serial>\t<state>"; only state "device" is usable
READY=$(printf '%s\n' "$LIST" | awk 'NR > 1 && NF >= 2 && $2 == "device" {print $1}')
OTHER=$(printf '%s\n' "$LIST" | awk 'NR > 1 && NF >= 2 && $2 != "device" {print $1 " (" $2 ")"}')
if [ -z "$READY" ]; then
    echo "quest_awake: FAIL - no device in state 'device'." >&2
    if [ -n "$OTHER" ]; then
        echo "quest_awake: listed but not usable: $OTHER" >&2
        echo "quest_awake: 'unauthorized' = accept the USB-debugging prompt in the headset; 'offline' = replug / adb kill-server" >&2
    else
        echo "quest_awake: nothing listed - USB cable, developer mode, or 'adb kill-server; adb start-server'" >&2
    fi
    exit 1
fi
if [ -z "$SERIAL" ]; then
    if [ "$(printf '%s\n' "$READY" | wc -l)" -gt 1 ]; then
        echo "quest_awake: FAIL - several devices ready, pick one with -s SERIAL:" >&2
        printf '%s\n' "$READY" >&2
        exit 1
    fi
    SERIAL=$READY
elif ! printf '%s\n' "$READY" | grep -qx -- "$SERIAL"; then
    echo "quest_awake: FAIL - $SERIAL is not among the ready devices: $(printf '%s ' $READY)" >&2
    exit 1
fi
echo "quest_awake: using device $SERIAL"

run() {
    echo "+ $ADB -s $SERIAL $*"
    OUT=$("$ADB" -s "$SERIAL" "$@" 2>&1)
    RC=$?
    OUT=${OUT//$'\r'/}
    [ -n "$OUT" ] && echo "$OUT" | sed 's/^/    /'
    if [ $RC -ne 0 ]; then
        echo "quest_awake: FAIL - adb exited $RC" >&2
        exit 1
    fi
}

run shell settings put system screen_off_timeout 1800000
run shell settings put global sleep_timeout -1
run shell settings put global stay_on_while_plugged_in 3
run shell am broadcast -a com.oculus.vrpowermanager.prox_close

echo "+ $ADB -s $SERIAL shell dumpsys power | grep mWakefulness"
WAKE=$("$ADB" -s "$SERIAL" shell dumpsys power 2>&1 | tr -d '\r' | grep -m1 'mWakefulness=')
echo "    ${WAKE:-<no mWakefulness line in dumpsys power>}"
case "$WAKE" in
    *mWakefulness=Awake*)
        echo "quest_awake: OK - headset is Awake"
        exit 0 ;;
    *)
        echo "quest_awake: FAIL - headset is not Awake (wanted mWakefulness=Awake). Put it on or press a controller" >&2
        echo "quest_awake: button, wait a second, then re-run this script." >&2
        exit 2 ;;
esac
