#!/usr/bin/env bash
set -euo pipefail
: "${ANDROID_NDK:?Set ANDROID_NDK to the NDK root}"
bindir=("$ANDROID_NDK"/toolchains/llvm/prebuilt/*/bin)
"$bindir/llvm-readelf" -h "$1" | grep 'Machine:.*AArch64'
"$bindir/llvm-readelf" -Ws "$1" | grep ' JNI_OnLoad$'
"$bindir/llvm-objdump" --mattr=+lse,+sve2,+sme,+sme2 -d --no-show-raw-insn "$1" | awk '
    /^[[:space:]]*[0-9a-f]+:/ {
        if (expected != "" && $2 != expected) {
            print "unexpected fallthrough after", last
            bad++
        }
        expected = ""
        if ($2 ~ /^((ld|st)(add|clr|eor|set|smax|smin|umax|umin)|swp|cas[p]?)(a|l|al)?(b|h)?$/) {
            if (prev != "cbz" || prevReg != "w16," || load != "ldrb" || loadReg != "w16," || page != "adrp") {
                print "unguarded LSE", $0
                bad++
            } else {
                guarded++
                expected = "ret"
            }
        }
        if ($2 ~ /^(rdsvl|smstart|smstop|addsvl|addspl)$/) {
            if (sme < 3) print "SME instruction", $0
            sme++
        }
        page = load
        load = prev
        loadReg = prevReg
        prev = $2
        prevReg = $3
        last = $0
    }
    END {
        print "guarded LSE:", guarded+0, "unguarded LSE:", bad+0, "SME instructions:", sme+0
        if (bad || sme || expected != "") exit 1
    }
'
