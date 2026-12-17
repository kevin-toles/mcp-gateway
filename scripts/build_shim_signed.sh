#!/bin/sh
# ETDI-1.0.3277 (AC-ETDI-1.0.486; OQ#153 "Stable signing identity"): build the HWC shim (shim-mcp-gateway) signed with
# one configured code-signing identity. macOS TCC keys its grants (removable-volume access) to the designated
# requirement, which for an ad-hoc build is a bare cdhash that changes on every rebuild. Signed with this identity plus
# a fixed identifier, the requirement is "identifier + certificate" and stays the same, so the user's Allow survives
# rebuilds.
#
# The identity is created once by the user (Keychain Access → Certificate Assistant → Create a Certificate:
# Self-Signed Root, Code Signing; then Trust → Code Signing: Always Trust). This script only lists identities; it
# never creates, exports or changes keys or keychain settings.
#
# Usage:
#   scripts/build_shim_signed.sh               build the release shim (CARGO_TARGET_DIR honoured), sign, check
#   scripts/build_shim_signed.sh sign <path>   sign and check an existing binary the same way
# Setting: SHIM_SIGNING_IDENTITY, the certificate's common name (default "POC Shim Code Signing").
set -eu

NAME="${SHIM_SIGNING_IDENTITY:-POC Shim Code Signing}"
IDENT="com.kevintoles.shim-mcp-gateway"
ROOT=$(cd "$(dirname "$0")/.." && pwd)

if ! security find-identity -v -p codesigning | grep -Fq "\"$NAME\""; then
    echo "build_shim_signed: no valid code-signing identity \"$NAME\" (SHIM_SIGNING_IDENTITY; create it and set" \
         "Code Signing to Always Trust, see the OQ#153 one-time steps); refusing to build or sign (no ad-hoc fallback)" >&2
    exit 3
fi

if [ "${1:-}" = sign ]; then
    BIN="${2:?usage: build_shim_signed.sh sign <path>}"
else
    TGT="${CARGO_TARGET_DIR:-$ROOT/target}"
    BIN="$TGT/release/shim-mcp-gateway"
    (cd "$ROOT" && cargo build --offline --release --bin shim-mcp-gateway)
fi

codesign --force --sign "$NAME" --identifier "$IDENT" "$BIN"
codesign --verify --strict "$BIN"

DR=$(codesign -d -r- "$BIN" 2>&1 | grep '^designated =>' || true)
case "$DR" in
    *"identifier \"$IDENT\""*"certificate "*"= H\""*) ;;
    *)
        echo "build_shim_signed: designated requirement is not identifier \"$IDENT\" plus a certificate: ${DR:-none}" >&2
        exit 4
        ;;
esac

echo "$DR"
echo "build_shim_signed: signed $BIN as \"$NAME\" ($IDENT)"
