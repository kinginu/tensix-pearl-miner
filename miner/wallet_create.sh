#!/bin/bash
# wallet_create.sh: creates a new mainnet wallet with the official oyster binary under $PEARL_WALLET_DIR, with a random
# passphrase. The seed and the passphrase go only to mode-600 files there; nothing secret is printed.
# PEARL_WALLET_DIR (required): an empty directory you control. OYSTER: path to oyster (default: upstream/bin/oyster).
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=${PEARL_WALLET_DIR:?set PEARL_WALLET_DIR to a new, private directory}
OYSTER=${OYSTER:-$ROOT/upstream/bin/oyster}
mkdir -p "$W"; chmod 700 "$W"
[ -e "$W/oyster/mainnet/wallet.db" ] && { echo "wallet already exists in $W/oyster; refusing"; exit 1; }
[ -e "$W/seed.txt" ] && { echo "$W/seed.txt exists; refusing"; exit 1; }
# 32 random bytes, base64url without padding
python3 -I -c 'import secrets,sys; sys.stdout.write(secrets.token_urlsafe(32))' > "$W/passphrase.txt"
python3 -I -c '
import json,sys
p=open(sys.argv[1]).read()
json.dump({"PrivatePassphrase": p}, open(sys.argv[2], "w"))' "$W/passphrase.txt" "$W/.create.json"
"$OYSTER" -A "$W/oyster" --createfromfile "$W/.create.json" > "$W/.create.out" 2> "$W/.create.err" || {
  rm -f "$W/.create.json"; echo "oyster --createfromfile failed (stderr in $W/.create.err)"; exit 1; }
rm -f "$W/.create.json"
# oyster prints the seed as its last stdout line; keep it only if it is 12 words.
python3 -I -c '
import sys
lines=[l.strip() for l in open(sys.argv[1]) if l.strip()]
s=lines[-1] if lines else ""
if len(s.split()) != 12: sys.exit("last stdout line is not 12 words")
open(sys.argv[2], "w").write(s + "\n")' "$W/.create.out" "$W/seed.txt"
rm -f "$W/.create.out"
chmod 600 "$W/seed.txt" "$W/passphrase.txt"
echo "seed words: $(wc -w < "$W/seed.txt")  passphrase chars: $(tr -d '\n' < "$W/passphrase.txt" | wc -c)"
ls -l "$W"
