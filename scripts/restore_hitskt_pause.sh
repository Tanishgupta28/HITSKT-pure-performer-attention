#!/usr/bin/env bash
# Restore the private snapshot into a NEW staging directory, never a live checkout.
set -euo pipefail
umask 077
if [[ $# != 4 ]]; then
  echo "Usage: bash $0 PARTS_DIRECTORY RECOVERY_KEY NEW_DIRECTORY PARTS_SHA256" >&2
  exit 2
fi
parts=$(realpath "$1")
key=$(realpath "$2")
target=$(realpath -m "$3")
sums=$(realpath "$4")
[[ -d $parts && -s $key && -s $sums && ! -e $target && ! -L $target ]]
cd "$parts"
[[ $(grep -Ec '^[a-f0-9]{64}  [a-z]+[.]tar[.]gpg[.]part[0-9]{3}$' "$sums") == 336 ]]
[[ $(awk '{print $2}' "$sums" | LC_ALL=C sort -u | wc -l) == 336 && $(wc -l < "$sums") == 336 ]]
sha256sum --strict --check "$sums" --quiet
mkdir -m 700 "$target"
for group in project protocol active winners pilot stores environment data controls initial resumed historical; do
    mapfile -t names < <(awk -v prefix="$group.tar.gpg.part" 'index($2,prefix)==1 {print $2}' "$sums" | LC_ALL=C sort)
    [[ "${names[0]}" == "$group.tar.gpg.part000" ]]
    echo "Restoring $group"
    cat -- "${names[@]}" | gpg --batch --pinentry-mode loopback --passphrase-file "$key" --decrypt |
        tar -xf - --no-same-owner -C "$target"
done
echo "Restored the frozen snapshot under $target. Apply the pause commit from the separate Git bundle before resuming."
