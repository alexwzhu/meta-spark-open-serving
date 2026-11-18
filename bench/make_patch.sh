#!/usr/bin/env bash
# Regenerate ~/serving/patch.diff from the `integration` branch and check it against RULES.md.
#   bench/make_patch.sh [ref] [out]  # ref defaults to `integration` (committed state, not the worktree);
#                                    # out defaults to ~/serving/patch.diff
# Writes to a temp file and replaces the output only when every check passes, so the patch on
# disk is always a valid one. Exits non-zero on any failure. No GPU, no okc, touches no worktree
# (the round-trip check uses a throwaway worktree under $TMPDIR, removed on exit).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/sglang"
STOCK_WT="$ROOT/wt/stock"
OUT="${2:-$ROOT/patch.diff}"
BASE="stock-v0.5.23"
REF="${1:-integration}"
SCOPE="python/sglang/"
MAX_BYTES=$((400 * 1000))   # "400 KB"; the stricter (decimal) reading
MAX_LINE=400
# Source files and JSON configs only.
EXT_OK='py|pyi|json|c|cc|cpp|h|hpp|cu|cuh|hip|inl|mu|muh|metal|s'

TMP="$(mktemp "$(dirname "$OUT")/.patch.diff.XXXXXX")" || { echo "FAIL  cannot write next to $OUT"; exit 2; }
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/make_patch.XXXXXX")"
cleanup() {
  git -C "$REPO" worktree remove --force "$SCRATCH/wt" >/dev/null 2>&1
  git -C "$REPO" worktree prune >/dev/null 2>&1
  rm -rf "$SCRATCH" "$TMP"
}
trap cleanup EXIT

fails=0
ok()   { printf 'PASS  %s\n' "$*"; }
bad()  { printf 'FAIL  %s\n' "$*"; fails=$((fails + 1)); }
note() { printf 'NOTE  %s\n' "$*"; }

base_sha="$(git -C "$REPO" rev-parse --verify -q "$BASE^{commit}")" || { echo "FAIL  no $BASE"; exit 2; }
ref_sha="$(git -C "$REPO" rev-parse --verify -q "$REF^{commit}")" || { echo "FAIL  no ref $REF"; exit 2; }
echo "base $BASE $base_sha"
echo "ref  $REF $ref_sha"

if [ "$REF" = integration ] && [ -n "$(git -C "$ROOT/wt/integration" status --porcelain 2>/dev/null)" ]; then
  note "wt/integration has uncommitted changes; they are NOT in the patch"
fi
stock_before="$(git -C "$STOCK_WT" rev-parse HEAD; git -C "$STOCK_WT" status --porcelain)"

gdiff() { git -C "$REPO" -c core.quotePath=false diff --no-renames --no-color --no-ext-diff "$@"; }

gdiff "$BASE" "$ref_sha" -- "$SCOPE" > "$TMP" || { echo "FAIL  git diff"; exit 2; }

# 1. non-empty, file list
bytes="$(stat -c %s "$TMP")"
if [ "$bytes" -gt 0 ]; then ok "non-empty ($bytes bytes)"; else bad "patch is empty"; fi
echo "files (added removed path):"
gdiff --numstat "$BASE" "$ref_sha" -- "$SCOPE" | sed 's/^/    /'
gdiff --shortstat "$BASE" "$ref_sha" -- "$SCOPE" | sed 's/^/   /'

# Changes outside the scope are dropped from the patch; say so.
outside="$(gdiff --name-only "$BASE" "$ref_sha" -- . ":(exclude)$SCOPE")"
[ -n "$outside" ] && note "$REF also changes files outside $SCOPE (not in patch): $(echo $outside)"

# 3. RULES.md limits
if [ "$bytes" -lt "$MAX_BYTES" ]; then ok "size $bytes < $MAX_BYTES bytes"; else bad "size $bytes >= $MAX_BYTES bytes"; fi

longest="$(awk '/^\+/ && !/^\+\+\+ / { n = length($0) - 1; if (n > m) { m = n; l = NR } } END { printf "%d %d", m + 0, l + 0 }' "$TMP")"
longest_len="${longest% *}"
if [ "$longest_len" -le "$MAX_LINE" ]; then ok "longest added line $longest_len chars (patch line ${longest#* }), limit $MAX_LINE"
else bad "added line of $longest_len chars at patch line ${longest#* } (limit $MAX_LINE)"; fi

paths="$(grep -E '^(---|\+\+\+) ' "$TMP" | sed -E 's/^(---|\+\+\+) //; s/\t.*$//' | grep -v '^/dev/null$' | sed -E 's#^[ab]/##' | sort -u)"
headers="$(grep -E '^diff --git ' "$TMP")"

x="$(echo "$headers" | grep -vE '^diff --git a/python/sglang/[^ ]+ b/python/sglang/[^ ]+$')"
y="$(echo "$paths" | grep -v '^python/sglang/')"
if [ -z "$x$y" ]; then ok "all paths are a/python/sglang/... b/python/sglang/..."; else bad "paths outside python/sglang/: $x $y"; fi

x="$(echo "$paths" | grep '^python/sglang/srt/model_loader/')"
if [ -z "$x" ]; then ok "nothing under python/sglang/srt/model_loader/"; else bad "touches model_loader: $x"; fi

x="$(echo "$paths" | grep -vE "\.($EXT_OK)\$")"
if [ -z "$x" ]; then ok "only source files and JSON configs"; else bad "not a source/JSON file: $x"; fi

x="$(grep -nE '^(rename (from|to) |copy (from|to) |similarity index )' "$TMP")"
st="$(gdiff -M --name-status "$BASE" "$ref_sha" -- "$SCOPE" | grep -E '^[RC]')"
if [ -z "$x" ] && [ -z "$st" ]; then ok "no renames"
elif [ -z "$x" ]; then bad "rename detected (shows as delete+add in patch): $st"
else bad "rename headers: $x"; fi

x="$(grep -nE '^(GIT binary patch|Binary files .* differ)' "$TMP")"
nb="$(gdiff --numstat "$BASE" "$ref_sha" -- "$SCOPE" | grep -cP '^-\t-\t')"
if [ -z "$x" ] && [ "$nb" -eq 0 ]; then ok "no binary hunks"; else bad "binary changes: $x ($nb binary files)"; fi

x="$(grep -nE '^(old mode|new mode|new file mode 1[02]0000|new file mode 100755|deleted file mode 120000)' "$TMP")"
if [ -z "$x" ]; then ok "no mode changes, symlinks or new executables"; else bad "mode/symlink changes: $x"; fi

# 2. applies to stock (check only; wt/stock is never modified)
if err="$(git -C "$STOCK_WT" apply --check "$TMP" 2>&1)"; then ok "git apply --check on wt/stock"; else bad "git apply --check on wt/stock: $err"; fi

# Round trip: apply in a throwaway stock worktree, tree must equal $REF under python/sglang.
if git -C "$REPO" worktree add -q --detach "$SCRATCH/wt" "$BASE" >/dev/null 2>&1 \
   && err="$(git -C "$SCRATCH/wt" apply --index "$TMP" 2>&1)"; then
  d="$(git -C "$SCRATCH/wt" diff --cached --stat "$ref_sha" -- "$SCOPE")"
  o="$(git -C "$SCRATCH/wt" diff --cached --name-only "$BASE" -- . ":(exclude)$SCOPE")"
  if [ -z "$d" ] && [ -z "$o" ]; then ok "stock + patch == $REF under $SCOPE (throwaway worktree)"
  else bad "stock + patch differs from $REF: $d $o"; fi
else
  bad "throwaway apply failed: ${err:-worktree add failed}"
fi

stock_after="$(git -C "$STOCK_WT" rev-parse HEAD; git -C "$STOCK_WT" status --porcelain)"
if [ "$stock_before" = "$stock_after" ] && [ "$(git -C "$STOCK_WT" rev-parse HEAD)" = "$base_sha" ] \
   && [ -z "$(git -C "$STOCK_WT" status --porcelain)" ]; then ok "wt/stock untouched and clean at $BASE"
else bad "wt/stock is not clean at $BASE"; fi

if [ "$fails" -ne 0 ]; then
  echo "RESULT: $fails check(s) failed; $OUT left unchanged"
  exit 1
fi
chmod 644 "$TMP"
mv -f "$TMP" "$OUT" || { echo "FAIL  could not replace $OUT"; exit 2; }
echo "RESULT: all checks passed; wrote $OUT ($bytes bytes, sha256 $(sha256sum "$OUT" | cut -c1-16)) from $REF $ref_sha"
