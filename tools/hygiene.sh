#!/usr/bin/env bash
# tools/hygiene.sh: what a commit may publish (AGENTS.md section 9). No card, no SDK, a few seconds.
#
#   tools/hygiene.sh              every tracked file (what a clone publishes)
#   tools/hygiene.sh --staged     what `git commit` is about to add (the pre-commit hook, tools/githooks/)
#   tools/hygiene.sh --files f... the named files
#   tools/hygiene.sh --self-test  checks the checks against planted files in a scratch repository
#
# Fails (exit 1) on:
#   path     a path that never belongs in the repository: site and agent configuration (AGENTS.local.md, config.env,
#            .env*, .agents/, .mcp.json, .claude/settings.local.json), local checkouts and worktrees (oldsrc/, .worktrees/),
#            build trees (target/, build/, dist/)
#   secret   a secret-looking string: bearer tokens, provider API keys (Hugging Face, Anthropic, OpenAI, GitHub, GitLab,
#            Slack, Google, AWS), private keys, `password = "..."` literals. Reported as file:line and kind, never printed.
#   site     a value of one machine or network: a private IPv4 address, a /home/<user>/ or /mnt/<dir> path, a container
#            exec command, a full PCI address, a host name in a private DNS zone (.local, .lan, .internal, .home.arpa,
#            .localdomain), and the site's own names when GAUDIUM_HYGIENE_SITE_RE is set (below)
#   email    an e-mail address (example domains and noreply addresses excepted)
#   size     a file over HYGIENE_MAX_KB (default 2048)
#   build    build output, compiled kernels or recipes, model weights, logs and run droppings
# and, for every tracked file at once, when docs/code-map.md is out of date (tools/code-map writes it)
#
# The site's own names (host names, domains, user names, its mount points) are an extended regex in
# GAUDIUM_HYGIENE_SITE_RE, from the environment or from a `config.env` (gitignored) at the top of this checkout or of
# the main checkout of its repository. Unset or empty: that layer is skipped and the generic checks still run.
#
# Exceptions live in tools/hygiene.allow, one per line, each with its reason in a comment above it:
#   <check>:<path glob>     that check does not apply to those files (check = path|secret|site|email|size|build)
#   ip:<address glob>       a private address used as an example or a test value (e.g. ip:10.0.0.*)
#   host:<name glob>        a private-zone host name used as an example (a name with an "example" label always passes)
set -uo pipefail
export LC_ALL=C

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 2

usage() { sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

MODE=tracked; FILES=()
case ${1:-} in
  --staged) MODE=staged ;;
  --files) MODE=files; shift; FILES=("$@") ;;
  --self-test) MODE=selftest ;;
  "") ;;
  -h|--help) usage ;;
  *) echo "hygiene: unknown argument '$1'" >&2; usage ;;
esac

# ---------------------------------------------------------------------------------------------------------------
# --self-test: a scratch repository with one planted file per check (and clean look-alikes); every plant must fail
# and every look-alike must pass. Runs in CI next to the real check, so a broken pattern cannot pass silently. The
# plants are split by '' or "" so that this file itself passes the checks.
if [[ $MODE == selftest ]]; then
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$tmp/tools" && cp "${BASH_SOURCE[0]}" "$tmp/tools/hygiene.sh" && : > "$tmp/tools/hygiene.allow"
  git -C "$tmp" init -q
  fails=0
  expect() {  # expect <fail|pass> <file> <content> [check]: the content alone, checked as one file
    local want=$1 f=$2 body=$3 check=${4:-} out rc
    mkdir -p "$tmp/$(dirname "$f")"; printf '%s\n' "$body" > "$tmp/$f"
    out=$(cd "$tmp" && GAUDIUM_HYGIENE_SITE_RE='(^|[^a-z])(foundry|zork)([^a-z]|$)' HYGIENE_MAX_KB=1 \
      bash tools/hygiene.sh --files "$f" 2>&1); rc=$?
    rm -f "$tmp/$f"
    if [[ $want == fail && $rc -eq 0 ]] || [[ $want == pass && $rc -ne 0 ]]; then
      fails=1; echo "self-test: expected $want for $f: $(printf %q "$body")"; echo "$out" | sed 's/^/    /'
    elif [[ $want == fail && -n $check ]] && ! grep -q "FAIL $f ($check)" <<<"$out"; then
      fails=1; echo "self-test: $f failed, but not on the $check check:"; echo "$out" | sed 's/^/    /'
    fi
  }
  tok=$(printf 'hf_%s' "abcdefghijklmnopqrstuvwxyzABCDEFGH")         # assembled, so this file holds no token shape
  ghp=$(printf 'gh%s_%s' p "0123456789abcdefghijABCDEFGHIJ")
  pk=$(printf -- '-----BEGIN %s PRIVATE KEY-----' RSA)
  expect fail a.md "token $tok" secret
  expect fail a.rs "let t = \"$ghp\";" secret
  expect fail a.txt "$pk" secret
  expect fail a.py 'pass''word = "hunter22x"' secret
  expect fail a.sh "curl -H 'Authorization: Bea""rer abcdefghijklmnopqrstuvwxyz012345'" secret
  expect pass a.sh 'curl -H "Authorization: Bearer $KEY"'
  expect pass a.md 'Authorization: Bearer <key>'
  expect fail a.md 'served at http://10.1''.2.3:8080/' site
  expect fail a.md 'scp x 192.168''.7.40:/tmp' site
  expect fail a.md 'proxy 172.20''.0.9' site
  expect pass a.md 'not private: 110.1.2.3, 8.8.8.8, 172.32.0.1, 10.1.2'
  expect fail a.sh 'cd /ho''me/alice/models' site
  expect pass a.sh 'cd /home/user/models; HOME=/home/runner/'
  expect fail a.sh 'ls /mnt''/tank/models' site
  expect pass a.md 'mount it under /mnt/<dir>, e.g. /mnt/models'
  expect fail a.sh 'sudo pct'' exec 105 -- ls' site
  expect fail a.md 'card at 0000:4c'':00.0' site
  expect fail a.md 'ssh build''.lan' site
  expect fail a.md 'open https://box7''.local:8090/' site
  expect pass a.md 'serve on localhost; see example.com or https://gaudium.example.lan/'
  expect pass a.rs 'let a = l.local_addr(); if c.local[i] { x } match frame.local {'
  expect pass a.rs 'assert_eq!(c.local, vec![true]); f(x.internal, y);'
  expect fail a.md 'reach box8.stack''.local, then' site
  expect fail a.md 'The server is at 192.168''.7.40.' site
  expect fail a.md 'scp f box7''.lan:/tmp/' site
  expect fail a.md 'Connect to box7''.lan.' site
  expect fail a.md 'ssh box7''.lan, then run' site
  expect pass a.md 'see https://gaudium.example.lan/, then run'
  expect fail a.md 'scp gaudi''.lan:/mnt/models/x .' site
  expect fail a.md 'cp /home/user/a /ho''me/alice/b' site
  expect fail a.md 'card 0000:4c'':00.0 under /mnt/data' site
  expect fail a.sh "curl -H \"Authorization: Bearer \$T\" -d sk-proj-abcdefghij""klmnopqrstuvwxyz0123" secret
  expect fail a.md 'the foundry host' site
  expect pass a.md 'foundryman'
  expect fail a.rs '// mail me: someone@corp''.example-mail.com' email
  expect pass a.rs '// mail: someone@example.com, noreply@github.com'
  expect fail AGENTS.local.md 'x' path
  expect fail config.env 'X=1' path
  expect fail .agents/notes.md 'x' path
  expect fail weights.safetensors 'x' build
  expect fail build.log 'x' build
  expect fail k.o 'x' build
  expect fail big.txt "$(head -c 3000 /dev/zero | tr '\0' 'a')" size
  # an allow entry lifts exactly its check
  printf '# test value\nip:10.0.0.*\n# fixture\nsite:fixtures/*\n' > "$tmp/tools/hygiene.allow"
  expect pass a.md 'example 10.0.0.5'
  expect fail a.md 'example 10.0''.1.5' site
  expect pass fixtures/x.md 'path /ho''me/alice/x'
  expect fail fixtures/x.md "token $tok" secret
  [[ $fails == 0 ]] && echo "[hygiene] self-test OK" || echo "[hygiene] self-test FAILED"
  exit "$fails"
fi

# ---------------------------------------------------------------------------------------------------------------
case $MODE in
  tracked) mapfile -d '' FILES < <(git ls-files -z) ;;
  staged)  mapfile -d '' FILES < <(git diff --cached --name-only --diff-filter=ACMR -z) ;;
esac
[[ ${#FILES[@]} -gt 0 ]] || { echo "[hygiene] nothing to check"; exit 0; }

fail=0
bad() { fail=1; printf '[hygiene] FAIL %s (%s): %s\n' "$1" "$2" "$3"; }

ALLOW=(); [[ -f tools/hygiene.allow ]] && mapfile -t ALLOW < <(grep -v -E '^[[:space:]]*(#|$)' tools/hygiene.allow)
allowed() {  # allowed <check> <file>
  local g; for g in "${ALLOW[@]}"; do
    [[ $g == "$1":* ]] && [[ $2 == ${g#*:} ]] && return 0
  done; return 1; }
allowed_host() {
  local g; for g in "${ALLOW[@]}"; do [[ $g == host:* ]] && [[ $1 == ${g#host:} ]] && return 0; done; return 1; }
allowed_ip() {
  local g; for g in "${ALLOW[@]}"; do [[ $g == ip:* ]] && [[ $1 == ${g#ip:} ]] && return 0; done; return 1; }

# the site's own names: the environment, else config.env here or in the main checkout
SITE=${GAUDIUM_HYGIENE_SITE_RE-}
if [[ -z ${GAUDIUM_HYGIENE_SITE_RE+x} ]]; then
  common=$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)
  for cfg in "$ROOT/config.env" ${common:+"$(dirname "$common")/config.env"}; do
    [[ -f $cfg ]] || continue
    grep -q -E "^[[:space:]]*(export[[:space:]]+)?GAUDIUM_HYGIENE_SITE_RE=" "$cfg" || continue
    SITE=$(sed -n -E "s/^[[:space:]]*(export[[:space:]]+)?GAUDIUM_HYGIENE_SITE_RE=//p" "$cfg" | tail -n 1)
    SITE=${SITE#[\'\"]}; SITE=${SITE%[\'\"]}
    break
  done
fi
# a malformed pattern would match nothing and turn the site layer off silently
if [[ -n $SITE ]]; then
  grep -E -e "$SITE" </dev/null >/dev/null 2>&1
  [[ $? -eq 2 ]] && { echo "[hygiene] GAUDIUM_HYGIENE_SITE_RE is not a valid extended regular expression" >&2; exit 2; }
fi

# --staged: check the staged blobs, not the working tree (a file edited or deleted after `git add` is committed as staged)
if [[ $MODE == staged ]]; then
  STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
  printf '%s\0' "${FILES[@]}" | git checkout-index -z --stdin --prefix="$STAGE/" || { echo "[hygiene] cannot read the index" >&2; exit 2; }
  cd "$STAGE" || exit 2
fi

# --- path and build: by name only ---------------------------------------------------------------------------------
for f in "${FILES[@]}"; do
  case $f in
    AGENTS.local.md|*/AGENTS.local.md|config.env|*/config.env|.env|.env.*|*/.env|*/.env.*|.agents/*|.mcp.json|.zcode/*| \
    .claude/settings.local.json|oldsrc/*|.worktrees/*|target/*|*/target/*|build/*|dist/*)
      allowed path "$f" || bad "$f" path "site or agent configuration, a local checkout or a build tree: never tracked" ;;
  esac
  case $f in
    *.o|*.a|*.so|*.so.*|*.elf|*.recipe|*.habana_recipe|*.safetensors|*.gguf|*.bin|*.pt|*.pth|*.onnx|*.npy|*.npz|*.f32| \
    *.log|*.pid|*/nohup.out|nohup.out|*.swp|*~|*.pyc|*/__pycache__/*|*.tar|*.tar.gz|*.tgz|*.zst)
      allowed build "$f" || bad "$f" build "build output, weights, an archive, a log or a run dropping" ;;
  esac
done

# --- the files that exist and hold text -----------------------------------------------------------------------------
TXT=()
for f in "${FILES[@]}"; do
  [[ -f $f && ! -L $f ]] || continue
  case $f in *.png|*.jpg|*.jpeg|*.gif|*.webp|*.ico|*.woff|*.woff2|*.ttf|*.pdf|*.gz) continue ;; esac
  TXT+=("$f")
done
# scan <regex> <files...>: file:line:text of each match, binary files skipped
scan() { local re=$1; shift; [[ $# -gt 0 ]] || return 0; printf '%s\0' "$@" | xargs -0 -r grep -I -n -H -E -e "$re" -- 2>/dev/null; }
# the files a check applies to
scope() { local c=$1 f; shift; for f in "$@"; do allowed "$c" "$f" || printf '%s\0' "$f"; done; }
# drop_placeholders <hit regex> <placeholder regex>: blanks the placeholders of each file:line:text hit and keeps the
# line (with the placeholders blanked) only when a hit is left, so a placeholder never hides a real hit beside it
drop_placeholders() {
  local re=$1 ph=$2 hit f rest ln text
  while IFS= read -r hit; do
    f=${hit%%:*}; rest=${hit#*:}; ln=${rest%%:*}; text=${rest#*:}
    text=$(sed -E "s#$ph#/_/ #g" <<<"$text")
    grep -q -E -e "$re" <<<"$text" && printf '%s:%s:%s\n' "$f" "$ln" "$text"
  done
  return 0; }
mapfile -d '' SECRETF < <(scope secret "${TXT[@]}")
mapfile -d '' SITEF < <(scope site "${TXT[@]}")
mapfile -d '' MAILF < <(scope email "${TXT[@]}")

# --- secret ---------------------------------------------------------------------------------------------------------
B='(^|[^A-Za-z0-9_-])'
SECRET="Bearer [A-Za-z0-9_.~+/=-]{20,}|${B}hf_[A-Za-z0-9]{30,}|${B}sk-ant-[A-Za-z0-9_-]{20,}|${B}sk-(proj-|svcacct-)?[A-Za-z0-9]{20,}"
SECRET+="|${B}ghp_[A-Za-z0-9]{20,}|${B}gh[osur]_[A-Za-z0-9]{30,}|${B}github_pat_[A-Za-z0-9_]{20,}|${B}glpat-[A-Za-z0-9_-]{20,}"
SECRET+="|${B}xox[bap]-[A-Za-z0-9-]{10,}|${B}AIza[0-9A-Za-z_-]{35}|${B}AKIA[0-9A-Z]{16}([^0-9A-Za-z]|\$)|-----BEGIN [A-Z ]*PRIVATE KEY-----"
SECRET+="|(password|passwd|secret|api[_-]?key)[\"']?[[:space:]]*[:=][[:space:]]*[\"'][^\"'\$<{]{6,}[\"']"
# placeholders, variables and the test suites' fixed keys
NOTSECRET='Bearer (<[A-Za-z_ -]+>|[$%{]|[A-Za-z0-9_.-]*(test|dummy|example|placeholder|xxxx|XXXX|secret-key|your[_-]))'
kind_of() { case $1 in *"PRIVATE KEY-----"*) echo "private key" ;; *Bearer\ *) echo "bearer token" ;;
  *hf_*) echo "Hugging Face token" ;; *sk-ant-*) echo "Anthropic key" ;; *sk-*) echo "OpenAI-style key" ;;
  *ghp_*|*github_pat_*|*gh[osur]_*) echo "GitHub token" ;; *glpat-*) echo "GitLab token" ;; *xox[bap]-*) echo "Slack token" ;;
  *AIza*) echo "Google API key" ;; *AKIA*) echo "AWS access key id" ;; *) echo "password / secret / API key literal" ;; esac; }
while IFS= read -r hit; do
  [[ -n $hit ]] || continue
  f=${hit%%:*}; rest=${hit#*:}; ln=${rest%%:*}
  bad "$f" secret "secret-looking string at line $ln ($(kind_of "${rest#*:}")), not printed here. If it is real, treat it as leaked and rotate it"
done < <(scan "$SECRET" "${SECRETF[@]}" | drop_placeholders "$SECRET" "$NOTSECRET")

# --- site -----------------------------------------------------------------------------------------------------------
IP4='(10\.[0-9]{1,3}|192\.168|172\.(1[6-9]|2[0-9]|3[01]))\.[0-9]{1,3}\.[0-9]{1,3}'
IP4LINE="(^|[^0-9.])${IP4}([^0-9.]|\.[^0-9]|\.?\$)"
SITEGEN="/home/[A-Za-z_][A-Za-z0-9_.-]*/|/mnt/[A-Za-z0-9_][A-Za-z0-9_.-]*|pct[[:space:]]+exec|${B}[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]([^0-9]|\$)"
# a host in a private DNS zone as a URL, a string or a sentence writes it (not `x.local[i]` or `l.local_addr()`)
H='[A-Za-z0-9-]+'
ZONE="$H(\\.$H)*\\.(local|lan|internal|localdomain|home\\.arpa)(:[0-9/]|/|[\"'\`)>]|[[:space:]]*\$|[[:space:]]+[^{=[:space:]])"
# ... or a sentence's punctuation after it (.local and .internal only with two labels or more, so that code such as
# `c.local, x` passes)
ZONE+="|($H(\\.$H)*\\.(lan|localdomain|home\\.arpa)|$H(\\.$H)+\\.(local|internal))[.,;!?]([[:space:]]|\$)"
SITEGEN+="|$ZONE"
# placeholders of documentation and the hosted CI runner's home
NOTSITEGEN='/home/(user|runner|USER|you|me|<[^>]*>|\$)/|/mnt/(data|models|path|my|<[^>]*>|\$)([^A-Za-z0-9_.-]|$)'
# drop_example_hosts: drops a line whose only hits are example hosts (a label "example", or a host: allow entry)
drop_example_hosts() {
  local hit text h keep
  while IFS= read -r hit; do
    text=${hit#*:}; text=${text#*:}; keep=0
    # another pattern on the line (a path, a container command, a PCI address) keeps it whatever the hosts are
    grep -q -E "/home/|/mnt/|pct[[:space:]]|[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\." <<<"$text" && keep=1
    while IFS= read -r h; do
      [[ -n $h ]] || continue
      h=$(grep -o -E '^[A-Za-z0-9.-]+' <<<"$h"); h=${h%.}
      [[ -n $h ]] || continue
      [[ .$h. == *.example.* ]] && continue
      allowed_host "$h" && continue
      keep=1
    done < <(grep -o -E "$ZONE" <<<"$text" || true)
    (( keep )) && printf '%s\n' "$hit"
  done
  return 0; }
report_first() {  # one FAIL per file: its first hit, and how many lines in all
  awk -F: '{ n[$1]++; if (!($1 in first)) { first[$1] = $0; order[++k] = $1 } }
    END { for (i = 1; i <= k; i++) { f = order[i]; printf "%s\t%d\t%s\n", f, n[f], substr(first[f], length(f) + 2) } }'; }
while IFS=$'\t' read -r f n hit; do
  [[ -n $f ]] || continue
  bad "$f" site "$n line(s) name one machine or network; use a placeholder or an environment variable: ${hit:0:110}"
done < <(scan "$SITEGEN" "${SITEF[@]}" | drop_placeholders "$SITEGEN" "$NOTSITEGEN" | drop_example_hosts | report_first)
# private addresses: each one on the line must be an allowed example
while IFS= read -r hit; do
  [[ -n $hit ]] || continue
  f=${hit%%:*}; rest=${hit#*:}; ln=${rest%%:*}; text=${rest#*:}
  while IFS= read -r ip; do
    allowed_ip "$ip" || { bad "$f" site "private address $ip at line $ln; use an example address listed in tools/hygiene.allow"; break; }
  done < <(grep -o -E "$IP4LINE" <<<"$text" | grep -o -E "$IP4" | sort -u)
done < <(scan "$IP4LINE" "${SITEF[@]}")
if [[ -n $SITE ]]; then
  while IFS=$'\t' read -r f n hit; do
    [[ -n $f ]] || continue
    bad "$f" site "$n line(s) name this site (GAUDIUM_HYGIENE_SITE_RE); the matching text is not printed: line ${hit%%:*}"
  done < <(scan "$SITE" "${SITEF[@]}" | report_first)
  for f in "${FILES[@]}"; do
    [[ $f =~ $SITE ]] && ! allowed site "$f" && bad "$f" site "the file name names this site (GAUDIUM_HYGIENE_SITE_RE)"
  done
fi

# --- email ----------------------------------------------------------------------------------------------------------
EMAIL='[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}([^A-Za-z0-9.-]|$)'
NOTEMAIL='(^|[^A-Za-z0-9._%+-])user@host\.domain|@(example\.(com|org|net)|[A-Za-z0-9.-]+\.example|users\.noreply\.github\.com)([^A-Za-z0-9.-]|$)|noreply@|git@(github|gitlab)\.com'
while IFS=$'\t' read -r f n hit; do
  [[ -n $f ]] || continue
  bad "$f" email "$n line(s) hold an e-mail address; use one at example.com: ${hit:0:110}"
done < <(scan "$EMAIL" "${MAILF[@]}" | grep -v -E "$NOTEMAIL" | report_first)

# --- size -----------------------------------------------------------------------------------------------------------
MAXKB=${HYGIENE_MAX_KB:-2048}
for f in "${FILES[@]}"; do
  [[ -f $f ]] || continue
  kb=$(( $(stat -c %s -- "$f") / 1024 ))
  (( kb > MAXKB )) && ! allowed size "$f" && bad "$f" size "$kb KB > $MAXKB KB (regenerable? ignore it; vendored? list it in tools/hygiene.allow)"
done

# --- code map -------------------------------------------------------------------------------------------------------
[[ $MODE != tracked ]] || python3 -B tools/code-map --check || fail=1

if [[ $fail == 0 ]]; then
  echo "[hygiene] OK (${#FILES[@]} files, mode $MODE$([[ -n $SITE ]] && echo ', site names checked' || echo ', no site names set'))"
  exit 0
fi
echo "[hygiene] FAILED: fix the files above, or justify an exception in tools/hygiene.allow"
exit 1
