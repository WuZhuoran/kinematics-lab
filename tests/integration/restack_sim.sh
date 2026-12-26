#!/usr/bin/env bash
# Run scripts/restack.sh against a scratch "origin" with a fake gh, covering a
# merged branch that had main merged into it, a branch that changes during the
# run, a dry run, a real conflict and two chains that share commits. Run by
# test_restack.py.
#   restack_sim.sh <path-to-restack.sh>
set -euo pipefail
restack=$(readlink -f "$1")
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
export GIT_CONFIG_GLOBAL=$root/gitconfig
git config --global init.defaultBranch main
git config --global advice.detachedHead false
pass=0
failed=0
check() {  # check <description> <command...>
  local what=$1
  shift
  if "$@"; then echo "  PASS $what"; pass=$((pass + 1)); else echo "  FAIL $what"; failed=$((failed + 1)); fi
}

# Fake gh: state lives in $root/gh.
mkdir -p "$root/bin" "$root/gh"
cat >"$root/bin/gh" <<'EOF'
#!/usr/bin/env bash
state=$FAKE_GH
case "$1 $2" in
  "pr view") cat "$state/view" ;;
  "pr list")
    cat "$state/list"
    # Simulate someone pushing to a branch while the restack runs.
    if [[ -f $state/race ]]; then bash "$state/race"; fi
    ;;
  "pr comment") echo "$3 $5" >>"$state/comments" ;;
  "run list")
    # Commit dates have a resolution of one second, so let time pass between two chains.
    if [[ -f $state/slow ]]; then sleep 1.1; fi
    echo "$((RANDOM + 100)) action_required"
    ;;
  "api --method") echo "$4" >>"$state/approvals" ;;
  "workflow run") echo "$4" >>"$state/ci" ;;
  *) echo "fake gh: unexpected $*" >&2; exit 1 ;;
esac
EOF
chmod +x "$root/bin/gh"
export PATH=$root/bin:$PATH FAKE_GH=$root/gh

commit() {  # commit <file> <line-number> <text>
  local file=$1 n=$2 text=$3
  [[ -f $file ]] || printf 'a\nb\nc\nd\ne\nf\n' >"$file"
  sed -i "${n}s/.*/$text/" "$file"
  git add "$file"
  git commit -qm "$text"
}

setup() {  # origin with main, PR 1 (b1), stacked PR 2 (b2) and PR 3 (b3), unrelated PR 4 (b4)
  rm -rf "$root/origin.git" "$root/work" "$root/run" "${root:?}/gh"/*
  git init -q --bare "$root/origin.git"
  git clone -q "$root/origin.git" "$root/work" 2>/dev/null
  cd "$root/work"
  commit f 1 base
  git push -q origin main
  git switch -qc b1 && commit f 2 one && git push -q origin b1
  git switch -qc b2 && commit f 3 two && git push -q origin b2
  git switch -qc b3 && commit f 4 three && git push -q origin b3
  git switch -q main && git switch -qc b4 && commit g 1 other && git push -q origin b4
}

squash_merge() {  # squash_merge <branch> <pr>: merge on origin as GitHub does
  cd "$root/work"
  git fetch -q origin
  git switch -q main && git reset -q --hard origin/main
  git merge -q --squash "origin/$1" && git commit -qm "merge #$2"
  git push -q origin main
  git push -q origin "origin/$1:refs/pull/$2/head"
  echo "MERGED $(git rev-parse "origin/$1") main" >"$FAKE_GH/view"
  printf '2 b2\n3 b3\n4 b4\n' >"$FAKE_GH/list"
}

merged=1
run() {  # run [--dry-run], for pull request $merged
  rm -rf "$root/run"
  git clone -q "$root/origin.git" "$root/run" 2>/dev/null
  (cd "$root/run" && START_CI=true bash "$restack" "$merged" "$@") | sed 's/^/    | /' || true
}

remote() { git --git-dir="$root/origin.git" rev-parse "$1"; }
own_commits() { git --git-dir="$root/origin.git" rev-list --count "main..$1"; }
merges_cleanly() { git --git-dir="$root/origin.git" merge-tree --write-tree main "$1" >/dev/null; }

echo "Case 1: main was merged into PR 1 (Update branch) before it was squash-merged"
setup
git switch -q main && commit h 1 unrelated && git push -q origin main
git switch -q b1 && git merge -q --no-edit main && git push -q origin b1
squash_merge b1 1
b4_before=$(remote b4)
run
check "PR 3 keeps only its own two commits" test "$(own_commits b3)" = 2
check "PR 2 keeps only its own commit and sits below PR 3" \
  bash -c "test $(own_commits b2) = 1 && git --git-dir='$root/origin.git' merge-base --is-ancestor b2 b3"
check "PR 3 merges into main without conflicts" merges_cleanly b3
check "unrelated PR 4 is untouched" test "$(remote b4)" = "$b4_before"
check "the held CI runs of PR 2 and 3 are approved" test "$(wc -l <"$FAKE_GH/approvals")" = 2

echo "Case 2: PR 2 changes on GitHub while the restack runs"
setup
squash_merge b1 1
b2_before=$(remote b2)
b3_before=$(remote b3)
cat >"$FAKE_GH/race" <<EOF
cd "$root/work" && git switch -q b2 && git reset -q --hard origin/b2 && commit() { $(declare -f commit | tail -n +2); } && commit f 5 concurrent && git push -q origin b2
EOF
run
check "PR 3 isn't pushed, so it can't sit on an unpushed PR 2" test "$(remote b3)" = "$b3_before"
check "PR 2 keeps the concurrent push" test "$(remote b2)" != "$b2_before"
check "both PRs get a comment naming the concurrent change" \
  test "$(grep -c 'changed on GitHub while the restack ran' "$FAKE_GH/comments")" = 2
check "no CI run is approved or started" test ! -e "$FAKE_GH/approvals" -a ! -e "$FAKE_GH/ci"

echo "Case 3: dry run"
setup
squash_merge b1 1
b3_before=$(remote b3)
run --dry-run
check "nothing is pushed" test "$(remote b3)" = "$b3_before"
check "nothing is commented, approved or started" \
  test ! -e "$FAKE_GH/comments" -a ! -e "$FAKE_GH/approvals" -a ! -e "$FAKE_GH/ci"

echo "Case 4: a real conflict with main"
setup
git switch -q main && commit f 4 clash && git push -q origin main
squash_merge b1 1
b3_before=$(remote b3)
run
check "the stack isn't pushed" test "$(remote b3)" = "$b3_before"
check "both PRs get a conflict comment" test "$(grep -c 'hit a conflict' "$FAKE_GH/comments")" = 2

echo "Case 5: PR 3 and PR 5 both build on PR 2"
setup
git switch -q b2 && git switch -qc b5 && commit f 6 five && git push -q origin b5
touch "$FAKE_GH/slow"
squash_merge b1 1
printf '2 b2\n3 b3\n5 b5\n' >"$FAKE_GH/list"
run
check "PR 3 and PR 5 still share the commit of PR 2" \
  bash -c "test $(own_commits b2) = 1 && git --git-dir='$root/origin.git' merge-base --is-ancestor b2 b3 &&
    git --git-dir='$root/origin.git' merge-base --is-ancestor b2 b5"
squash_merge b2 2
printf '3 b3\n5 b5\n' >"$FAKE_GH/list"
merged=2
run
check "after PR 2 is merged too, PR 3 and PR 5 keep only their own commit" \
  test "$(own_commits b3) $(own_commits b5)" = "1 1"
check "PR 3 merges into main without conflicts" merges_cleanly b3
check "PR 5 merges into main without conflicts" merges_cleanly b5

echo "$pass passed, $failed failed"
[[ $failed == 0 ]]
