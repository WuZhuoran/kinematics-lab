#!/usr/bin/env bash
# Rebase open pull requests that build on a merged pull request onto its base branch.
#
#   scripts/restack.sh <merged-pr-number> [--dry-run]
#
# A dependent pull request's branch carries the commits of the one it builds on.
# After that one is squash-merged, the base branch has the same change under a
# new commit, so every file both pull requests touched shows a conflict. This
# script finds each open pull request whose branch forks from the merged pull
# request's history after the base branch, rebases it onto the base branch
# without the merged commits (git rebase --onto the fork point, with
# --update-refs so a whole stack moves together), pushes the stack atomically
# with --force-with-lease and, if START_CI=true, gets CI running on it. If a rebase
# or push fails, it pushes nothing for that stack and comments on its pull
# requests instead.
#
# Needs git 2.38 or newer, gh, and GH_TOKEN allowed to push, comment and run workflows.
set -euo pipefail

merged=${1:?usage: restack.sh <merged-pr-number> [--dry-run]}
dry_run=false
[[ ${2:-} == --dry-run ]] && dry_run=true

read -r state merged_head base < <(gh pr view "$merged" --json state,headRefOid,baseRefName \
  --jq '"\(.state) \(.headRefOid) \(.baseRefName)"')
if [[ $state != MERGED ]]; then
  echo "#$merged is $state, not merged; nothing to do"
  exit 0
fi

git fetch --quiet --prune origin "+refs/heads/*:refs/remotes/origin/*" \
  "+refs/pull/$merged/head:refs/restack/merged"

# Open same-repository pull requests into the same base that build on the merged one.
# Their fork point with the merged head isn't on the base branch. Comparing fork
# points instead of looking for the merged head itself still finds them when the
# merged branch got more commits after they branched off, such as a merge from main.
declare -A pr_of old_sha fork_of
dependents=()
while read -r number branch; do
  fork=$(git merge-base "$merged_head" "origin/$branch") || continue
  git merge-base --is-ancestor "$fork" "origin/$base" && continue
  dependents+=("$branch")
  pr_of[$branch]=$number
  old_sha[$branch]=$(git rev-parse "origin/$branch")
  fork_of[$branch]=$fork
done < <(gh pr list --state open --base "$base" --limit 200 \
  --json number,headRefName,isCrossRepository \
  --jq '.[] | select(.isCrossRepository | not) | "\(.number) \(.headRefName)"')

if [[ ${#dependents[@]} -eq 0 ]]; then
  echo "No open pull request builds on #$merged"
  exit 0
fi

fail() {  # fail <tip> <reason> <branch>...
  local tip=$1 reason=$2 branch
  shift 2
  for branch in "$@"; do
    echo "#${pr_of[$branch]} ($branch): $reason"
    $dry_run && continue
    gh pr comment "${pr_of[$branch]}" --body "Automatic restack after #$merged was merged didn't finish: $reason.

Run it again from **Actions › Restack › Run workflow** with pull request $merged, or rebase by hand, keeping only this stack's own commits:

\`\`\`sh
git fetch origin pull/$merged/head
git switch $tip && git reset --hard origin/$tip
git rebase --onto origin/$base \"\$(git merge-base FETCH_HEAD $tip)\" $tip --update-refs
git push --atomic --force-with-lease origin $*
\`\`\`"
  done
}

# Pushes made with the default token start the pull request's CI only after a
# maintainer approves the run, so approve it; it reports on the pull request,
# unlike a dispatched run. If no run appears, dispatch one so CI still runs.
start_ci() {  # start_ci <branch>
  local branch=$1 sha runs run conclusion
  sha=$(git rev-parse "$branch")
  for _ in 1 2 3 4 5 6; do
    runs=$(gh run list --branch "$branch" --commit "$sha" --event pull_request \
      --json databaseId,conclusion --jq '.[] | "\(.databaseId) \(.conclusion)"')
    [[ -n $runs ]] && break
    sleep 5
  done
  if [[ -z $runs ]]; then
    echo "#${pr_of[$branch]} ($branch): no pull request CI run appeared; dispatching ci.yml"
    gh workflow run ci.yml --ref "$branch"
    return
  fi
  while read -r run conclusion; do
    if [[ $conclusion == action_required ]]; then
      echo "#${pr_of[$branch]} ($branch): approving CI run $run"
      gh api --method POST "repos/{owner}/{repo}/actions/runs/$run/approve" >/dev/null ||
        echo "#${pr_of[$branch]} ($branch): couldn't approve CI run $run; approve it on the pull request"
    fi
  done <<<"$runs"
}

git switch --quiet --detach "origin/$base"  # so any dependent branch can be reset
for branch in "${dependents[@]}"; do
  git branch --quiet --no-track --force "$branch" "origin/$branch"
done

# Rebase each stack once, from its top branch; --update-refs moves the branches below it.
# Stacks can share commits below the point where they fork. Taking the committer date from
# the author date gives those commits the same SHA in every rebase, so they stay shared.
for tip in "${dependents[@]}"; do
  is_tip=true
  for other in "${dependents[@]}"; do
    if [[ $other != "$tip" ]] && git merge-base --is-ancestor "$tip" "$other"; then
      is_tip=false
    fi
  done
  $is_tip || continue

  stack=()
  for branch in "${dependents[@]}"; do
    git merge-base --is-ancestor "$branch" "$tip" && stack+=("$branch")
  done
  echo "Rebasing ${stack[*]} onto origin/$base without the commits of #$merged"
  git switch --quiet "$tip"
  if ! git rebase --quiet --onto "origin/$base" "${fork_of[$tip]}" "$tip" \
    --update-refs --committer-date-is-author-date; then
    git rebase --abort
    fail "$tip" "rebasing onto \`$base\` hit a conflict" "${stack[@]}"
    continue
  fi
  leases=()
  for branch in "${stack[@]}"; do
    echo "#${pr_of[$branch]} ($branch): ${old_sha[$branch]:0:7} -> $(git rev-parse --short "$branch")"
    leases+=("--force-with-lease=$branch:${old_sha[$branch]}")
  done
  $dry_run && continue

  # One atomic push, so a refused branch can't leave the others built on a commit that was never pushed.
  if ! output=$(git push --atomic "${leases[@]}" origin "${stack[@]}" 2>&1); then
    echo "$output"
    if grep -q 'stale info' <<<"$output"; then
      reason="a branch of this stack changed on GitHub while the restack ran, for example through **Update branch**, so none was pushed"
    elif grep -qi 'workflow' <<<"$output"; then
      reason="GitHub refused to let the default token change a workflow file, so no branch was pushed; a \`RESTACK_TOKEN\` secret with contents and workflows write can"
    else
      reason="the push was rejected, so no branch of this stack was pushed"
    fi
    fail "$tip" "$reason" "${stack[@]}"
    continue
  fi
  if [[ ${START_CI:-false} == true ]]; then
    for branch in "${stack[@]}"; do
      start_ci "$branch"
    done
  fi
done
