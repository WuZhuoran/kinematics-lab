#!/usr/bin/env bash
# Rebase open pull requests that build on a merged pull request onto its base branch.
#
#   scripts/restack.sh <merged-pr-number> [--dry-run]
#
# A dependent pull request's branch carries the commits of the one it builds on.
# After that one is squash-merged, the base branch has the same change under a
# new commit, so every file both pull requests touched shows a conflict. This
# script finds each open pull request whose branch contains the merged pull
# request's head commit, rebases it onto the base branch without those commits
# (git rebase --onto, with --update-refs so a whole stack moves together),
# pushes it with --force-with-lease and, if DISPATCH_CI=true, starts CI on it.
# If a rebase or push fails, it comments on the pull request instead.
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

git fetch --quiet --prune origin "+refs/heads/*:refs/remotes/origin/*"

# Open same-repository pull requests into the same base whose branch contains the merged head.
declare -A pr_of old_sha
dependents=()
while read -r number branch; do
  if git merge-base --is-ancestor "$merged_head" "origin/$branch" 2>/dev/null; then
    dependents+=("$branch")
    pr_of[$branch]=$number
    old_sha[$branch]=$(git rev-parse "origin/$branch")
  fi
done < <(gh pr list --state open --base "$base" --limit 200 \
  --json number,headRefName,isCrossRepository \
  --jq '.[] | select(.isCrossRepository | not) | "\(.number) \(.headRefName)"')

if [[ ${#dependents[@]} -eq 0 ]]; then
  echo "No open pull request builds on #$merged"
  exit 0
fi

fail() {  # fail <branch> <reason>
  local branch=$1 reason=$2
  echo "#${pr_of[$branch]} ($branch): $reason"
  $dry_run && return
  gh pr comment "${pr_of[$branch]}" --body "Automatic restack after #$merged was merged didn't finish: $reason.

Rebase this branch by hand, keeping only its own commits:

\`\`\`sh
git fetch origin
git rebase --onto origin/$base $merged_head $branch --update-refs
git push --force-with-lease origin $branch
\`\`\`"
}

git switch --quiet --detach "origin/$base"  # so any dependent branch can be reset
for branch in "${dependents[@]}"; do
  git branch --quiet --no-track --force "$branch" "origin/$branch"
done

# Rebase each stack once, from its top branch; --update-refs moves the branches below it.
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
  if ! git rebase --quiet --onto "origin/$base" "$merged_head" "$tip" --update-refs; then
    git rebase --abort
    for branch in "${stack[@]}"; do
      fail "$branch" "rebasing onto \`$base\` hit a conflict"
    done
    continue
  fi
  for branch in "${stack[@]}"; do
    echo "#${pr_of[$branch]} ($branch): ${old_sha[$branch]:0:7} -> $(git rev-parse --short "$branch")"
    $dry_run && continue
    if ! git push --quiet --force-with-lease="$branch:${old_sha[$branch]}" origin "$branch"; then
      fail "$branch" "pushing the rebased branch was rejected (the default token can't push commits that change workflow files; set the RESTACK_TOKEN secret)"
      continue
    fi
    if [[ ${DISPATCH_CI:-false} == true ]]; then
      gh workflow run ci.yml --ref "$branch"
    fi
  done
done
