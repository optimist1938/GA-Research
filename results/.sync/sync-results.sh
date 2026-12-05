#!/bin/bash
# Commit and push ONLY the results/ vault of GA-Research. Run by hand or by an agent
# (a launchd schedule is blocked by macOS privacy protection for ~/Documents; see results/README.md).
# It never stages or commits anything outside results/, and it pushes only when every
# unpushed commit touches results/ alone.
set -u
REPO="/Users/semencinman/Documents/GA-Research"
LOG="$HOME/Library/Logs/ga-results-sync.log"
exec >>"$LOG" 2>&1
cd "$REPO" || { echo "$(date '+%F %T') no repo"; exit 1; }
ts() { date '+%F %T'; }

# Skip while git is busy (another rebase/merge, or an index lock from Obsidian Git or a person).
if [ -d .git/rebase-merge ] || [ -d .git/rebase-apply ] || [ -f .git/MERGE_HEAD ] || [ -f .git/index.lock ]; then
  echo "$(ts) repo busy, skip"; exit 0
fi
branch=$(git symbolic-ref --short -q HEAD)
[ "$branch" = "main" ] || { echo "$(ts) on '$branch', not main, skip"; exit 0; }

# 1. stage and commit results/ only (pathspec commit ignores anything else in the index)
git add -A -- results
if ! git diff --cached --quiet -- results; then
  git commit -q -m "results: vault update $(date '+%Y-%m-%d %H:%M')" -- results \
    && echo "$(ts) committed $(git rev-parse --short HEAD)"
fi

# 2. pull before push (rebase; unrelated uncommitted work is autostashed and restored)
if ! git pull -q --rebase --autostash origin main; then
  echo "$(ts) pull failed, aborting rebase"; git rebase --abort 2>/dev/null; exit 1
fi

# 3. push only if all unpushed commits touch results/ alone
ahead=$(git rev-list --count origin/main..HEAD)
[ "$ahead" -gt 0 ] || exit 0
foreign=$(git diff --name-only origin/main HEAD | grep -v '^results/' || true)
if [ -n "$foreign" ]; then
  echo "$(ts) unpushed commits touch files outside results/, not pushing:"; echo "$foreign" | head -5; exit 0
fi
git push -q origin main && echo "$(ts) pushed $ahead commit(s), HEAD $(git rev-parse --short HEAD)"
