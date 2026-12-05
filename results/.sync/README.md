# Sync notes (hidden from Obsidian)

## Sync with GitHub

The vault lives in the public repo `optimist1938/GA-Research`, branch `main`, folder `results/`. Both ways of syncing
below commit **only `results/`**, never the other uncommitted files of the repository.

1. **Automatic: the Obsidian Git plugin** (by Vinzent, formerly denolehov), preconfigured in
   `.obsidian/plugins/obsidian-git/data.json`. It runs while this vault is open in Obsidian:
   - pull when Obsidian starts;
   - commit-and-sync every 10 minutes, message `results: vault update {{date}}`;
   - pull (rebase, unrelated uncommitted work autostashed) before push;
   - **"Limit operations to vault" = on** (`limitToVault`): the plugin then stages with `git add -A -- results`
     instead of the whole repo. **Do not turn this option off**: without it the plugin runs `git add -A` on the
     whole repository.
   - The plugin commits whatever is in the git index, so do not leave files from outside `results/` staged
     (`git add`) in this repository while Obsidian is open.
2. **By hand or from an agent: [`.sync/sync-results.sh`](.sync/sync-results.sh).** Run `results/.sync/sync-results.sh`.
   It does `git add -A -- results`, then `git commit -- results` (a pathspec commit, so nothing else in the index is
   committed), then `git pull --rebase --autostash origin main`. It runs `git push origin main` only if every unpushed
   commit touches `results/` alone. Log: `~/Library/Logs/ga-results-sync.log`.

A launchd job that ran the script every 10 minutes was tried and removed. macOS privacy protection (TCC) refuses
background jobs access to `~/Documents` ("Operation not permitted"). It would work only if `/bin/bash` got Full Disk
Access in System Settings, which is a security trade-off for you to decide.

### Reinstalling the Git plugin

Plugin code (`main.js`, `styles.css`) is not tracked (≈ 0.9 MB); its manifest and settings are. On a new machine:
open the folder as a vault → Settings → Community plugins → turn off Restricted mode → Browse → "Git" (by Vinzent)
→ Install → Enable. The tracked `data.json` supplies the settings above.

