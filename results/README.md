---
updated: 2026-12-05
---

# GA-Research results

A plain-tables results browser ("W&B, but just tables") for the GA-Research pose-estimation experiments. It is an
[Obsidian](https://obsidian.md) vault: open this `results/` folder as a vault and browse the notes; any Markdown
viewer (or GitHub) shows the same tables. No graphs; every number is copied from a report in the repository, and
each page names its source. **The repository is public, so everything here is public.**

## How the pages are organised

- [[README]] (this note): what the vault is, conventions, how to add things.
- [[Models]]: one-line definition of every model name used in the tables.
- [[Metrics]]: definition of every metric and abbreviation (MRE, acc@k, 10/12 classes, symmetry-aware, train → test).
- `equivariant-benchmarks/`: one page per benchmark, indexed by [[Equivariant benchmarks]]:
  - [[psym10d disc crop]]: rolled PASCAL3D+ photos, disc mask, exact roll symmetry (primary)
  - [[psym10 plain crop]]: rolled PASCAL3D+ photos, plain square crop (secondary)
  - [[hsym CAD renders]]: high-symmetry-PASCAL3D+ CAD renders
  - [[zero-shot roll full Pascal]]: upright-trained checkpoints tested on rolled photos
  - [[bottle rescoring real Pascal]]: symmetry-aware rescoring of bottles on real PASCAL3D+ val

Each benchmark page has, in this order: frontmatter (`benchmark`, `status`, `updated`, `source`), **Setup**, the
tables, **Runs / kernels**, **Caveats**, **Missing**.

## Legend

| term | meaning |
|---|---|
| GATr-cos, DiT, DiT + bias, Image2Sphere (I2S), Wigner-D, Clifford-STF | models, see [[Models]] |
| MRE | mean over classes of the per-class median rotation error, degrees, lower is better (see [[Metrics]]) |
| median | median rotation error over all images, degrees |
| acc@5 / 15 / 30 | share of images with error below 5° / 15° / 30°, higher is better |
| upright → rolled | a cell's training recipe → validation variant |
| not run | no such training run or evaluation exists |
| not recorded | the run exists but the number was not extracted |

## How to add a new benchmark page

1. Create `equivariant-benchmarks/<name>.md` (or a new folder for a new family of benchmarks).
2. Start it with frontmatter:
   ```yaml
   ---
   benchmark: <name>
   status: <done / partial / planned; seeds>
   updated: YYYY-MM-DD
   source: <report path or kernel ids the numbers come from>
   ---
   ```
3. Add the sections Setup, tables, Runs / kernels, Caveats, Missing. Define any new column, abbreviation or model
   before the table that uses it (new models go in [[Models]], new metrics in [[Metrics]]).
4. Link it from [[Equivariant benchmarks]] with a one-line headline.

## How to add a row or a number

- New model on an existing benchmark: add one row to **every** table of that page; write `not run` in the cells that
  do not exist. Add the model to [[Models]] first.
- Replacing `not run` with a value: also add the kernel to "Runs / kernels", update `updated:` in the frontmatter and
  remove the item from "Missing".
- Copy numbers from the report or log; do not retype them from memory.

## Sync with GitHub (automatic)

The vault lives in the public repo `optimist1938/GA-Research`, branch `main`, folder `results/`. Two mechanisms are set
up, and **both commit only `results/`**, never the other uncommitted files of the repository:

1. **launchd job** (works whether Obsidian is open or not): `~/Library/LaunchAgents/com.ga-research.results-sync.plist`
   runs [`.sync/sync-results.sh`](.sync/sync-results.sh) every 10 minutes and at login. The script does
   `git add -A -- results`, `git commit -- results` (pathspec, so nothing else in the index is committed),
   `git pull --rebase --autostash origin main`, and `git push origin main` only if every unpushed commit touches
   `results/` alone. Log: `~/Library/Logs/ga-results-sync.log`. Run it by hand any time:
   `results/.sync/sync-results.sh`. Stop it: `launchctl bootout gui/$(id -u)/com.ga-research.results-sync`.
2. **Obsidian Git plugin** (by Vinzent, formerly denolehov), preconfigured in `.obsidian/plugins/obsidian-git/data.json`:
   pull on startup; commit-and-sync every 10 minutes; message `results: vault update {{date}}`; pull (rebase, autostash)
   before push; **"Limit operations to vault" = on** (`limitToVault`), which makes it stage `git add -A -- results`
   instead of the whole repo. Do not turn that option off: without it the plugin runs `git add -A` on the whole
   repository. The plugin commits whatever is in the index, so do not leave files from outside `results/` staged
   (`git add`) in this repository while Obsidian is open.

If both run at the same moment, one of them finds git busy and simply tries again 10 minutes later.

### Reinstalling the Git plugin

Plugin code (`main.js`, `styles.css`) is not tracked (≈ 0.9 MB); its manifest and settings are. On a new machine:
open the folder as a vault → Settings → Community plugins → turn off Restricted mode → Browse → "Git" (by Vinzent)
→ Install → Enable. The tracked `data.json` supplies the settings above.

## Not here

Graphs and training curves (see Weights & Biases (W&B) and the reports under `pose3d/reports/`), and any secret or credential.
