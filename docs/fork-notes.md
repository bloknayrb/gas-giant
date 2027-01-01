# Fork notes

Housekeeping facts and loose ends for this fork, as of 2027-01-01. Delete items
as they are dealt with.

## Relationship to the original project

- This repo is a fork of [bloknayrb/gas-giant](https://github.com/bloknayrb/gas-giant),
  taken at `8dd3f7d` (#69, 2026-08-21). The original has been inactive since, so
  it is deliberately not configured as a remote. To bring it back:

  ```sh
  git remote add upstream https://github.com/bloknayrb/gas-giant.git
  ```

- GitHub still shows "forked from bloknayrb/gas-giant", and its website may
  default new pull requests to the original. Check the target repo before
  creating one. Detaching the fork is done through GitHub, not git.
- In a fresh clone, `gh repo set-default alapite/gas-giant` makes the GitHub CLI
  target this fork.

## Before distributing the Blender add-on

`blender_addon/gasgiant_importer/blender_manifest.toml` still names the original
author as `maintainer` and links to their repo as `website`. Change both so
support questions come here.

Keep the author credit in `pyproject.toml`: this is their GPL-3.0-or-later work.

## Open items

- **The OpenGL path has not been run since the Metal backend was added.** Only
  the backend selection was checked. Opening a pull request runs the Linux CI
  tests; Actions may need enabling on the fork first.
- **Three GPU tests fail, none because of Metal:**
  - `test_sheet_renders_valid_grid` and `test_sheet_reuses_single_simulation`
    set `sim.resolution = 256`, below the model's minimum of 512.
  - `test_accent_flip_a01_two_color_states` went stale when `0e00215` changed
    the `jupiter_vorticity` preset. It passes with the preset from `ec11f6b`.
- **The nightly `gpu-full` CI job does not finish.** On the original repo the
  last eight nightly runs were all cancelled; the latest hit the job's 5.5-hour
  limit. Failures in that tier can therefore go unnoticed.
- **Shader errors inside an included file name the wrong file.**
  `_load_flattened` in `gl/context.py` records no source-map entry when it enters
  an include, so the error is reported against the parent file.
- **The studio window is still composited by macOS's deprecated OpenGL**, because
  imgui-bundle's macOS wheels have no Metal renderer. Revisit if that changes;
  see `docs/architecture.md`, "macOS: the Metal backend".
