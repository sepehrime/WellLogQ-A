# Cleanup report

**Status (2026-11-02):** applied F1 (added `.github/workflows/tests.yml`), F2, F3, F4, F5 and F7 (removed the `[project]` table). F6 was skipped by choice. `data/15_9-13.las` is untouched. `pytest`: 45 passed (one new test, `test_logged_input_includes_defaults`). `ruff check .`: clean.

Date: 2026-11-02. Scope: whole repo (tracked files plus the untracked `data/15_9-13.las`). `docs/` and `.venv/` are git-ignored and were not reviewed.

## Overall

The codebase is small (≈630 lines in `welllog/`, ≈450 in `tests/`) and already lean. The tools found **no dead code**:

| Tool | Result |
|---|---|
| `vulture welllog tests --min-confidence 0` | Nothing in `welllog/`. Two hits in tests (`*a` in `test_agent.py:115`, `**kwargs` in `:197`) are false positives: stub signatures that must accept any arguments. |
| `deptry` | 20 "missing dependency" errors, all false positives: it reads the empty `[project]` table in `pyproject.toml` instead of `requirements*.txt` (see F7). Checked by hand: all 6 runtime pins are imported, and every dev pin is used (`httpx2` by tests, `pytest`, `ruff`, `jupyter`). |
| `radon cc` | Highest are `plot_logs` C(14) and `_collect_numbers` C(11). Both are linear branching (per-track setup, per-type recursion), not tangled logic. Maintainability index A for every module. |
| `ruff check .` | Clean. |
| `pytest` | 44 passed in 3.0 s. |

So most findings below are about duplication, a few rough edges, and docs that don't match the repo.

---

## Findings

### F1. Docs claim CI runs, but no workflow exists
- **Location**: `README.md:67`, `CLAUDE.md:16`
- **Category**: 8 (tech debt: docs that don't match the code)
- **Why**: README says "GitHub Actions runs both on every push". CLAUDE.md names `.github/workflows/tests.yml` (ruff + pytest on 3.12 and 3.14). No `.github/` directory exists, and `git log --all -- .github` is empty: it was never committed.
- **Confidence**: High
- **Impact**: Docs become accurate. If CI is added, it guards the pinned deps on 3.12/3.14 as the docs promise.
- **Risks**: None for a docs fix. A new workflow could fail on first run (for example, a missing pin on 3.14).
- **Plan**: Either (a) add `.github/workflows/tests.yml` (≈20 lines: checkout, setup-python matrix 3.12/3.14, `pip install -r requirements-dev.txt`, `ruff check .`, `pytest`), or (b) delete the two claims. Verify (a) by pushing a branch and checking that the run is green.

### F2. Tool wrappers repeat error handling and logging that `_guard` could do once
- **Location**: `welllog/agent.py:211-290` (wrappers), `181-198` (`_guard`)
- **Category**: 2 (duplicate logic)
- **Why**: Three wrappers each (1) rebuild an `args` dict that copies their own signature, (2) wrap the call in `try/except WellLogError`, and (3) call `log(...)` on both paths. `_guard` already wraps every tool's `call` and logs failures. If `_guard` logged every call (success or failure) and turned `WellLogError` into `{"error": str(e)}`, each wrapper could shrink to `return _json(tools.curve_stats(df, curve, top, base))`.
- **Confidence**: High that the duplication exists; Medium that the refactor changes nothing (see risks).
- **Impact**: About 25 lines fewer, 3 `try` blocks and 4 hand-copied `args` dicts gone. A new tool gets logging and error handling for free, and its logged args can't drift from its signature.
- **Risks**:
  - `last_calls[i]["input"]` would become the model's raw arguments, so defaults the model left out would be missing (for example, `{"curve": "GR"}` instead of `{"curve": "GR", "top": None, "base": None}`). The notebook's `check()` still works, since it drops `None`s and calls `curve_stats(df, **args)`. But `untraced_numbers` would no longer see unstated defaults such as `min_thickness=0` as sources.
  - `plot_logs` returns plain text, not JSON. `_log` already handles that.
  - The `zone_threshold is None` check in `plot_logs` must still raise `WellLogError`, not return early.
- **Plan**: Move `log` into `guarded()`, with a `WellLogError` branch before the generic `Exception` branch. Remove the per-wrapper `try` blocks and `args` dicts. Optionally merge the declared defaults into the logged input to keep today's behaviour. Verify with `pytest tests/test_agent.py`, especially `test_tool_calls_are_logged`, `test_tool_errors_come_back_as_json`, `test_invalid_tool_arguments_are_logged_and_returned` and `test_unexpected_tool_errors_are_logged`, then run notebook section 3.

### F3. Error message fixes a double space with a string replace
- **Location**: `welllog/tools.py:88-95`
- **Category**: 4 (overly complex)
- **Why**: `f"... {lo:g}–{hi:g} {unit}.".replace("  ", " ")` covers up the gap left when `unit` is empty. It would also collapse any other double space in the message. Putting the leading space inside the unit suffix (`unit = f" {u}" if u else ""`) states the intent.
- **Confidence**: High
- **Impact**: Two lines clearer. No behaviour change.
- **Risks**: Message text is matched in tests (`"outside the logged depth range 100–110 m"`). Keep the output identical.
- **Plan**: Edit, then run `pytest tests/test_tools.py -k bad_input`.

### F4. The zone cap "50" is written in three places
- **Location**: `welllog/agent.py:49` (`MAX_ZONES_RETURNED = 50`), `:232` (docstring "at most 50 zones listed"), `CLAUDE.md:29`
- **Category**: 2 (duplicate logic, here a duplicated constant)
- **Why**: Change the constant and the docstring the model reads goes stale. The model already gets `truncated` and `zone_count`.
- **Confidence**: High
- **Impact**: Removes a way for the docs to drift. One line.
- **Risks**: Without the number, the model may not know a cap exists until it sees `truncated: true`. That flag is in every response, so the risk is small.
- **Plan**: Change the docstring to "(long lists are capped; `truncated` says when)". Verify with `pytest`.

### F5. README file table omits the second sample well
- **Location**: `README.md:13-21`
- **Category**: 8 (docs)
- **Why**: `data/sample1.las` (Eubank #1) is tracked and used by `tests/test_data.py:58`, but the "What's inside" table lists only `sample.las`.
- **Confidence**: High
- **Impact**: One table row.
- **Risks**: None.
- **Plan**: Add the row.

### F6. Demo notebook is 1.9 MB, 1.77 MB of it Plotly output that GitHub can't display
- **Location**: `notebooks/demo.ipynb` (cells 6, 11, 20)
- **Category**: 8 (tech debt: repo weight, noisy diffs)
- **Why**: Saved outputs by MIME type: `application/vnd.plotly.v1+json` 1,769,968 bytes, `text/html` 11 KB, `text/plain` 4 KB. GitHub's notebook viewer doesn't run Plotly JS, so those figures show as blank there. They only render once someone opens the notebook in Jupyter, and then the cells re-run anyway. Each re-run adds another ~1.8 MB to git history.
- **Confidence**: Medium (it depends on how you want the demo to look on GitHub)
- **Impact**: About 1.77 MB less per notebook commit, and readable diffs.
- **Risks**: Anyone viewing the committed notebook offline in Jupyter without re-running would lose the plots. The text outputs (agent answers, `check()` results) are the valuable part and would be kept.
- **Plan**: Options: (a) clear only the Plotly outputs and keep the text ones; (b) render static PNGs (needs `kaleido`, a new dependency); (c) leave as is. Verify that the notebook opens and that *Restart & Run All* still works.

### F7. `pyproject.toml` has a `[project]` table that describes nothing installable
- **Location**: `pyproject.toml:1-4`
- **Category**: 8 (tech debt)
- **Why**: It declares `name`, `version` and `requires-python`, but no `dependencies`, and the package is never installed (notebooks use `sys.path`). Its only visible effect is confusing tools such as deptry into reporting every import as missing.
- **Confidence**: Low (harmless; some editors read `requires-python` from it)
- **Impact**: 4 lines, cleaner tool output.
- **Risks**: Removing it loses the machine-readable Python 3.12 floor. Ruff's `target-version` and the README still state it.
- **Plan**: Leave as is, or delete the table. Verify that `pytest` and `ruff check .` still pass, since both read their own sections, not `[project]`.

### Considered and kept
- **`_sorted(df)` in every tool** (`tools.py:103,131,167,198`): looks redundant, since lasio output is already sorted, but pandas caches `is_monotonic_increasing`, so it costs nothing after the first call. It also protects synthetic and descending-depth frames.
- **`tools.resolve_curve(df, curve)` again in the `flag_zones` wrapper** (`agent.py:249`): it repeats a lookup `flag_zones` already did, but costs microseconds and is the simplest way to report the canonical name.
- **`isinstance(curves, str)` in `plot_logs`** (`tools.py:199`): the agent always passes a list, but this is a public convenience used in the README.
- **Refusal / `stop_details` handling** (`agent.py:334-337`): non-Claude models rarely return `refusal`, but the code is small, tested and protects paid Claude models listed in the README.

---

## Summary (sorted by impact × confidence)

| # | Finding | Category | Confidence | Impact | Batch |
|---|---|---|---|---|---|
| F2 | Fold wrapper error handling and logging into `_guard` | Duplicate logic | High / Medium | ~25 lines, simpler new tools | 2 |
| F1 | CI claimed but missing | Docs / tech debt | High | Docs accurate, or real CI | 3 (decision) |
| F6 | 1.77 MB of Plotly output in the notebook | Tech debt | Medium | −1.77 MB per commit | Decision |
| F3 | `.replace("  ", " ")` in error message | Complexity | High | 2 lines clearer | 1 |
| F4 | Zone cap written in 3 places | Duplicate constant | High | 1 line, no drift | 1 |
| F5 | README omits `sample1.las` | Docs | High | 1 row | 1 |
| F7 | Unused `[project]` table | Tech debt | Low | 4 lines | Decision |

## Batches (safest first; each is one commit)

1. **Small fixes (F3, F4, F5)**: one string-building tweak, one docstring, one README row. No behaviour change. Verify with `pytest && ruff check .`.
2. **Agent wrapper consolidation (F2)**: one file (`welllog/agent.py`). Decide first whether logged inputs keep filled-in defaults. Verify with the full `pytest` run plus notebook section 3 against a live model.
3. **CI (F1)**: add `.github/workflows/tests.yml` (recommended, since both docs already describe it) or drop the claims.

## Do not touch without a human decision

- **F1**: add CI or change the docs.
- **F6**: whether the committed notebook keeps its Plotly outputs.
- **F7**: whether to keep the `[project]` table.
- **Untracked `data/15_9-13.las`** (5.9 MB, Sleipner East well, metres, Petrel export): commit it, ignore it, or delete it. If it is meant to be used, note that its `NPHI` unit is `m3/m3`, which is not in `_RANGES_BY_UNIT` (`tools.py:34-41`), so `suspect_count` would be `None` for it. That is a small feature gap, not cleanup.
