# Rules for agents

This repo is a **frame**: the design is fixed, most bodies are stubs, and
tests say when each one is right. Your job is to fill bodies in, one
milestone at a time. You do not see the conversation that designed this; the
reasons are in docs/DESIGN.md.

Asked to **review** a milestone or run a checkpoint instead? These are the
implementer's rules. Load the `frame-first` skill and follow its review file;
read this page only to know what the implementer was told.

## Normal here: do not report, do not fix

- Most bodies are `raise NotImplementedError("Mx: name")`. That is the design.
- `uv run pytest` fails for every milestone not finished in your
  checkout. Use `scripts/check`, which runs only what should pass.
- A milestone listed as `busy` is being built on another branch. Its stubs
  are still stubs where you are.
- A `ready` milestone with no stubs left, whose check fails on tests. A
  review sent it back. Its entry in docs/MILESTONES.md has a "Sent back" list:
  that list is the work, and step 4 of the loop does not apply.
- A `tests` line that ends `held earlier: <test name>`. That test belongs to
  a finished milestone and waits on the reviewer. It is not yours to fix or
  to dispute again.
- A milestone listed as `owner`, and a `tests` line that ends `waits on
  the owner: <id>`. The owner has a part of that step still to do. Work
  that needs it goes on.
- `ArrayStream`, `list_devices`, `record`, `run_doa_monitor` and `run_service`
  open sound hardware or the real strip. Tests never call them; Checkpoint B
  checks them by hand on the Pi. Do not add a hardware test.
- `DepthSource`, the real Vosk recognizer inside `PhraseSpotter`, `run_calibration`
  and the scripts in `pc/` (`play_wav`, `synthesize_speech`, both `main`s) need a
  Kinect, a model, a camera or Windows. Tests never call them; Checkpoint D
  checks them by hand. Tests use `FakeRecognizer`-style fakes and fake depth
  sources. `pc/` is not a package: tests load it with
  `importlib.util.spec_from_file_location`. The stub check scans `ledroom/` only,
  so before PASS on M14, `grep -rn 'NotImplementedError("M14' pc/` must be empty.
- `uv run ruff` or `uv run pytest` printing a one-time environment sync line.

## The loop

Every message you send re-reads the whole session, so send tool calls
together, not one at a time. Step 3 is one message: every file it lists,
read at once. Step 4's edits that do not depend on each other are one
message. Steps 6 to 8 are one shell command once the check has passed
(`scripts/check Mx; git add ...; git commit ...`). A milestone is about
ten messages; past twenty, look at what you are sending singly.

1. Run `scripts/check` with no argument. Its last line names the next
   milestone with its tier and effort, for example `Next: M3 (T2, effort
   medium)`. One milestone per session, unless your prompt names several:
   then do them one after another, each on its own branch and worktree,
   each through steps 2 to 8, and report once with a block per milestone.
   - If the user named a milestone, take that one instead, provided its row
     in the list says `ready`. `busy` means another agent has it; `waits`
     means something it needs is not merged yet. Take neither.
   - Tiers (T1, T2, T3) say which model does the work. If you are a different
     tier, or do not know your tier, tell the user before starting.
   - If the line names a checkpoint, stop: that is a review, not yours.
2. Make a worktree with a branch named for the milestone, and work only
   there. Other agents may be working in this repo at the same time, and
   two agents in one directory overwrite each other.

   ```
   git worktree add "$(git rev-parse --path-format=absolute --git-common-dir)/../.claude/worktrees/m3-<name>" -b m3-<name> frame/ledroom
   ```

   The path is absolute on purpose: a relative one, run from inside another
   worktree, nests the new worktree in it (AD's new-user frame, 2026-12-01).

   Then move into it: with the `EnterWorktree` tool, giving it that path, if
   your session has the tool; otherwise `cd` there and use that path for
   every file and command. If `git rev-parse --git-dir` already prints a
   path with `/worktrees/` in it, your session started in a worktree: stay,
   and only make the branch (`git switch -c m3-<name> frame/ledroom`).

   Never commit on `frame/ledroom` (or `main`), and do not merge your branch: the
   user, the reviewer or the session that handed you the milestone does
   that. `docs/log.jsonl` never conflicts
   in a merge, because `.gitattributes` merges it by union.
3. Read these first:
   - the milestone's entry in docs/MILESTONES.md;
   - the files it lists (the contract for each function is its doc comment);
   - the milestone's test file;
   - the docs/DESIGN.md sections named on its `Read:` line, if it has one.

   The entry's *For:* line says what the milestone serves. Where the
   contract and tests are silent, choose what serves it, and log the
   choice as a `gap`.

   Then read what those send you to: the types, constants and helpers your
   files use. Leave the rest of the repo unread.
4. Replace each stub for the milestone. Change files with the Edit and Write
   tools, not with `sed`, a script or a shell redirect: the tools show the
   reviewer a clean diff and trigger the project's checks. Edit refuses a
   file until you have Read it at its path in your worktree (a copy read
   elsewhere, or printed by a shell, does not count): Read every file you
   will change, in one message, before the first edit.

   A worktree has none of the repo's ignored files (a virtual environment,
   a data directory). Link what the commands need from the main checkout
   and leave the links untracked.
5. Keep the log as you go. `docs/log.jsonl` holds one JSON object per line;
   add yours at the end, **at the moment the thing happens**, before writing
   the code it concerns. The kinds are under [Log rows](#log-rows). Every
   milestone needs at least one `gap` row. Add a row with the `frame`
   command, which checks it and appends it without a read:
   `frame row gap M3 where="..." silent_on="..." chose="..."`.
6. Run `scripts/check Mx` (x = your milestone) until its last line is
   `PASS Mx`, or `HELD Mx` (see [Frozen](#frozen)). Besides the tests it
   checks that no stub is left, the lint, the formatting (`uv run ruff format .`
   fixes it) and the log. PASS covers only what the tests reach: every file
   and screen the milestone's entry names is still part of the work, tested
   or not. In armor_core two milestones came back PASS with their game
   screen unwritten (2026-11-24).
7. Update the docs the change made wrong: your milestone's `status` in
   `frame.toml` (`frame status M3 done` after PASS, `frame status M3 held`
   after HELD). Do not rewrite anything else in it.
8. Commit on your branch, in this form:

   ```
   M3: <what, imperative>

   Gaps: <one line per gap row, or "none">.
   Disputes: <one line per dispute row, or "none">.
   Subtasks: <one line per subtask row, or "none">.

   <the Co-Authored-By line your session gives you>
   ```

   If your session's working project is another repo, you are an `E` tier
   (`T2E`; `~/.claude/rules/model-tiers.md`). Add this trailer on its own
   line, directly above the Co-Authored-By line, and keep the milestone's
   branch name:

   ```
   Contributed-From: <your project> (<your tier>E)
   ```

9. Report to the user with these lines and nothing more:

   ```
   Milestone:  M3, branch <name>, commit <short hash>
   Model:      <your model>, effort <level, or "not known">
   Check:      PASS M3 (<n> tests)
   Gaps:       <count>
   Disputes:   <count>, or none
   Subtasks:   <count>, or none
   Friction:   <count>, or none
   Next:       <the "Next:" line scripts/check prints now>
   ```

   If the next thing is a **checkpoint**, or your milestone is HELD, stop
   there; do not start the next milestone.

## Log rows

One object per line in `docs/log.jsonl`. Keep each field under 300
characters. Leave out `settled`; the reviewer adds it. Any row may also
carry `shape`, the pattern it shows, from the Shapes list in
`~/.claude/adaptive-design/docs/GLOSSARY.md` (for example
`config-not-read`); leave it out when none fits.

| `kind` | Add one when | Fields besides `kind` and `milestone` |
|---|---|---|
| `gap` | A contract or test does not say what to do and you have to choose | `where`, `silent_on`, `chose` |
| `dispute` | A frozen thing looks wrong (see [Frozen](#frozen)) | `found`, `would_change`, and `test` if it is a test |
| `subtask` | You did work outside the milestone's file list | `what`, `why` |
| `deviation` | You added a public item or a tuning constant (a threshold, a band edge, a gain) | `what`, `why` |
| `friction` | The rules, docs, commands or tests cost you time | `what` |

Two examples; yours will differ in every field but `kind`:

```json
{"kind":"gap","milestone":"M2","where":"<file and function>","silent_on":"<the case the contract did not cover>","chose":"<what the code now does>"}
{"kind":"dispute","milestone":"M2","test":"<test function name>","found":"<why the test contradicts its contract>","would_change":"<the fix you would make>"}
```

A milestone that needed no choices gets
`{"kind":"gap","milestone":"M3","chose":"none"}`.

## Frozen

Do not change these. Each is something the rest of the frame was built on,
and a quiet change breaks work that has not been written yet.

- `tests/` (every test and `conftest.py`) and `config/room.example.toml`.
- Public signatures, dataclass fields and return shapes in `ledroom/`
  (including the stubs' doc comments, which are the contracts).
- The conventions: room frame in metres, angles in degrees CCW from +x; array
  frame theta in -90..90, positive toward +mic_x, a source at theta delays mic
  m by `-x_m sin(theta)/c`; `facing_deg` is broadside, +mic_x points to
  `facing_deg - 90`, world bearing = `facing_deg - theta`; effects return
  (N, 3) uint8; 16 kHz; DDP over UDP 4048; `Bearing.sharpness` is the
  normalised coherence in [0, 1] defined in `doa.py`.
- `scripts/check` and the `[check]` table of `frame.toml`.

If a frozen thing looks wrong (a test that contradicts its contract, a
signature you cannot implement, a formula that gives nonsense): **stop work
on that item**, add a `dispute` row saying what you found and what you would
change, and carry on with the rest of the milestone. Never bend the code to
fit a test you believe is wrong, and never special-case a test's inputs. The
tests were written before any of this code ran, so some of them probably are
wrong. That is expected, and it is the reviewer's to fix.

When the disputed thing is a test, name it in the row's `test` field.
`scripts/check` then ends in `HELD Mx` instead of `FAIL Mx` once that test
is the only thing failing. HELD is a finished milestone waiting on the
reviewer: set its status to `"held"`, commit, report, stop.

## Work outside the milestone

The file list is where the work is expected, not a fence. If the milestone
cannot be finished without something else (a private helper in another
module, a bug in an earlier milestone's body), do it, keep it as small as
will work, and add a `subtask` row saying what and why. Do not wait for a
review to ask. The reviewer reads the rows at the next checkpoint and may
undo one that departs from the plan, so prefer the smallest change that lets
you continue.

This does not unfreeze anything: a frozen item that is in your way is a
`dispute`, not a subtask.

You may freely add private functions, modules and fields; those need no row.
A new public item is allowed when a contract cannot be met without it, with
a `deviation` row.

## Project rules

- **numpy only for DSP** (SRP-PHAT, spectral flux, log-mel, softmax
  regression). No scipy, torch or librosa. Reason: few dependencies on the Pi.
  One exception: `vosk` (the `voice` extra), imported at call time inside
  `PhraseSpotter` only when no recognizer is passed in. Reason: tests and
  imports must work without it.
- **`sounddevice` is imported only inside `capture.ArrayStream` and
  `list_devices`, at call time.** Reason: tests and imports must work without
  PortAudio.
- **Effects are pure functions**: no clock, no randomness, no state; they
  return a new (N, 3) uint8 array. Time and state live in `app.py`. Reason:
  tests give them exact inputs.
- **No test touches hardware, the network beyond 127.0.0.1, or the real
  clock.** Use `ledroom.sim` signals, a fake clock and `FileSource`.
- **Stub marker is exactly `raise NotImplementedError("Mx: name")`**, with ids
  M1..M9, never `M6b`. Reason: the stub regex would match M6 inside M6b.
- **Current cap**: every frame sent to the strip passes `limit_current`
  (default 7 A). Reason: 300 LEDs at full white is about 18 A on a 10 A supply.
- Where a number comes from the room (positions, devices, LED count), it is in
  the config, not the code.

## Commands

| What | Command |
|---|---|
| What is next | `scripts/check` |
| The finish check for a milestone | `scripts/check M3` |
| One suite while working | the milestone's `test` line in `frame.toml` |
| One test, with its output | `uv run pytest -q tests/test_m3_*.py -k name` |
| Open log rows | `frame open` (or `frame open M3`) |
| Add a log row | `frame row <kind> M3 field="text" ...` |
| Set a status | `frame status M3 done` |
