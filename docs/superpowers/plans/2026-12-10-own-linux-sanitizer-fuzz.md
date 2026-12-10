# A routine Linux fuzz run of `-mm=own` under AddressSanitizer: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every week, and on request, CI generates programs with `mm_fuzz.py` on Linux, builds each under own and rc with `--sanitize=address`, runs them against gc, and fails when a model disagrees with gc or AddressSanitizer reports a memory error.

**Architecture:** `mm_fuzz.py` already builds each program under gc, rc and own and compares output; on Linux it sets `MALLOC_PERTURB_` so freed memory is filled. A read of freed memory that happens to read the fill value, or a double free glibc does not notice, still passes. `--sanitize=address` (Linux executables, `tslang/tslang/exe.cpp`) makes both a report and a non-zero exit. The plan adds one option to the fuzzer and one workflow that builds the compiler the way the Linux test workflow does and runs the fuzzer in four modes. It is scheduled, not a check on pull requests: a fuzz failure is a new bug, not a regression of the change under review, and a red pull request for someone else's bug is the wrong signal.

**Tech Stack:** Python (`tslang/test/fuzz/mm_fuzz.py`), GitHub Actions, the official LLVM Linux package (its compiler-rt carries the sanitizer runtime).

**Spec:** [docs/own-readiness.md](../../own-readiness.md), "What is left", item 6 (soundness evidence at scale), and "Soundness" (why Windows-only fuzzing is weak evidence).

## Global Constraints

- The run fails loudly if the sanitizer is not there. `sanitize-address.cmake` skips a test when tslang says "no clang resource directory with the AddressSanitizer runtime"; in this workflow the same message is an error.
- gc is the reference and is built without the sanitizer: the collector scans memory in ways AddressSanitizer reports.
- Leak detection is off in this run (`ASAN_OPTIONS=detect_leaks=0`). A cycle through counted objects, a `Shared<T>` cycle and a block made immortal are never freed by design, and LeakSanitizer would report each. Leaks are the business of the fuzzer's own `leaks` mode, which compares growth with gc's.
- Seeds differ from run to run and are printed first, so a failure can be replayed: the base seed is the workflow run number times 1000.
- A failing run uploads the fuzzer's `failures` folder (minimized `repro.ts`, each model's output, `info.json`) as an artifact.
- The runner has 4 cores and builds have run out of memory at higher parallelism (the Linux workflow builds with `-j 4` and adds swap): the fuzzer runs with `--jobs 4`.

## Review Focus

- A program own rejects is not a failure; a program the sanitizer build cannot link is. The fuzzer's `compile` tells a diagnostic (`error:` in the text, exit code under 256) from a crash; a link error from the sanitizer runtime must land on the crash side, and it does only if the text has `ld:` in it. Task 1 pins this.
- AddressSanitizer's exit code (1 by default) with a report on stderr, against a program that prints the right output and exits 0 under gc: `run_exe` joins stdout and stderr, so the report becomes a difference in output. That is a failure, as wanted; the minimizer must keep minimizing on "the report is still there", not on "the output still differs in the same way".
- A timeout under the sanitizer (2 to 3 times slower): `RUN_TIMEOUT` and `COMPILE_TIMEOUT` are tuned for plain builds.
- The scheduled workflow on a fork, or with no secrets: it needs none; it must not post anywhere.

---

### Task 1: `mm_fuzz.py --sanitize`

**Files:**
- Modify: `tslang/test/fuzz/mm_fuzz.py` (`class Toolchain`: `__init__`, `compile`; `run_exe`; `main`'s argument list near line 1880; the header comment)
- Test: `tslang/test/fuzz/seeds/` (two new seed programs), run by hand in WSL

**Interfaces:**
- Produces: the option `--sanitize` (before the command, like `--own-fallback`): on Linux, own and rc programs are compiled with `--sanitize=address`; gc is not. On Windows the option is an error: "--sanitize builds Linux executables".
- `Toolchain.compile(src, exe, mm)` adds `--sanitize=address` when `self.sanitize and mm != "gc"`. A compile whose text contains "no clang resource directory with the AddressSanitizer runtime" ends the whole run: `sys.exit("FAIL no AddressSanitizer runtime: " + text)`.
- `run_exe(exe)` sets `ASAN_OPTIONS=detect_leaks=0:abort_on_error=0` when the toolchain sanitizes, beside `MALLOC_PERTURB_`. `RUN_TIMEOUT` and `COMPILE_TIMEOUT` are multiplied by 3 with `--sanitize`.

- [ ] **Step 1: Write the two seed programs.** `seeds/sanitize_double_free.ts` is `tslang/test/tester/sanitize/double_free.ts` (a double free planted under rc); `seeds/sanitize_clean.ts` is `tslang/test/tester/sanitize/clean.ts`. They are the fuzzer's own check that the sanitizer is seen.
- [ ] **Step 2: Run before the change**, in WSL with a Linux build of tslang: `python3 mm_fuzz.py --jobs 4 --out /tmp/fz replay seeds/sanitize_double_free.ts`. Record what it says today (with `MALLOC_PERTURB_` only, the double free may or may not show).
- [ ] **Step 3: Add the option** as the interfaces say.
- [ ] **Step 4: Run with `--sanitize`.** Expected: `replay seeds/sanitize_double_free.ts` reports an rc failure whose output holds `AddressSanitizer: attempting double-free`; `replay seeds/sanitize_clean.ts` reports none.
- [ ] **Step 5: Run 100 generated programs:** `python3 mm_fuzz.py --jobs 4 --sanitize --out /tmp/fz run --count 100 --seed 1300000`. Expected: it finishes, the counts of checked and accepted programs are non-zero, and each failure, if any, has a `repro.ts`. A failure here is a finding: write it down with its seed and go on with the plan; fixing it is separate work.
- [ ] **Step 6: Check the link-error path.** With `TSLANG_CLANG_RESOURCE_DIR=/nonexistent`, the run ends with "FAIL no AddressSanitizer runtime".
- [ ] **Step 7: Update the header comment of the file** (the paragraph on Linux and `MALLOC_PERTURB_`). Commit.

### Task 2: The workflow

**Files:**
- Create: `.github/workflows/fuzz-own-linux.yml`
- Read first: `.github/workflows/cmake-test-release-linux.yml` (the steps from "Install 3rd party - LLVM" to "Build" are copied as they are)

**Interfaces:**
- Triggers: `workflow_dispatch` with inputs `count` (default `300`) and `seed` (default empty: the run number times 1000), and `schedule` `cron: '30 20 * * 1'` (two hours after the weekly Linux test run, so they do not compete).
- One job, `ubuntu-22.04`, `timeout-minutes: 240`, with a matrix of four fuzz modes, `fail-fast: false`:

| `mode` | Fuzzer options |
| --- | --- |
| `plain` | (none) |
| `classes` | `--classes` |
| `deep` | `--deep` |
| `fallback-deep` | `--own-fallback --deep` |

- [ ] **Step 1: Write the workflow.** After the build step:

```yaml
    - name: Fuzz (${{ matrix.mode }})
      working-directory: ${{github.workspace}}
      shell: bash
      run: |
        seed="${{ inputs.seed }}"; [ -n "$seed" ] || seed=$(( ${{ github.run_number }} * 1000 ))
        echo "seed $seed, count ${{ inputs.count || 300 }}, mode ${{ matrix.mode }}"
        python3 tslang/test/fuzz/mm_fuzz.py --jobs 4 --sanitize ${{ matrix.options }} \
          --tslang __build/tslang/ninja/release/bin/tslang \
          --tslang-lib-path __build/tslang/ninja/release/lib \
          --gc-lib-path "$GC_LIB" \
          --out fuzz-out run --count ${{ inputs.count || 300 }} --seed "$seed" | tee fuzz.log
        grep -q "^failures: 0 " fuzz.log
    - name: Upload failures
      if: failure()
      uses: actions/upload-artifact@v4
      with:
        name: fuzz-failures-${{ matrix.mode }}
        path: fuzz-out/failures
```

The build folder is the Linux test workflow's (`__build/tslang/ninja/release`, its "Configure" step), and `--tslang-lib-path` is that folder's `lib`, which the sanitize tests pass as `-DTSLANG_LIB=${CMAKE_BINARY_DIR}/lib`. `$GC_LIB` is what CMake computes as `TEST_GC_LIBDIR` (`tslang/test/tester/CMakeLists.txt:80`: two levels above `BDWgc_DIR`, where the workflow's "Install GC" step installed the collector): the implementer sets it in the step's `env` from the install prefix that step uses, and checks the folder holds the collector's library before the fuzzer starts.

- [ ] **Step 2: Run it by hand** (`workflow_dispatch`, `count` 50) on the branch. Expected: four jobs, each printing its seed, "checked" and "own-accepted" counts above zero, and `failures: 0` or an uploaded artifact.
- [ ] **Step 3: Prove the gate bites.** On a scratch branch only, add a `ts.Release` twice in one rc path (or copy `seeds/sanitize_double_free.ts` into a `replay` step) and run the workflow: it must go red and upload the artifact. Delete the scratch branch.
- [ ] **Step 4: Commit the workflow.** Do not add it to the checks a pull request needs.

### Task 3: What to do with a red run, written down

**Files:**
- Modify: `docs/own-readiness.md` ("What is left", item 6; "How this was measured")
- Modify: `tslang/test/fuzz/mm_fuzz.py` (header: a paragraph "The weekly run")

- [ ] **Step 1: Write the procedure:** download the artifact; `mm_fuzz.py --sanitize replay <repro.ts>` in WSL; if it reproduces, it is a bug in the model the folder names (`own` or `rc`), fixed like any other and its `repro.ts` added to `tslang/test/tester/own` or `tests` with the fix; if it does not reproduce three times, note the seed in the readiness page and leave it.
- [ ] **Step 2: In the readiness page,** replace "fuzzing on Linux with a perturbing allocator as a routine run" with what now exists, and give the first three scheduled runs' figures when they are in.
- [ ] **Step 3: Commit.**

---

## Verification of this plan (2026-12-10)

Checked against `e8210c74`: `class Toolchain` and its `compile` (`mm_fuzz.py:123`, `:136`), `run_exe` and `MALLOC_PERTURB_` (`:158`), the options `--own-fallback`, `--classes`, `--deep`, `--tslang`, `--tslang-lib-path`, `--gc-lib-path`; the line `failures: 0 (see ...)` the fuzzer prints at the end of a run; `--sanitize=address` and `TSLANG_CLANG_RESOURCE_DIR` in `exe.cpp`; `sanitize-address.cmake` and its "SKIPPED" message; `tslang/test/tester/sanitize/double_free.ts` and `clean.ts`; the Linux workflow's triggers, its weekly `cron: '30 18 * * 1'`, `ubuntu-22.04`, `-j 4` and the swap step. From the release workflow's comments, the official LLVM Linux package has compiler-rt under `lib/clang/<major>/lib`. Not checked: that the sanitizer runtime is found on the CI runner without `TSLANG_CLANG_RESOURCE_DIR` (Task 2, Step 2 finds out), the real library paths on the runner, and how long 300 programs take under the sanitizer on a 4-core runner (the two ranges of 120 run today on Windows took 34 and 81 seconds without it).
