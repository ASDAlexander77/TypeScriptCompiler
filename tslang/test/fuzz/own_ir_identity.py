#!/usr/bin/env python3
"""Proves that a change to OwnershipInferencePass changes no decision: the IR and the diagnostics of every test,
under -mm=own and under -mm=own --own-fallback=count, before and after (docs/superpowers/plans/
2026-12-10-own-inference-driver.md, Task 1).

    own_ir_identity.py --tslang EXE --tests DIR --out DIR snapshot NAME
    own_ir_identity.py --out DIR compare NAME1 NAME2

`snapshot` copies DIR and DIR/../own to one fixed temporary folder (whole, so what a test imports is there too; the
same folder each time, as a hash of a module's path is part of some symbols' names) and, for each
`.ts` file there and each mode, keeps the stdout of `--emit=mlir-affine --no-default-lib --opt --opt_level=3 -o -` and
its stderr, with the temporary folder's path replaced by a fixed word. Nothing else is normalised: the same compiler
on the same input gives the same SSA numbers, and a change in them is a change in the order of work worth seeing.

`compare` prints the files whose stdout or stderr differ and exits 1 if any do. The files in UNSTABLE differ between
two runs of one compiler; their stderr is compared as sorted lines.
"""

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile

MODES = {
    "own": ["-mm=own"],
    "own-fallback": ["-mm=own", "--own-fallback=count"],
}

# file name -> why its output is not the same between two runs of one compiler (Task 1, Step 2)
UNSTABLE = {
}

PLACEHOLDER = "<TESTS>"


def normalise(text, folder):
    # (as written, with `/`, and escaped in a module's name: `\\\\`)
    for form in sorted({folder, folder.replace("\\", "/"), folder.replace("/", "\\"), folder.replace("\\", "\\\\")}, key=len, reverse=True):
        text = text.replace(form, PLACEHOLDER)
    return text


def run_one(tslang, folder, relative, mode, timeout):
    path = os.path.join(folder, relative)
    cmd = [tslang, "--emit=mlir-affine", "--no-default-lib", "--opt", "--opt_level=3", *MODES[mode],
           os.path.basename(path), "-o", "-"]
    try:
        done = subprocess.run(cmd, cwd=os.path.dirname(path), capture_output=True, timeout=timeout)
        out, err = done.stdout, done.stderr
        status = "exit %d\n" % done.returncode
    except subprocess.TimeoutExpired:
        out, err, status = b"", b"", "timeout\n"

    decode = lambda data: data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return normalise(decode(out), folder), status + normalise(decode(err), folder)


def snapshot(args):
    tests = os.path.abspath(args.tests)
    own = os.path.join(os.path.dirname(tests), "own")
    target = os.path.join(args.out, args.name)
    if os.path.exists(target):
        shutil.rmtree(target)

    # the same folder every time: a hash of a module's path is part of some symbols' names (`__decls_<name>_<hash>`)
    folder = os.path.join(tempfile.gettempdir(), "own_ir_identity_work")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    try:
        files = []
        for source in (tests, own):
            copy = os.path.join(folder, os.path.basename(source))
            shutil.copytree(source, copy)
            files += [os.path.join(os.path.basename(source), name) for name in sorted(os.listdir(copy)) if name.endswith(".ts")]

        jobs = [(relative, mode) for relative in files for mode in MODES]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_one, args.tslang, folder, relative, mode, args.timeout): (relative, mode)
                       for relative, mode in jobs}
            for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
                relative, mode = futures[future]
                out, err = future.result()
                stem = os.path.join(target, mode, relative.replace("/", "__").replace("\\", "__"))
                os.makedirs(os.path.dirname(stem), exist_ok=True)
                with open(stem + ".out", "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(out)
                with open(stem + ".err", "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(err)
                if count % 500 == 0:
                    print("%d/%d" % (count, len(jobs)), flush=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    print("%s: %d files x %d modes -> %s" % (args.name, len(files), len(MODES), target))
    return 0


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def compare(args):
    first = os.path.join(args.out, args.first)
    second = os.path.join(args.out, args.second)
    # (a misspelt name is not two equal snapshots)
    for name, root in ((args.first, first), (args.second, second)):
        if not all(os.path.isdir(os.path.join(root, mode)) for mode in MODES):
            print("no snapshot %s in %s" % (name, args.out))
            return 2
    differ = []
    for mode in MODES:
        names = set()
        for root in (first, second):
            if os.path.isdir(os.path.join(root, mode)):
                names |= set(os.listdir(os.path.join(root, mode)))
        for name in sorted(names):
            a = read(os.path.join(first, mode, name))
            b = read(os.path.join(second, mode, name))
            if name.endswith(".err") and name[:-len(".err")].split("__")[-1] in UNSTABLE and a is not None and b is not None:
                a, b = sorted(a.splitlines()), sorted(b.splitlines())
            if a != b:
                differ.append("%s %s" % (mode, name))

    for line in differ:
        print(line)
    print("%d differences" % len(differ))
    return 1 if differ else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tslang")
    parser.add_argument("--tests")
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=120)
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("snapshot")
    take.add_argument("name")
    against = commands.add_parser("compare")
    against.add_argument("first")
    against.add_argument("second")
    args = parser.parse_args()
    if args.command == "snapshot":
        if not args.tslang or not args.tests:
            parser.error("snapshot needs --tslang and --tests")
        return snapshot(args)
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
