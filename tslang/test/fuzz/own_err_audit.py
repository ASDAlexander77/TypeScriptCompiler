#!/usr/bin/env python3
# What -mm=own still refuses, by message: compiles each own_err_*.ts of the tests folder (on a copy, since a
# compile writes its output beside the source) with --emit=llvm --no-default-lib --opt --opt_level=3 -mm=own, and
# with --flag also --own-fallback=count, and writes a table of the first error of each refused file, its names
# elided, with the count and the files. The table of 2026-12-10 is
# docs/superpowers/specs/2026-12-10-own-fallback-refusals.md.
#
#   own_err_audit.py --tslang EXE --tests DIR --out FILE.md [--flag] [--family TEXT] [--sources DIR] [--jobs J]
#
# --family lists only the files whose elided first error contains TEXT (a family of the table), one per line,
# for the work on that family (docs/superpowers/specs/2026-11-22-own-rc-fallback-design.md, "Adding a family").
# --sources (the compiler's source folder, tslang/) fills the "Raised by" column: the files that hold the longest
# literal piece of the message - inference (OwnershipInference*), the signature pass (OwnershipSignature*), MLIRGen,
# or the file's name. --rc-ops fills "rc op to keep" from the group's first file: the retains and releases rc's IR has
# (kind and source position, the file's own lines only) that own's has not before inference (--own-skip-inference).
# "all" means own's IR holds each of rc's, so a count can keep them; a list is what a repair would have to add (the
# fallback design's constraint 5: where own makes no local and no retain, nothing can be kept).

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile

ERROR = re.compile(r"^.*?\.ts:\d+:\d+: error: (.*)$")


def elide(message):
    """The message with its names, numbers and types elided, so files refused for the same reason group together."""
    # (the message's number, [tslang(N)] at its end, goes: the source is searched for the text)
    message = re.sub(r"\s*\[tslang\(\d+\)\]$", "", message)
    # (a quoted name starts after a space, an open bracket or the start, so "X's" in a word is left alone)
    message = re.sub(r"(?:(?<=^)|(?<=[\s(\[]))'[^']*'(?=[\s.,;:)\]]|$)", "'X'", message)
    message = re.sub(r"`[^`]*`", "`X`", message)
    message = re.sub(r"\b\d+\b", "N", message)
    return message.strip()


SOURCES = {}


def source_texts(sources):
    """Each source file's text, its string literals joined across lines, read once."""
    if not SOURCES:
        for root, _, files in os.walk(sources):
            for name in files:
                if name.endswith((".cpp", ".h")):
                    try:
                        text = open(os.path.join(root, name), encoding="utf-8", errors="replace").read()
                    except OSError:
                        continue
                    SOURCES[name] = text + "\n" + re.sub(r'"\s*\n\s*"', "", text)
    return SOURCES


def place_of(name):
    if name.startswith("OwnershipInference"):
        return "inference"
    if name.startswith("OwnershipSignature"):
        return "signature pass"
    if name.startswith("MLIRGen"):
        return "MLIRGen"
    return name


def raised_by(message, sources):
    """Where the message is raised: the source files holding the longest run of its words (names elided), at least
    four words - a message is often put together from pieces, and none of them is the whole."""
    texts = source_texts(sources)
    words = message.split()
    for size in range(len(words), 3, -1):
        found = set()
        for start in range(0, len(words) - size + 1):
            run = " ".join(words[start:start + size])
            if "'X'" in run or "`X`" in run:
                continue
            for name, text in texts.items():
                if run in text:
                    found.add(place_of(name))
        if found:
            return ", ".join(sorted(found))
    return "?"


COUNT_OP = re.compile(r'"(ts\.(?:Retain|RetainSlot|Release|ReleaseSlot))".*loc\((?:callsite\()?"([^"]*)":(\d+):(\d+)')


def count_ops(tslang, path, mm):
    cmd = [tslang, "--emit=mlir-affine", "--no-default-lib", "--mlir-print-debuginfo",
           "--mlir-print-local-scope"] + mm + [os.path.basename(path)]
    try:
        p = subprocess.run(cmd, cwd=os.path.dirname(path), capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return None
    ops = {}
    base = os.path.basename(path)
    # (the IR is printed on stderr; a path in a location has its backslashes doubled)
    for line in (p.stdout + p.stderr).decode("utf-8", "replace").split("\n"):
        m = COUNT_OP.search(line)
        if m and os.path.basename(m.group(2).replace("\\\\", "/").replace("\\", "/")) == base:
            key = "%s@%s:%s" % (m.group(1)[3:], m.group(3), m.group(4))
            ops[key] = ops.get(key, 0) + 1
    return ops


def rc_ops_missing(tslang, path):
    rc = count_ops(tslang, path, ["-mm=rc"])
    own = count_ops(tslang, path, ["-mm=own", "--own-skip-inference"])
    if rc is None or own is None:
        return "?"
    missing = sorted(k for k, n in rc.items() if own.get(k, 0) < n)
    return "all" if not missing else "missing " + " ".join(missing[:4]) + (" ..." if len(missing) > 4 else "")


def compile_one(tslang, path, flag):
    cmd = [tslang, "--emit=llvm", "--no-default-lib", "--opt", "--opt_level=3", "-mm=own"]
    if flag:
        cmd.append("--own-fallback=count")
    cmd += [os.path.basename(path), "-o", os.devnull]
    try:
        p = subprocess.run(cmd, cwd=os.path.dirname(path), capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "timeout", None
    text = (p.stdout + p.stderr).decode("utf-8", "replace").replace("\r\n", "\n")
    if p.returncode == 0:
        return "ok", None
    for line in text.split("\n"):
        m = ERROR.match(line)
        if m:
            return "refused", m.group(1)
    # no diagnostic: the compiler's own failure
    return "crash", text.strip().split("\n")[-1][:200] if text.strip() else "exit %d" % p.returncode


def main():
    ap = argparse.ArgumentParser(description="Table of what -mm=own (with --flag: and --own-fallback=count) refuses")
    ap.add_argument("--tslang", required=True)
    ap.add_argument("--tests", required=True, help="the folder of own_err_*.ts (tslang/test/tester/own)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flag", action="store_true", help="compile with --own-fallback=count")
    ap.add_argument("--family", help="list the files whose elided first error contains this text")
    ap.add_argument("--rc-ops", action="store_true", help="fill the rc op to keep column from each group's first file")
    ap.add_argument("--sources", help="the compiler's sources (tslang/): fills the Raised by column")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    tslang = os.path.abspath(args.tslang)
    names = sorted(f for f in os.listdir(args.tests) if f.startswith("own_err_") and f.endswith(".ts"))
    if not names:
        sys.exit("FAIL no own_err_*.ts in " + args.tests)
    work = tempfile.mkdtemp(prefix="own_err_audit_")
    try:
        # (all of the folder: a test may import a file beside it)
        for name in os.listdir(args.tests):
            if name.endswith((".ts", ".d.ts")):
                shutil.copy(os.path.join(args.tests, name), work)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            results = dict(zip(names, ex.map(lambda n: compile_one(tslang, os.path.join(work, n), args.flag), names)))
            firsts = {}
            for name, (status, message) in sorted(results.items()):
                if status == "refused":
                    firsts.setdefault(elide(message), name)
            rcops = {}
            if args.rc_ops:
                keys = sorted(firsts)
                rcops = dict(zip(keys, ex.map(lambda k: rc_ops_missing(tslang, os.path.join(work, firsts[k])), keys)))
    finally:
        shutil.rmtree(work, ignore_errors=True)

    groups = {}
    for name, (status, message) in results.items():
        if status == "refused":
            groups.setdefault(elide(message), []).append(name)
        elif status in ("crash", "timeout"):
            groups.setdefault("(compiler failure) " + status, []).append(name)

    if args.family:
        for message, files in sorted(groups.items()):
            if args.family in message:
                for f in files:
                    print(f)
        return 0

    compiled = sum(1 for s, _ in results.values() if s == "ok")
    refused = len(names) - compiled
    with open(args.out, "w", newline="\n", encoding="utf-8") as f:
        f.write("# What -mm=own%s refuses, by first error\n\n" % (" --own-fallback=count" if args.flag else ""))
        f.write("`own_err_audit.py%s`: %d `own_err` files, %d compile, %d refused under %d messages.\n\n"
                % (" --flag" if args.flag else "", len(names), compiled, refused, len(groups)))
        f.write("| Files | First error (names elided) | Raised by | rc op to keep | Files |\n")
        f.write("| ---: | --- | --- | --- | --- |\n")
        for message, files in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            where = raised_by(message, args.sources) if args.sources else ""
            f.write("| %d | %s | %s | %s | %s |\n" % (len(files), message.replace("|", "\\|"), where, rcops.get(message, ""),
                                                ", ".join(n[len("own_err_"):-3] for n in sorted(files))))
    print("%d own_err files: %d compile, %d refused under %d messages -> %s"
          % (len(names), compiled, refused, len(groups), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
