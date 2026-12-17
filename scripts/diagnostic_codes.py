#!/usr/bin/env python3
"""Numbers tslang's own errors and warnings: tslang(N).

Every `emitError(...)` / `emitWarning(...)` in the compiler's sources gets `<< TSLANG_CODE(N)` right after the call,
so the message starts with "[tslang(N)] "; the diagnostic handler (SourceMgrDiagnosticHandlerEx::emit) moves it to
the end of the message's first line, where people and the VS Code extension read it:

    d.ts:1:17: error: type '"x"' is not assignable to type 'number' [tslang(20001)]

A number names a kind of message: sites whose messages have the same text (their string literals, in order) share
it. The numbers live in the sources, next to the messages; this script only gives numbers to the sites that have
none, so it is safe to run again after a merge or a rebase: a new site with the text of an old one gets the old
number, any other new site the next free one. Numbers are never reused.

    python scripts/diagnostic_codes.py            # number the sites without a number, rewrite docs/diagnostic-codes.md
    python scripts/diagnostic_codes.py --check    # list the sites without a number (exit 0: it is a report)

tslang's own numbers start at 20001, clear of the numbers tsc uses. The parser's messages keep tsc's number
(TS1005 and so on shows as tslang(1005)): the parser is tsc's, ported. Diagnostics of MLIR itself (an op verifier's
emitOpError) and remarks carry no number.
"""

import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SOURCE_DIRS = ['tslang/lib', 'tslang/include']
EXTENSIONS = ('.cpp', '.h')
FIRST_CODE = 20001
DOC = 'docs/diagnostic-codes.md'

CALL = re.compile(r'(?<![A-Za-z0-9_])emit(Error|Warning)\(')
CODE = re.compile(r'TSLANG_CODE\((\d+)\)')


def skip_string(text, i):
    """i at the opening quote of a string or char literal (raw strings included); returns the index after it."""
    quote = text[i]
    if quote == '"' and i > 0 and text[i - 1] == 'R':
        m = re.match(r'"([^()\\ ]{0,16})\(', text[i:])
        if m:
            end = text.index(')' + m.group(1) + '"', i)
            return end + len(m.group(1)) + 2
    i += 1
    while i < len(text):
        c = text[i]
        if c == '\\':
            i += 2
            continue
        if c == quote:
            return i + 1
        if c == '\n':
            return i
        i += 1
    return i


def code_mask(text):
    """A copy of text with comments blanked, so calls in comments are not seen (strings stay)."""
    out = list(text)
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in '"\'':
            if c == "'" and i > 0 and text[i - 1].isdigit():
                # a digit separator (1'000) is not a char literal
                i += 1
                continue
            i = skip_string(text, i)
            continue
        if text.startswith('//', i):
            j = text.find('\n', i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = ' '
            i = j
            continue
        if text.startswith('/*', i):
            j = text.find('*/', i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != '\n':
                    out[k] = ' '
            i = j
            continue
        i += 1
    return ''.join(out)


def match_paren(text, i):
    """i at '('; returns the index of its ')' and the top-level argument spans."""
    depth = 0
    args = []
    start = i + 1
    while i < len(text):
        c = text[i]
        if c in '"\'':
            if c == "'" and text[i - 1].isdigit():
                i += 1
                continue
            i = skip_string(text, i)
            continue
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
            if depth == 0:
                if text[start:i].strip():
                    args.append((start, i))
                return i, args
        elif c == ',' and depth == 1:
            args.append((start, i))
            start = i + 1
        i += 1
    raise ValueError('unbalanced call')


def statement_end(text, i):
    """The ';' (or the block's end) after i at depth 0."""
    depth = 0
    while i < len(text):
        c = text[i]
        if c in '"\'':
            if c == "'" and text[i - 1].isdigit():
                i += 1
                continue
            i = skip_string(text, i)
            continue
        if c in '([{':
            depth += 1
        elif c in ')]}':
            if depth == 0:
                return i
            depth -= 1
        elif c == ';' and depth == 0:
            return i
        i += 1
    return i


STRING = re.compile(r'"((?:[^"\\\n]|\\.)*)"')


def literals(text):
    """The string literals in text; adjacent ones ("a " "b", one literal to C++) are joined."""
    found = []
    last_end = None
    for m in STRING.finditer(text):
        if found and text[last_end:m.start()].strip() == '':
            found[-1] += m.group(1)
        else:
            found.append(m.group(1))
        last_end = m.end()
    return found


class Site:
    def __init__(self, path, line, kind, call_end, args, member, stmt, code):
        self.path = path
        self.line = line
        self.kind = kind  # 'Error' | 'Warning'
        self.call_end = call_end  # index of the call's ')'
        self.args = args
        self.member = member  # op.emitError / op->emitError: its one argument is the message
        self.stmt = stmt  # text from the call to the statement's end
        self.code = code

    def message_args(self):
        """The argument spans that are message text, not a location."""
        if self.member:
            return self.args
        return self.args[1:]

    def key(self, text):
        parts = []
        for a, b in self.message_args():
            parts += literals(text[a:b])
        parts += literals(self.stmt)
        parts = [p for p in parts if not p.startswith('[tslang(')]
        if not parts:
            return None
        return self.kind + ':' + '…'.join(parts)


def find_sites(path, text):
    masked = code_mask(text)
    sites = []
    for m in CALL.finditer(masked):
        start = m.start()
        before = masked[:start].rstrip()
        member = before.endswith('.') or before.endswith('->')
        qualified = before.endswith('::')
        paren = m.end() - 1
        try:
            close, args = match_paren(text, paren)
        except ValueError:
            continue
        # an unqualified call inside an op's own method (TypeScriptOps.cpp) is the op's emitError(message)
        if not member and not qualified and args and text[args[0][0]:args[0][1]].strip().startswith('"'):
            member = True
        end = statement_end(text, close + 1)
        stmt = text[close + 1:end]
        code = None
        cm = re.match(r'\s*<<\s*TSLANG_CODE\((\d+)\)', stmt)
        if cm:
            code = int(cm.group(1))
        elif re.match(r'\s*<<\s*parserCode\(', stmt):
            continue  # the parser's message: tsc's own number (MLIRGenModule.cpp)
        line = text.count('\n', 0, start) + 1
        sites.append(Site(path, line, m.group(1), close, args, member, stmt, code))
    return sites


def source_files():
    for d in SOURCE_DIRS:
        for dirpath, _, files in os.walk(os.path.join(ROOT, d)):
            for f in sorted(files):
                if f.endswith(EXTENSIONS):
                    yield os.path.join(dirpath, f)


def read(path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return f.read()


def write(path, text):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)


def streamed(msg):
    """A message argument as the right side of <<: in parentheses unless it is one literal or name."""
    if re.fullmatch(r'"(?:[^"\\\n]|\\.)*"(\s*"(?:[^"\\\n]|\\.)*")*', msg) or re.fullmatch(r'[A-Za-z_][\w.:>-]*(\(\))?', msg):
        return msg
    return f'({msg})'


def rel(path):
    return os.path.relpath(path, ROOT).replace('\\', '/')


def main():
    check = '--check' in sys.argv
    files = sorted(source_files(), key=rel)
    texts = {p: read(p) for p in files}
    all_sites = {p: find_sites(p, texts[p]) for p in files}

    by_key = {}
    used = set()
    for p in files:
        for s in all_sites[p]:
            if s.code is not None:
                used.add(s.code)
                k = s.key(texts[p])
                if k is not None:
                    by_key.setdefault(k, s.code)

    missing = [(p, s) for p in files for s in all_sites[p] if s.code is None]
    if check:
        for p, s in missing:
            print(f'{rel(p)}:{s.line}: emit{s.kind} without TSLANG_CODE')
        print(f'{len(missing)} site(s) without a number')
        return 0

    next_code = max(used | {FIRST_CODE - 1}) + 1
    for p in files:
        text = texts[p]
        edits = []
        for s in all_sites[p]:
            if s.code is not None:
                continue
            if re.match(r'\s*(\.|->)', s.stmt):
                # emitError(loc, "x").attachNote(...): `<<` would bind to the call's member; number it by hand,
                # (emitError(loc) << TSLANG_CODE(n) << "x").attachNote(...)
                print(f'{rel(p)}:{s.line}: emit{s.kind}(...) followed by a member call: number it by hand')
                continue
            k = s.key(text)
            code = by_key.get(k) if k is not None else None
            if code is None:
                code = next_code
                next_code += 1
                if k is not None:
                    by_key[k] = code
            s.code = code
            marker = f'TSLANG_CODE({code})'
            if s.member and s.args:
                # op->emitError(msg) -> op->emitError() << TSLANG_CODE(n) << msg
                a = s.args[0][0]
                b = s.args[-1][1]
                msg = streamed(text[a:b].strip())
                edits.append((a, s.call_end + 1, f') << {marker} << {msg}'))
            elif not s.member and len(s.args) >= 2:
                # emitError(loc, msg) -> emitError(loc) << TSLANG_CODE(n) << msg
                a = s.args[0][1]
                b = s.args[-1][1]
                msg = streamed(text[s.args[1][0]:b].strip())
                edits.append((a, s.call_end + 1, f') << {marker} << {msg}'))
            else:
                edits.append((s.call_end + 1, s.call_end + 1, f' << {marker}'))
        if edits:
            for a, b, new in sorted(edits, reverse=True):
                text = text[:a] + new + text[b:]
            write(p, text)
            texts[p] = text
            print(f'{rel(p)}: {len(edits)} numbered')

    write_doc(files, texts)
    return 0


def write_doc(files, texts):
    rows = {}
    for p in files:
        for s in find_sites(p, texts[p]):
            if s.code is None:
                continue
            k = s.key(texts[p])
            text = k.split(':', 1)[1] if k else '(text made at run time)'
            entry = rows.setdefault(s.code, {'kind': s.kind.lower(), 'text': text, 'where': []})
            name = os.path.basename(p)
            if name not in entry['where']:
                entry['where'].append(name)
    lines = [
        '# tslang diagnostic codes',
        '',
        "Every error and warning tslang itself reports ends with its number, `[tslang(N)]`, and the VS Code",
        "extension shows it as `tslang(N)`, so tslang's messages are told apart from those of VS Code's own",
        "TypeScript checker (`ts(N)`). tslang's own numbers start at 20001. The parser's messages keep tsc's",
        "number (`tslang(1005)` is tsc's TS1005), because the parser is tsc's.",
        '',
        'The numbers are written in the sources (`<< TSLANG_CODE(N)` after `emitError`/`emitWarning`).',
        '`python scripts/diagnostic_codes.py` numbers new sites (same text, same number) and rewrites this file;',
        '`--check` lists the sites that have no number yet.',
        '',
        'In the text, `…` stands for the parts of the message made at compile time (names, types).',
        '',
        '| Code | Kind | Message | Where |',
        '|---:|---|---|---|',
    ]
    for code in sorted(rows):
        r = rows[code]
        text = r['text'].replace('|', '\\|').replace('\\"', '"').replace('\\n', ' ')
        where = ', '.join(r['where'][:3]) + (f' (+{len(r["where"]) - 3})' if len(r['where']) > 3 else '')
        lines.append(f'| {code} | {r["kind"]} | {text} | {where} |')
    write(os.path.join(ROOT, DOC), '\n'.join(lines) + '\n')
    print(f'{DOC}: {len(rows)} codes')


if __name__ == '__main__':
    sys.exit(main())
