# Object types as references, stage 2: suite fallout (2026-12-11)

Object type literals (`{ x: number }` written as a type) are `!ts.object<!ts.tuple<...>>`
(MLIRGenTypes.cpp, getTypeByTypeReference of a TypeLiteral). Full ctest, Windows Release, at the same time:

- flipped: 981 of 11030 fail;
- baseline (`TSLANG_OBJECT_VALUES=1`): 225 fail, mostly timeouts from load.

768 failures are new, from 248 distinct programs. Compile-test errors, grouped (count = lines):

| Group | Lines | First lead |
|---|---|---|
| `-mm=own`: "a value takes a second reference" | ~200 | own has no borrow/move facts for `!ts.object` of a tuple |
| "can't resolve name: acc / combined / c / obj / present" | ~200 | follow-on errors. The first one is cross-module: the declarations printed for an exported object show its type as `[]` ("'addBase' field can't be found ... in object '[]'"), so DeclarationPrinter must print `!ts.object<tuple>` as `{ ... }` |
| module verification error | 34 | not looked at yet |
| "property access on object storage type ... is not supported" | ~30 | access through `!ts.object<!ts.object<...>>` (double wrap) and objects holding functions |
| narrowing `in` / `typeof` / discriminant on object types ("Can't ... of type {kind, r}") | ~50 | the union and narrowing code expects tuples |
| unions of object types (op type `[..]` can't ...) | ~15 | union casts of `!ts.object` members |

`lld: could not open *.obj` lines come after a compile error, not a separate cause.
Logs: `__build/tslang/windows-msbuild-2026-release/{ctest-refs,ctest-values,cn-out}.log`, `new-names.txt`.
