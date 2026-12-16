# Exported symbols carry their module (#1577)

## Problem

Two imported modules that export the same name fail with `redefinition of symbol`, in the compiler and again at the link.
There is no per-module scope: an imported module's declarations are generated at the importer's top level.

## Ruling (2026-12-16)

Every exported name's symbol carries its module. A function marked for another language (`@dllexport`, or an explicit
symbol name, `@dllname`) keeps its plain name.

## Design: a module is a namespace

A file with an `import` or an `export` at its top level is generated inside a namespace of its own, whether it is the file
being compiled or an imported one. The symbols of its functions, classes, globals and generics then come out as
`<module>.<name>` from the code that names a namespace's members today.

- **Module name**: `moduleSymbolSuffix`, the file's stem and a hash of its path (`m1_<hash>`), which the `__decls_` symbols
  use already. The stem alone is not enough: `a/index.ts` and `b/index.ts`.
- **`import { a, b as c }`, default imports**: names of the importing module only, each bound to the other module's member,
  as `bindAmbientModuleImport` binds those of a `declare module "m"`.
- **`import * as M`**: M is the module's namespace, not an empty one that looks names up at the top level.
- **`import "./m"`**: 83 test files have such an import, and most then use the names, which TypeScript refuses. USER RULING 2026-12-16: they stay
  visible, looked up last, so existing programs compile.
- **`export ... from`, `export *`**: bindings in the re-exporting module to the other's members.

Names that are not exported carry the module too. Their symbols are visible in debug builds, and on Linux a shared
library's private `hidden` was replaced by the program's (#1579).

Plain, as now: `main`; `@dllexport` and `@dllname` functions; `declare`d names; files with no import or export (scripts) and
`/// <reference>`d ones, the default library among them.

`FileOwnNames` (#1542) has nothing left to do where a module is a namespace, and goes.

## Found by writing modules as namespaces by hand (no compiler change)

Right under gc, rc and own: functions, constants, `let` shared with its module, classes, subclasses, statics, interfaces,
type aliases, enums, generic functions, generators, overloads, arrows, object literals, module code, default exports.

Wrong: `import G = m1.G; new G<string>("g")` of a generic class: `can't resolve name: G`.

## To check

- Class names a program can see: `print(object)`, uncaught errors and `.constructor.name` must say `K`, not `m1_<hash>.K`.
- Compiler messages and `--di` names: the source's name.
- Shared libraries: the `.d.ts` beside one declares its names in the module's namespace. A library built by an older
  compiler has plain names: rebuilt, or refused with a clear message.
- JIT cache: its version changes; manifests and declared modules name modules the same way.
- Import cycles; a diamond; `import type`; two `index.ts`.
- Android, wasm, and Linux loader scripts that list symbols.

## Where

- **Enter the module's namespace**: `mlirGenInclude` around its discovery and its code generation of the import, and the
  same two calls for the file being compiled (`MLIRGenModule.cpp`). Not for a `/// <reference>`d file.
- **Bind imported names**: `mlirGenImportBindings` fills the importing module's maps, in place of `getImportAliasMap` by
  plain name; `import * as M` drops `isModuleImport` (`MLIRGenAccessCall.cpp`, the `NamespaceType` case).
- **Look up**: the two resolvers in `MLIRGenVariables.cpp`, types and values. Both need generic classes, interfaces and
  functions through an import, and, after the root namespace, the modules of bare imports (the ruling above).
- **Tests for the root namespace**: `main` (`MLIRGenFunctions.cpp`), ambient modules (`mlirGenNamespace`), and globals
  (`MLIRGenImpl.h`) ask `currentNamespace == rootNamespace`; each means "a module's top level".
- **Shared libraries**: `mlirGenImportSharedLib` reads each module's declarations in that module's namespace.
