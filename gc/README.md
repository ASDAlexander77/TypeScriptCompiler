# The collector tslang links

tslang's `-mm=gc` programs, and the compiler itself, link the Boehm-Demers-Weiser collector
(bdwgc) as it is released, with the patches of `patches/<version>` applied.

Every build of the collector goes through `CMakeLists.txt` of this folder - the
`scripts/build_gc_*` scripts and the workflows all configure it, with the collector's own options:

```
cmake <repo>/gc -G Ninja -DCMAKE_INSTALL_PREFIX=<repo>/3rdParty/gc/release -Denable_threads=ON ...
```

It takes the release from `3rdParty/gc-<version>` (where `prepare_3rdParty*` unpacks it), copies it
into the build folder, applies the patches to the copy with `git apply` and builds the copy. The
unpacked release is never changed. A patch that does not apply stops the configure. The copy is
made again when a patch changes.

| Option | Meaning |
| --- | --- |
| `-DTSLANG_GC_VERSION=8.2.12` | the release to build; its patches are in `patches/<version>` |
| `-DTSLANG_GC_SOURCE_DIR=<folder>` | where the release was unpacked, when not `3rdParty/gc-<version>` |

The install has one file more than the collector's own: `tslang-gc-patches.txt`, a line
`<patch file> <sha256>` for each patch the collector was built with.

## The patches

**0001 - mark helpers join only when there is enough to mark.** With parallel marking every
collection wakes the helper threads and waits for them. For a small heap that costs more than the
marking: a program that keeps little ran 15-45% slower with helpers than with one marker (#2468).
A collection is now marked by the collecting thread alone when the last collection found less than
2 MiB alive in objects that may hold pointers - the path the collector already has for a collection
that may be stopped. `GC_MARK_HELP_MIN_KB` in the environment sets another size, in KiB; `0` is the
released behaviour.

**0002 - Windows: the builder event is set only for a waiter.** Every free list built outside the
allocation lock ended with `SetEvent`, a system call, though a thread waits for that event only
when a collection starts while a list is being built (#2475).

Time of a loop of short-lived allocations, Windows, ms (best of nine):

| Program | Released | 0001 | 0001 and 0002 |
| --- | --- | --- | --- |
| 10M objects of three numbers | 160 | 122 | 108 |
| 4M arrays of 8 numbers | 146 | 106 | 88 |
| 5M short strings | 102 | 89 | 83 |
| 6M objects beside 300K kept ones | 115 | 115 | 104 |
| tree of 4M nodes, built and walked | 138 | 135 | 126 |

**0003 - Windows: module data is looked for only after a module change.** At the start of every
collection the roots of the loaded modules were dropped and found again by asking `VirtualQuery`
about every region of the address space. The loader now tells when a module is loaded or unloaded
(`LdrRegisterDllNotification`), and the search is made only then (#2478). With
`GC_SEARCH_MODULES_ALWAYS` set in the environment it is made at every collection, the released
behaviour.

| Program, 0001 and 0002 against all three, ms | Before | With 0003 |
| --- | --- | --- |
| `a.slice(10, 500)` 500K times | 270 | 177 |
| `a.concat(a)` of 100 numbers 500K times | 165 | 117 |

The loader reports a module unloaded before it takes its pages away, so a module so reported is
remembered until a search sees its image gone, and until then the search is made every time.

`test/late_module` checks what the patch must keep: objects held only by the data of a module
loaded after the collector started stay alive over a thousand collections, are freed once the
module is unloaded, and are kept again when it is loaded once more; and a collection made between
the loader's report of an unload and the unmapping leaves no root that names the pages taken away
(without the list of modules being unloaded the program faults at the next collection, again and
again). Build it against an installed
collector and run `late.exe` beside `latedll.dll`:

```
cmake -S gc/test/late_module -B <build> -DGCINST=<the collector's install folder>
cmake --build <build> --config Release
```

## A new patch, a new release

Change the files of a copy of the release, and write the difference with paths from the release's
top folder (`a/mark.c`, `b/mark.c`) into `patches/<version>/NNNN-what-it-does.patch`. Patches
are applied in the order of their names. They are kept with LF line ends (`.gitattributes`), as the
release's sources are.

For a new bdwgc release, copy the patches into `patches/<new version>` and bring each up to
date: the configure refuses a version that has no patches, so that none is lost on the way.
