// mm_fuzz.py --sanitize: the fuzzer's own check that AddressSanitizer is seen - a block freed twice, under rc and own
// (where malloc is the C library's, which the sanitizer replaces). Replay it by name; it is a failure by design.
// gc is the reference and is built without the sanitizer. Copied from tester/sanitize/double_free.ts.
@dllimport declare function malloc(size: int): Opaque;
@dllimport declare function free(p: Opaque): void;

function main() {
    const p = malloc(16);
    free(p);
    free(p);
    print("done.");
}
