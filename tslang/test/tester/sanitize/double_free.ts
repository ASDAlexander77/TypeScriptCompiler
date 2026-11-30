// --sanitize=address: a block freed twice is reported (sanitize-address.cmake runs it under -mm=rc, where malloc
// is the C library's, which the sanitizer replaces)
@dllimport declare function malloc(size: int): Opaque;
@dllimport declare function free(p: Opaque): void;

function main() {
    const p = malloc(16);
    free(p);
    free(p);
    print("done.");
}
