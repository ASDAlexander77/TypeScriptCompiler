// The strings of a generic tag (`id\`t0\``) were known by the address of the array made of them, after it was freed:
// an array made later at that address - the arguments of `callAny(...)` in the function's next pass - was taken for
// them, and the compiler failed with bad_alloc. It depended on where the heap put the array: a compile in four or so.
function callAny(a: any) { return a(5); }

function id<T>(x: T) { return x; }

function main() {
    let n = 0;
    n += callAny(x => x + 1) as number;
    n += id`t0`.length;
    n += callAny(x => x + 2) as number;
    n += id`t1`.length;
    assert(n == 15);
    print("done.");
}
