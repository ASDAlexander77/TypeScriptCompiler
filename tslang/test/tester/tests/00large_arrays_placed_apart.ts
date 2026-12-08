// Large arrays start at places of their own in a 4 KiB page (GitHub #1153): mimalloc gave every block past 64 KiB
// a page of its own, so four arrays grown alike had their elements at the same offset in a page, and a loop over
// them in step ran about 5 times slower (4K aliasing). The heap of rc, own and none (TypeScriptMimalloc): on Windows
// its process-heap entry points, on Linux the malloc it defines.
function placeInPage(a: number[]): u64 {
    return <u64><Opaque>ReferenceOf(a[0]) % 4096;
}

function main() {
    const n = 100000;
    const x: number[] = [], y: number[] = [], vx: number[] = [], vy: number[] = [];
    for (let i = 0; i < n; i++) {
        x.push(i);
        y.push(i * 2);
        vx.push(i * 3);
        vy.push(i * 4);
    }

    const places = [placeInPage(x), placeInPage(y), placeInPage(vx), placeInPage(vy)];
    for (let i = 0; i < places.length; i++) {
        for (let j = i + 1; j < places.length; j++) {
            assert(places[i] != places[j], "two large arrays start at the same place in a page");
        }
    }

    // the large blocks still grow, keep their elements and shrink as any block does
    for (let i = 0; i < n; i++) {
        assert(x[i] == i && y[i] == i * 2 && vx[i] == i * 3 && vy[i] == i * 4, "elements kept");
    }

    x.length = 10;
    assert(x.length == 10 && x[9] == 9, "shrunk");
    x.length = 200000;
    assert(x[9] == 9 && x[10] == 0 && x[199999] == 0, "grown again, zeroed");

    const z: number[] = [];
    z.length = 50000;
    assert(z[0] == 0 && z[49999] == 0, "a large zeroed block");

    print("done.");
}
