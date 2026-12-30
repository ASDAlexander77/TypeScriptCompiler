// `a as number[]` of an `any` that is only read: the array held is not counted, one made of its elements is given
// back after the last read (#2766).
function size(a: any): number { return (a as number[]).length; }
function at(a: any, i: number): number { return (a as number[])[i]; }
function ends(a: any): number { const n = (a as number[]).length; return (a as number[])[0] + (a as number[])[n - 1]; }

const halves: number[] = [1.5, 2, 4];
const mixed: any[] = [7, 8.5];
for (let i = 0; i < 100; i++) {
    assert(size(halves) == 3);
    assert(size([i, i + 1]) == 2);          // held as 32-bit integers: a new array is made
    assert(size(mixed) == 2);
    assert(at(halves, 1) == 2);
    assert(at([i, i + 1], 1) == i + 1);
    assert(at(mixed, 1) == 8.5);
    assert(ends(halves) == 5.5);
    assert(ends([i, 1, 2]) == i + 2);
}

halves.push(5);
assert(size(halves) == 4 && halves[0] == 1.5);
print("done.");
