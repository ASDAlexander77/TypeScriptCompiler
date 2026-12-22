// An array pattern assigned from something iterated: a Set, a Map, a generator, a string (#2116)
function* numbers() { yield 7; yield 8; yield 9; }

function main() {
    let x = 0, z = 0;
    [x, , z] = new Set([1, 2, 3]);
    assert(x == 1 && z == 3, "from a set, with a hole");
    let g = 0, h = 0;
    [g, h] = numbers();
    assert(g == 7 && h == 8, "from a generator");
    let a = "", b = "";
    [a, b] = "xy";
    assert(a == "x" && b == "y", "from a string");
    [x, z] = [z, x];
    assert(x == 3 && z == 1, "a swap stays a swap");
    print("done.");
}
