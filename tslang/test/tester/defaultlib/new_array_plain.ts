// `new Array(n).fill(v)` is a plain array, as TypeScript types it (USER RULING #1980): of v's type, or of T written
// (`new Array<T>(n).fill(v)`), which -mm=own returns as it returns any array it made (the default library's Array class
// handed back its inner array, a borrow it refused to return). `new Array<T>(...)` alone is still the library's class.
function row(n: number) {
    return new Array(n).fill(".");
}

function main() {
    assert(row(3).join("") == "...", "returned");
    const grid = Array.from({ length: 2 }, () => new Array(3).fill("#"));
    assert(grid.length == 2 && grid[1].join("") == "###", "made by a callback");
    const z = new Array(4).fill(0);
    z[1] = 2.5;
    assert(z.join(",") == "0,2.5,0,0" && Array.isArray(z), "of numbers");
    const typed = new Array<number>(3).fill(1);
    typed[0] = 0.5;
    assert(typed.join(",") == "0.5,1,1", "of the type written");
    assert(new Array<number>(3).length == 3, "a length");
    const b = new Array<string>("x", "y");
    assert(b.join("-") == "x-y", "the elements");
    const c = new Array<number>();
    c.push(4);
    assert(c.length == 1 && c[0] == 4, "empty");
    assert(new Array<number>(1, 2, 3).map((x) => x * 2).join(",") == "2,4,6", "a method of arrays");
    print("done.");
}
