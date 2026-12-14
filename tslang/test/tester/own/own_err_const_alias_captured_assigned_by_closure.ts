// -mm=own (#1427): a captured local a closure assigns may get a new value at any call, so an alias of it is no borrow
function twice(f: () => number): number { return f() + f(); }
function main() {
    let xs: number[] = [];
    for (let i = 0; i < 8; i++) xs.push(i);
    const s = xs;
    print(twice(() => { xs = [1]; return xs[0]; }));
    print(s[3], s.length);
}
