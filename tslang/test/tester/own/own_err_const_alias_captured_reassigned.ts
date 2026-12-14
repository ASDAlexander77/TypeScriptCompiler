// -mm=own (#1427): a `const` that aliases a captured local borrows it only while the local holds that value
function twice(f: () => number): number { return f() + f(); }
function main() {
    let xs: number[] = [];
    for (let i = 0; i < 8; i++) xs.push(i);
    const s = xs;
    print(twice(() => xs[2]));
    xs = [5, 6];
    print(s[3], s.length);
}
