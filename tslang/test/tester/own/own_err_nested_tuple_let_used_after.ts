// -mm=own rejects: `a` moves into the tuple nested in `nt`'s literal (`[x, [x, a]]`), and is used again after it.
function f(x: number): number {
    let a = [x, x];
    const nt: [number, [number, number[]]] = [x, [x, a]];
    a.push(1);
    return nt[1][1].length + a.length;
}
function main() { print(f(3)); }
