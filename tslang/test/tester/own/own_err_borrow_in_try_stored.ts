// -mm=own: a local of a `try` that borrows, stored: refused as outside it (#2416)
class M { a: number[] = [7, 8]; }
function keep(h: M, ks: number[][]) {
    try {
        const y = h.a;
        const x = y;
        ks.push(x);
    } catch (e) { }
}
function main() {
    const h = new M(); const ks: number[][] = [];
    keep(h, ks);
    print(ks[0][0]);
}
main();
