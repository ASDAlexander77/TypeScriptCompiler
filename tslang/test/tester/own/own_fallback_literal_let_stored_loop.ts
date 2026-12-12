// -mm=own --own-fallback=count: a local declared from an array literal, stored into a field and then changed through
// the local (`h.items = a; a.push(2)`): counted with rc's ops, but not the retain rc gives the literal where it is
// declared - rc makes a literal at zero, own's literal has its owner already. Looped: that retain kept leaked every
// round's array.
class Holder { items: number[] = []; }
function round(i: number): number {
    const a: number[] = [i, 1, 2, 3, 4, 5, 6, 7];
    for (let k = 0; k < 2000; k++) { a.push(k); }
    const h = new Holder();
    h.items = a;
    a.push(2);
    return h.items.length + a[0];
}
function main() {
    let total = 0;
    for (let i = 0; i < 30000; i++) { total += round(i); }
    print(total);
}
