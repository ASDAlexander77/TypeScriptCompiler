// -mm=own --own-fallback=count: two `let`s given to one call and given new values before it takes them; one is counted, the
// other (captured by a closure) is not - its error stays (the real run skips only the counted value's report, not the call's).
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class W { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(7777); } }
@noinline function g(a: V, b: V, z: number) {
    let s: number = 0;
    for (let j = 0; j < 4; j++) { const w = new W(j); s += w.a[0]; }
    return a.x + b.x + b.a[1999] + b.a.length;
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 3; i++) {
        let n = new V(i);
        let m = new V(i + 10);
        const h = () => { m = new V(i + 20); };
        t += g(n, m, (n = new V(i + 1), h(), 0));
        print(t);
    }
}
