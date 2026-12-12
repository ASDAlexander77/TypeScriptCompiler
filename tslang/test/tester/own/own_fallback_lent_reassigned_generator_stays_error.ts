// -mm=own --own-fallback=count: a `let` given to a generator and given a new value before the call takes it stays an error -
// the generator's state object reads it after the call, past the release a count for the call would end with.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class W { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(7777); } }
function* gen(p: V, z: number) { for (let j = 0; j < 4; j++) { const w = new W(j); } yield p.x * 1000 + p.a[1999]; }
function main() {
    for (let i = 0; i < 3; i++) {
        let n = new V(i * 10);
        let r3: number = 0; for (const y of gen(n, (n = new V(i * 10 + 4), 0))) r3 += y;
        print(r3, n.x);
    }
}
