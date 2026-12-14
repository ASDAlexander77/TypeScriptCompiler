// -mm=rc and -mm=own --own-fallback=count (#1408): a nested field named through what a local owns, the local given
// another value before the store - through a non-null assertion of a nullable field (`p.v!.w`) and through an array
// element (`p.arr[0].w`). rc held only an object found through class-typed fields: it wrote into the freed object.
// Plain own refuses the reads; the flag counts them. Same output as node.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class K { v: V | null = new V(1); arr: V[] = [new V(7)]; u: V = new V(2); }
@noinline function mkK(): K { return new K(); }
function churn() { const hold: K[] = []; for (let i = 0; i < 64; i++) { hold.push(new K()); } }
function nonNull(): number {
    let p = mkK();
    p.v!.w = (p = mkK(), churn(), new W(5));
    churn();
    return p.v!.w.x + p.u.w.x;
}
function element(): number {
    let p = mkK();
    p.arr[0].w = (p = mkK(), churn(), new W(5));
    churn();
    return p.arr[0].w.x + p.u.w.x;
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += nonNull() + element();
    }
    print(s);
}
