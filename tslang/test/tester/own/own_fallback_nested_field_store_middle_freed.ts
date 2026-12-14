// rc and --own-fallback=count (#1412): a nested field store, `p.v.w = (.., new W(5))`, whose right side frees the
// object the field is in without a store to a place the left side named - a method replacing it (`p.resetV()`), a
// store through another local holding the same object (`q.v = ..` of `const q = p`), or the element removed
// (`p.arr.pop()`): rc wrote into the freed object. For a field reached through another one, any call or store on the
// right side may free it: rc holds the object. (Plain own refuses these; the flag counts them.)
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
function churn() { const hold: V[] = []; for (let i = 0; i < 64; i++) { hold.push(new V(777)); } }
class K {
    v: V = new V(1);
    u: V = new V(2);
    arr: V[] = [new V(7)];
    resetV() { this.v = new V(9); return 0; }
}
@noinline function mkK(): K { return new K(); }
function byMethod(): number { let p = mkK(); p.v.w = (p.resetV(), churn(), new W(5)); churn(); return p.v.x + p.v.w.x + p.u.w.x; }
function byAlias(): number { let p = mkK(); const q = p; p.v.w = (q.v = new V(3), churn(), new W(5)); churn(); return p.v.x + p.v.w.x + p.u.w.x; }
function byPop(): number { let p = mkK(); p.arr[0].w = (p.arr.pop(), churn(), new W(5)); churn(); return p.arr.length + p.u.w.x; }
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += byMethod() + byAlias() + byPop();
    }
    print(s);
}
