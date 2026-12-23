// -mm=own, with --own-fallback=count and something else counted in the function: a call's lent result merged with another
// value (#2417) takes one reference for the merge, not a second one nothing gives back. No run shows the leak: the IR is read
class M { a: number[] = [7, 8]; }
class T { l: M; l2: M; constructor() { this.l = new M(); this.l2 = new M(); } get() { return this.l; } }
function one(c: boolean, t: T, ks: M[]) {
    ks.push(t.l2);
    const a = c ? t.l2 : t.get();
    print(a.a[0]);
}
function main() { const t = new T(); const ks: M[] = []; one(true, t, ks); one(false, t, ks); }
main();
