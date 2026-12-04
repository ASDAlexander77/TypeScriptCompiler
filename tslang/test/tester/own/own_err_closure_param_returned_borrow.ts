class W { x: number; constructor(x: number) { this.x = x; } }
type KF = (x: W) => number;
class K { arr: W[] = [new W(2)]; cb: Shared<KF> | null = null; setCb(f: KF): void { this.cb = new Shared<KF>(f); } }
// g returns a borrow of p, and its closure would own p: the caller's (found by mm_fuzz.py --classes)
function g(p: K): W { p.setCb((x: W): number => x.x + p.arr[0].x); return p.arr[0]; }
function main() {
    const k = new K();
    for (let i = 0; i < 3; i++) {
        g(k);
    }
    print(k.arr[0].x);
}
