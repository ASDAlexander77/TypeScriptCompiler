class W { x: number; constructor(x: number) { this.x = x; } }
class K { arr: W[] = [new W(2)]; replace(): void { this.arr = [new W(9)]; } add(x: W): number { return x.x; } }
// `e` is used again in the `try` after `k.replace()` freed it: a call there ends its block (an invoke), and no count
// is given back after one - refused, as a use in another block is (found by mm_fuzz.py --classes)
function main() {
    const k = new K();
    const e = k.arr[0];
    k.replace();
    let s = e.x;
    try {
        s += k.add(e);
    } finally {
    }
    print(s);
}
