// rc (#1420 review): a nested field store whose right side calls a declared C function given a callback
// (`qsort(.., cmp)`): the callback may free the object the field is in (`gp.v = new V(2)`), so the object is held
// across the call - only a C function given plain values is taken to free nothing.
@cdecl declare function qsort(base: Opaque, count: index, size: index, compare: (a: Opaque, b: Opaque) => s32): void;
class W { x: number; constructor(x: number) { this.x = x; } }
class V { w: W; constructor(x: number) { this.w = new W(x); } }
class P { v: V = new V(1); }
let gp: P = new P();
let keep: W[] = [];
function cmp(a: Opaque, b: Opaque): s32 {
    gp.v = new V(2);
    for (let i = 0; i < 64; i++) keep.push(new W(777));
    return Deref(<Ref<s32>>a) - Deref(<Ref<s32>>b);
}
function main() {
    const items: s32[] = [3, 1];
    let bad = 0;
    for (let r = 0; r < 200; r++) {
        gp.v.w.x = (qsort(<Opaque>Ref(items[0]), items.length, 4, cmp), 5);
        for (const k of keep) if (k.x != 777) bad++;
        keep.length = 0;
    }
    print("bad", bad, gp.v.w.x);
}
