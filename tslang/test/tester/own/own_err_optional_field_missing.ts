// An object without the optional field is seen as T: the write throws inside the call, where `t.l` was given up for it
interface T { v: number; l?: T }
class C { v: number = 9; constructor() {} }
function insert(t: T | undefined, v: number): T {
    if (!t) return { v };
    t.l = insert(t.l, v);
    return t;
}
function main() {
    const c: T = new C();
    try { insert(c, 3); } catch (e) { print(c.l === undefined); }
}
