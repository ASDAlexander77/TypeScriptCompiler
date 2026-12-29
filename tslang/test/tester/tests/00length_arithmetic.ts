// The length of an array or a text in arithmetic, past what 32 bits hold (#2725: it wrapped on wasm32)
const top = [1, 2, 3];
let grows = top.length;
class Box { n = top.length; add(k: int) { return this.n + k; } }
function id<T>(x: T) { return x; }
function last(a: number[]) { return a[a.length - 1]; }
function middle(a: number[], i: int): int { return ((a.length + i) / 2) | 0; }
function main() {
    const a = [1, 2, 3], big: int = 2147483647, s = "abcd";
    assert(middle(a, big) == 1073741825, "half");
    assert(a.length + big == 2147483650, "sum");
    assert(big + a.length == 2147483650, "sum, turned");
    assert(a.length * 2000000000 == 6000000000, "product");
    assert(s.length * 1000000000 == 4000000000, "a text's");
    assert(a.length - 5 == -2 && 1 - s.length == -3, "below zero");
    assert(-a.length * 1000000000 == -3000000000, "negated");
    assert(a.length ** 22 == 31381059609, "power");
    let n = a.length; n *= 2000000000; assert(n == 6000000000, "let *=");
    let m = a.length; m += big; m++; assert(m == 2147483651, "let += ++");
    for (let i = 0; i < 40; i++) grows *= 2; assert(grows == 3298534883328, "module let");
    let total: number = 0; for (const t of ["abc", "def"]) total += t.length * 1500000000; assert(total == 9000000000, "total");
    assert(new Box().add(big) == 2147483650, "field");
    assert(id(a.length) + big == 2147483650, "generic");
    assert(last(a) == 3 && a[a.length - 2] == 2 && s[s.length - 1] == "d", "index");
    let down = ""; for (let i = a.length - 1; i >= 0; i--) down += a[i]; assert(down == "321", down);
    assert("n" + a.length == "n3" && `${a.length + 1}` == "4", "text");
    const c = a.length > 2 ? a.length + 1 : 0; assert(c == 4, "conditional");
    a.length = a.length - 1; assert(a.length == 2, "set");
    print("done.");
}
