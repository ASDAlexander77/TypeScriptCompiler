// --sanitize=address under rc: an object literal kept on the stack gives back the box of what its methods capture (#2756)
let n = 0;
function number(i: number) { let k = i; const o = { f() { return k; } }; return o.f(); }
function text(i: number) { const k = "a" + i; const o = { f() { return k; } }; return o.f().length; }
function two(i: number) { let k = i; const t = "b" + i; const o = { f() { k++; return t; }, g() { return k; } }; return o.f().length + o.g(); }
function early(i: number) { const k = "c" + i; const o = { f() { return k; } }; if (i == 1) return 0; return o.f().length; }
function looped(i: number) { let s = 0; for (let j = 0; j < 3; j++) { const k = "d" + j + i; const o = { f() { return k; } }; s += o.f().length; } return s; }

function main() {
    for (let i = 0; i < 3; i++) { n += number(i) + text(i) + two(i) + early(i) + looped(i); }
}

main();
{ const k = "e" + n; const o = { f() { return k; } }; n += o.f().length; }
assert(n == 55, `${n}`);
print("done.");
