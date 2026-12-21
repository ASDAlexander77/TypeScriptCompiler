class C { s = "c"; }
function f(x: C): string { return x.s; }
const arr = [new C()];
const it = arr.values();
for (const v of it)
    print(f(v));
