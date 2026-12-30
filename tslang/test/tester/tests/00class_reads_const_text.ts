// A class in a function or a block reads a const text of it (#2761: -mm=own refused it)
let got = "";
function put(text: any) { got += `${text};`; }

function local() {
    const k = "s";
    class C { f = k; g() { return k + "x"; } }
    const c = new C(); put(c.f); put(c.g());
    class D extends C { h() { return k; } }
    put(new D().h()); put(new D().f);
}

local();
local();
{ const k = "a\n\"q\""; class C { f: string = k; } let s = new C().f; s += "!"; put(s); }
{ const k = "s"; class C { f: "s" | "t" = k; z = "z" + k; } const c = new C(); c.f = "t"; put(c.f); put(c.z); }
assert(got == "s;sx;s;s;s;sx;s;s;a\n\"q\"!;t;zs;", got);
print("done.");
