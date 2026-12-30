// try/catch/finally in a file's own code: a slot the cleanup gives back stands in front of the try (#2768), and a
// closure with a name of its own like a clause's does not capture it (#2776).
let order = "";
function add(s: string): void { order += s; }

try { const a = "a" + order.length; add(a); } catch (e) { add("!"); } finally { add("f;"); }
try { const b = "b" + order.length; add(b); throw "t" + b; } catch (e) { add(e as string); } finally { const c = "c" + 1; add(c); }
for (let i = 0; i < 3; i++) {
    try { const d = "d" + i; if (i == 1) throw d; if (i == 2) continue; add(d); } catch (e) { const m = "m" + e; add(m); } finally { add("."); }
}

assert(order == "a0f;b4tb4c1d0.md1..", order);

const addText = (e: string) => { add(e); };
addText("r");
try { const kept = "k" + order.length; const show = () => { add(kept); }; show(); throw "x"; } catch (e) { const again = () => { add(e as string); }; again(); } finally { add("z"); }
assert(order == "a0f;b4tb4c1d0.md1..rk20xz", order);

// the same names in a function: a parameter, a local, a clause, a destructured parameter
function names(form: number): string {
    let out = "";
    const byParameter = (e: string) => { out += e; };
    const byLocal = () => { const e = "l" + form; out += e; };
    const byClause = () => { try { throw "q" + form; } catch (e) { out += e as string; } };
    const byPattern = ({ e }: { e: string }) => { out += e; };
    try { out += "1"; throw "t" + form; } catch (e) { out += e as string; } finally { out += "2"; }
    if (form == 0) byParameter("p");
    if (form == 1) byLocal();
    if (form == 2) byClause();
    if (form == 3) byPattern({ e: "d" + form });
    return out;
}

for (let i = 0; i < 20; i++) {
    assert(names(0) == "1t02p");
    assert(names(1) == "1t12l1");
    assert(names(2) == "1t22q2");
    assert(names(3) == "1t32d3");
}

function given(): string { try { return "v" + 1; } catch (e) { return "c"; } finally { add("g"); } }
const h = (() => { try { return given(); } catch (e) { return "y"; } })();
assert(h == "v1");
print("done.");
