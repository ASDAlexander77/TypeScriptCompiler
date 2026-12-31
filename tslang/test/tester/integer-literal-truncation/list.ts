// a fraction stored into a list, a field of an object literal or a captured variable that a whole number typed is dropped
function g(): number { return 1.5; }
const t = [0, 0];
t[0] += g();
t.push(g());
const o = { n: 0, deep: { l: [1] } };
o.n = g();
o.deep.l[0] = g();
let s = 0;
const add = (p: number) => { s += p; };
add(1.5);
class C { l = [0, 0]; put(v: number) { this.l[1] = v; } }
new C().put(1.5);
function inFunction() {
    const rows = [[0, 0], [0, 0]];
    rows[1][0] = g();
    const f = () => { rows[0][1] = g(); };
    f();
    rows[0].unshift(g());
    return rows.length;
}
print(inFunction());
