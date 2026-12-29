// a callback of the built-in forEach, map, filter, some, every that takes no element (#2721)
let n = 0;
function h() { return ++n; }
function text(x: string) { n++; return "b" + x; }
class C { k = 0; up() { this.k++; return this.k; } }
function main() {
    const a = [1, 2, 3];
    a.forEach(() => h()); assert(n === 3, "forEach of an arrow");
    a.forEach(h); assert(n === 6, "forEach of a function");
    a.forEach(() => { n--; }); assert(n === 3, "a block");
    [1, 2].forEach(() => text("s")); assert(n === 5, "a text dropped");
    const c = new C(); a.forEach(() => c.up()); assert(c.k === 3, "a captured object");
    const s = "q" + n; const up = () => s + n; a.forEach(up); let r = "";
    for (const v of a.map(() => up())) r += v; assert(r === "q55q55q55", "map");
    let t = 0; for (const v of a.filter(() => h() % 2 === 0)) t += v; assert(t === 4, "filter " + t);
    assert(a.some(() => h() > 9), "some"); assert(n === 10, "some stops " + n);
    assert(!a.every(() => h() < 12), "every"); assert(n === 12, "every stops " + n);
    a.forEach(x => { t += x; }); assert(t === 10, "one with the element");
    print("done.");
}
