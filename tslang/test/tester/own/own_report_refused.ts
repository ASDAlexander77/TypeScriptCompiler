// --own-report: a function -mm=own refuses (`a` read after it moved into `b`) is not built - no remark,
// not even for the string copy `q.name = p.name` it would have made
class P { constructor(public name: string) {} }
function main() {
    const p = new P("a" + 1);
    const q = new P("");
    q.name = p.name;
    p.name = "b";
    let a = new P("x");
    let b = a;
    if (b.name.length > 0) {
        a = new P("y");
    }

    print(p.name, q.name, a.name, b.name);
}
