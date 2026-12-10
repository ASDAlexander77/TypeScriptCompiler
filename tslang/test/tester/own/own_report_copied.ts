// --own-report: `q.name = p.name` gives q a copy of the string, p keeps its own (line 6)
class P { constructor(public name: string) {} }
function main() {
    const p = new P("a" + 1);
    const q = new P("");
    q.name = p.name;
    p.name = "b";
    print(p.name, q.name);
}
