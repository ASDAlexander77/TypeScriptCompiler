// --own-report: a copy made in an `await`'s continuation (a func.func of its own) is reported too
class P { constructor(public name: string) {} }

async function rename(): Promise<void> {
    const p = new P("a" + 1);
    const q = new P("");
    await 1;
    q.name = p.name;
    p.name = "b";
    print(p.name, q.name);
}

function main() {
    rename();
}
