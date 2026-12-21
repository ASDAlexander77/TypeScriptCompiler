// An optional chain's element read (`u.tags?.[0]`) used after an optional call (`u.greet?.()`) that -mm=own takes as
// one that may free it (#2043): the read is copied where its way joins the `undefined` one. It was "a value that
// borrows an element is used here after it may be released or overwritten".
interface User {
    name: string;
    tags?: string[];
    greet?(): string;
}

function main() {
    const us: User[] = [{ name: "a", tags: ["t" + 1] }, { name: "b", greet() { return "hi " + this.name; } }];
    let text = "";
    for (const u of us) {
        print(u.tags?.[0], u.greet?.());
        const t = u.tags?.[0];
        text += `${t}|${u.greet?.()};`;
    }

    assert(text == "t1|undefined;undefined|hi b;", "reads and calls");
    const u0 = us[0];
    const both = `${u0.tags?.[0]} ${u0.greet?.()}`;
    assert(both == "t1 undefined", "outside a loop");
    print("done.");
}
