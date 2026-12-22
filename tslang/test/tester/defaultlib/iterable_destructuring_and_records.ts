// Destructuring and indexing of what is no plain object: a hole over an iterable (#2097), a computed key beside a rest of a
// dictionary (#2098), the groups of a match (#2099), the rest of an interface's optional fields (#2105); an object literal
// indexed by a string (#2096), an array in an `any` read by its keys as text (#2100), and the entries of an object flattened (#2103)
interface U { id: number; tags?: string[]; address?: { city?: string } }

function escape(s: string) {
    return s.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]!);
}

function main() {
    const it = { from: 1, to: 3, *[Symbol.iterator]() { for (let i = this.from; i <= this.to; i++) yield i; } };
    const [x, , z = 9] = it;
    assert(x == 1 && z == 3, "a hole takes an element");

    const st: { [k: string]: number } = { a: 1, b: 2, c: 3 };
    const id = "a";
    const { [id]: taken, ...rest } = st;
    assert(taken == 1, "a computed key");
    assert(Object.keys(rest).join() == "b,c", "the rest of a dictionary");
    assert(rest["b"] == 2 && Object.keys(st).length == 3, "is a new one");

    const m = /(?<y>\d+)-(?<mo>\d+)/.exec("2024-03")!;
    const { y, mo } = m.groups!;
    assert(y == "2024" && mo == "03", "the groups of a match");

    const u: U = { id: 1, tags: ["x"] };
    const { id: uid, ...others } = u;
    assert(uid == 1, "a field of an interface");
    assert(JSON.stringify(others) == '{"tags":["x"]}', "an absent field is not in the rest");

    assert(escape("<a&b>") == "&lt;a&amp;b&gt;", "a literal indexed by a string");

    assert(Object.entries({ x: 1, y: 2 }).flat().join() == "x,1,y,2", "entries flattened");
    const first = "abc"[0];
    assert(first === "a", "a character kept in a const is a string");
    print("done.");
}

main();
