// One of several classes: a class chosen by a condition given as `typeof Base` (#3098), and a method of objects of two classes, one of
// which takes an array of a wider type (#3099)
class A
{
    x = 1;
    static title() { return "a"; }
    who() { return "A"; }
    len(xs: number[]) { return xs.length; }
    sizes(xs: string[]) { let n = 0; for (const x of xs) n += x.length; return n; }
}
class B extends A
{
    static title() { return "b"; }
    who() { return "B" + this.x; }
    len(xs: (number | string)[]) { return xs.length * 3; }
    sizes(xs: (string | null)[]) { let n = 100; for (const x of xs) if (x !== null) n += x.length; return n; }
}
class C extends A { static title() { return "c"; } who() { return "C"; } }

function show(k: typeof A) { return k.title() + new k().who(); }
function pick(i: number): typeof A { return i > 0 ? B : A; }

function main()
{
    let s = "";
    for (let i = 0; i < 3; i++) s += show(i == 0 ? A : B) + show(i == 0 ? A : i == 1 ? B : C) + pick(i).title() + ";";
    assert(s == "aAaAa;bB1bB1b;bB1cCb;", "a class chosen");

    for (let i = 0; i < 20; i++)
    {
        const words = ["p" + i, "qq"];
        let t = 0;
        for (const a of [new A(), new B()]) t += a.len([1, 2]) * 1000 + a.sizes(words);
        assert(t == 8000 + 100 + 2 * (words[0].length + 2), "arrays converted for one of them");
        assert(words.length == 2 && words[1] == "qq", "the one given");
    }

    print("done.");
}

main();
