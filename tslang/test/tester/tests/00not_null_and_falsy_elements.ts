// `x!` of a value that may be null or undefined is indexed and called as what it is; `["a", c && "b"]` holds the false or the 0
// that `c` is

type Opt = { s: string[] | null | undefined; f: ((n: number) => number) | null | undefined };

function main() {
    const m: Opt = { s: ["a", "b"], f: n => n + 1 };
    assert(m.s![1] == "b" && m.s!.length == 2, "indexed");
    assert(m.f!(4) == 5, "called");

    const yes = true as boolean;
    const no = false as boolean;
    const n = 0 as number;
    const a = ["a", yes && "b"];
    assert(a.length == 2 && a[1] === "b", "true");
    const b = ["a", no && "b"];
    assert(b[1] === false, "false");
    const c = ["a", n && "b"];
    assert(c[1] === 0, "a number");
    const d: (string | false)[] = ["a", yes && "b", !yes && "c"];
    assert(d[1] === "b" && d[2] === false, "of a written type");
}

main();
print("done.");
