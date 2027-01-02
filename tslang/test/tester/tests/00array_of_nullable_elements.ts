// An array given for one whose element may also be null, stored alike: the array itself is given, so what is written to it is seen (#3103)
type O = { x: number };
function texts(xs: (string | null)[]) { let s = ""; for (const x of xs) s += x === null ? "-" : x; xs.push("end"); return s; }
function objects(xs: (O | null)[]) { let s = 0; for (const x of xs) s += x ? x.x : 100; return s; }
function functions(xs: ((() => number) | null)[]) { let s = 0; for (const x of xs) s += x ? x() : 100; return s; }
function arrays(xs: (number[] | null)[]) { let s = 0; for (const x of xs) s += x ? x.length : 100; return s; }
function nested(xs: (string | null)[][]) { let s = ""; for (const x of xs) for (const y of x) s += y === null ? "-" : y; return s; }

function main()
{
    for (let i = 0; i < 20; i++)
    {
        const words = ["p" + i, "q"];
        assert(texts(words) == "p" + i + "q", "texts");
        assert(words.length == 3 && words[2] == "end", "pushed");
        const os: O[] = [{ x: i }, { x: 2 }];
        assert(objects(os) == i + 2, "objects");
        const fs: (() => number)[] = [() => i, () => 3];
        assert(functions(fs) == i + 3, "functions");
        const as: number[][] = [[i], [1, 2]];
        assert(arrays(as) == 3, "arrays");
        const ns: string[][] = [["a" + i], ["b"]];
        assert(nested(ns) == "a" + i + "b", "nested arrays");
    }

    print("done.");
}

main();
