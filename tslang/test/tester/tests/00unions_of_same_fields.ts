// A union two of whose members have the same fields: walked by for-in (#3110)
type Token = { t: "num"; v: number } | { t: "op"; v: string } | { t: "id"; v: string };
type Pair = { t: "a"; v: string } | { t: "b"; v: string };

function keysOf(x: Token): string { let r = ""; for (const k in x) r += k + ";"; return r; }
function textOf(x: Token): string { return x.t == "num" ? "n" + x.v : x.t + x.v; }
function pairOf(x: Pair): string { let r = ""; for (const k in x) r += k + "=" + x[k] + ";"; return r; }

function main()
{
    for (let i = 0; i < 10; i++)
    {
        const tokens: Token[] = [{ t: "id", v: "a" + i }, { t: "num", v: 1 }, { t: "op", v: "+" }];
        let all = "";
        for (const token of tokens) all += keysOf(token) + textOf(token) + " ";
        assert(all == "t;v;ida" + i + " t;v;n1 t;v;op+ ", "three members");
        assert(pairOf({ t: "b", v: "q" + i }) == "t=b;v=q" + i + ";", "the member it is");
    }

    print("done.");
}

main();
