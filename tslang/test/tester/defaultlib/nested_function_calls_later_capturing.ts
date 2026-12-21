// A nested function that calls one declared after it, which captures a local of theirs (#2049): `primary` calling
// `expr`, which reads `prec` - `primary` captures what `expr` does. Its type declared, it was discovered once,
// capturing nothing: "'ts.Retain' op using value defined outside the region" (a recursive-descent calculator).
type Tok = { t: "num"; v: number } | { t: "op"; v: string } | { t: "paren"; v: "(" | ")" };

function tokenize(s: string): Tok[] {
    const out: Tok[] = [];
    let i = 0;
    while (i < s.length) {
        const c = s[i];
        if (c == " ") { i++; continue; }
        if ((c >= "0" && c <= "9") || c == ".") {
            let j = i;
            while (j < s.length && ((s[j] >= "0" && s[j] <= "9") || s[j] == ".")) j++;
            out.push({ t: "num", v: parseFloat(s.slice(i, j)) });
            i = j;
            continue;
        }
        if (c == "(" || c == ")") { out.push({ t: "paren", v: c }); i++; continue; }
        out.push({ t: "op", v: c });
        i++;
    }
    return out;
}

function evaluate(toks: Tok[]): number {
    let p = 0;
    const prec: Record<string, number> = { "+": 1, "-": 1, "*": 2, "/": 2 };
    function primary(): number {
        const t = toks[p++];
        if (t.t == "num") return t.v;
        if (t.t == "paren") { const v = expr(0); p++; return v; }
        if (t.v == "-") return -primary();
        throw new Error("bad");
    }
    function expr(min: number): number {
        let l = primary();
        while (p < toks.length) {
            const t = toks[p];
            if (t.t != "op" || prec[t.v] < min) break;
            p++;
            const r = expr(prec[t.v] + 1);
            l = t.v == "+" ? l + r : t.v == "-" ? l - r : t.v == "*" ? l * r : l / r;
        }
        return l;
    }
    return expr(0);
}

function counter(): number {
    const base = 10;
    let calls = 0;
    function first(): number { calls++; return second() + 1; }
    function second(): number { calls++; return base; }
    return first() + calls;
}

function main() {
    assert(evaluate(tokenize("1 + 2 * 3")) == 7, "precedence");
    assert(evaluate(tokenize("(1+2)*3")) == 9, "parentheses");
    assert(evaluate(tokenize("-4 + 10 / 4")) == -1.5, "unary minus");
    assert(evaluate(tokenize("2*(3+(4-1))*.5")) == 6, "nested");
    assert(counter() == 13, "a later function's let and const");
    print("done.");
}
