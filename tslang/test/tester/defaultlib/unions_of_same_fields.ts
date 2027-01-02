// A union two of whose members have the same fields, written by JSON.stringify and asked by Object.keys (#3110); a token of
// a regular expression's groups yielded (#3111)
type Token = { t: "num"; v: number } | { t: "op"; v: string } | { t: "id"; v: string };

function* lex(text: string): Generator<Token> {
    const re = /\s*(?:(\d+\.?\d*)|([a-z]+)|(.))/gy;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text))) {
        if (m[1] !== undefined) yield { t: "num", v: +m[1] };
        else if (m[2] !== undefined) yield { t: "id", v: m[2] };
        else yield { t: "op", v: m[3] };
    }
}

const tokens = [...lex("x1 + 2.5*(y)")];
console.log(JSON.stringify(tokens));
for (const token of tokens) console.log(Object.keys(token).join(), token.t, token.v);
const one: Token = { t: "id", v: "a" };
console.log(JSON.stringify(one), JSON.stringify({ one, list: [one] }));

type Part = { k: "a"; s: string } | { k: "b"; n: number };
function* parts(from: Record<string, string>): Generator<Part> {
    yield { k: "a", s: from["q"] };
    yield ({ k: "b", n: 2 });
}
for (const part of parts({ q: "w" })) console.log(part.k == "a" ? part.s : part.n);

const e: {} = "abc";
const f: {}[] = [1, "b", 2.5];
console.log(e, f.length, f.join("-"), JSON.stringify(f));
console.log("done.");
