// Functions of a body that call each other, each reaching what another captures (#2104), and an async arrow that calls
// itself (#2095)
function parse(src: string) {
    let i = 0;
    const peek = () => src[i];
    const next = () => src[i++];
    function expr(): number {
        let v = term();
        while (peek() === "+" || peek() === "-") {
            const op = next();
            const r = term();
            v = op === "+" ? v + r : v - r;
        }
        return v;
    }
    function term(): number {
        let v = fac();
        while (peek() === "*" || peek() === "/") {
            if (next() === "*") v *= fac(); else v /= fac();
        }
        return v;
    }
    function fac(): number {
        if (peek() === "(") {
            next();
            const v = expr();
            next();
            return v;
        }
        if (peek() === "-") {
            next();
            return -fac();
        }
        let n = "";
        while (i < src.length && /[\d.]/.test(peek())) n += next();
        return Number(n);
    }
    return expr();
}

let steps = "";

async function run() {
    const go = async (i: number): Promise<void> => {
        if (i < 3) {
            steps += i;
            await go(i + 1);
        }
    };
    await go(0);
    assert(steps == "012", "an async arrow calling itself");
    print("done.");
}

assert(parse("1+2*3") == 7, "precedence");
assert(parse("(1+2)*3/2") == 4.5, "parentheses");
assert(parse("-(4-6)*2.5") == 5, "a sign");
run();
