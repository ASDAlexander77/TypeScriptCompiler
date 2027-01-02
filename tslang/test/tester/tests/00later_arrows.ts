// `const` arrows that call ones declared after them: with no result type, and reading `this` (#3069), and a generic class that
// holds a static list of itself (#3071)
class Calc {
    k = 2;
    run(s: string) {
        let p = 0;
        const expr = (): number => { let v = term(); while (s[p] == "+") { p++; v += term(); } return v; };
        const term = (): number => { let v = atom(); while (s[p] == "*") { p++; v *= atom(); } return v; };
        const atom = (): number => {
            if (s[p] == "(") { p++; const v = expr(); p++; return v; }
            if (s[p] == "k") { p++; return this.k; }
            return parseInt(s[p++]);
        };
        return expr();
    }
}
class Sized<T> {
    xs: T[] = [];
    add(x: T) {
        const add = () => put();
        const put = () => { this.xs.push(x); return size(); };
        const size = () => this.xs.length;
        add();
        return add();
    }
}
function parity(n: number) {
    const even = (x: number) => x === 0 ? true : odd(x - 1);
    const odd = (x: number) => x === 0 ? false : even(x - 1);
    return even(n);
}
function some<E>(a: E[], f: (x: E) => boolean) { for (const e of a) if (f(e)) return true; return false; }
class Registry<T> {
    static all: Registry<any>[] = [];
    items: T[] = [];
    has(x: T) { return some(this.items, (i) => i === x); }
}
function main() {
    assert(new Calc().run("1+2*(3+k)") == 11, "a parser of arrows");
    assert(new Sized<number>().add(1) == 2 && new Sized<string>().add("a") == 2, "generic");
    assert(parity(10) && !parity(7), "no result types");
    const r = new Registry<number>();
    r.items.push(1);
    assert(r.has(1) && !r.has(2), "a static list of itself");
    print("done.");
}
main();
