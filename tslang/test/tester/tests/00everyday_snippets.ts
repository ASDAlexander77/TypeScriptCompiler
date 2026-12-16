// #1546, #1548, #1549, #1550: everyday code that did not compile, or threw
class Events {
    handlers: ((x: number) => void)[] | undefined;

    emit(x: number) { this.handlers?.forEach(f => f(x)); }
}

function apply<V>(f: (a: number) => V): V { return f(1); }

function over<T, V>(xs: T[], f: (x: T, i: number) => V): V[] {
    const r: V[] = [];
    for (let i = 0; i < xs.length; i++) r.push(f(xs[i], i));
    return r;
}

let got = 0;

const pair = (): [number, string] => [1, "x"];

function optional(xs?: number[]) {
    let sum = 0;
    xs?.forEach(x => { sum += x; });
    return sum;
}

function main() {
    // an untyped callback through `?.`
    assert(optional() == 0 && optional([1, 2, 3]) == 6, "?.forEach");
    const e = new Events();

    e.emit(1);
    e.handlers = [x => { got += x; }, x => { got += x * 10; }];
    e.emit(2);
    assert(got == 22, "a field's ?.forEach");

    // an arrow's body is expected to be what it says it returns
    const p = pair();
    assert(p[0] == 1 && p[1] == "x", "a tuple");
    const local = (n: number): [string, number][] => [["a", n], ["b", 2]];
    assert(local(5)[0][1] == 5 && local(5)[1][0] == "b", "an array of tuples");
    const numbers = (): number[] => [1, 2];
    assert(numbers()[1] == 2, "numbers");

    // null's text
    assert(`${null}` == "null" && "" + null == "null" && `<${null}>` == "<null>", "null in a text");

    // a callback taking fewer parameters than it is given
    const row = apply(() => [1, 2]);
    assert(row.length == 2 && row[0] == 1 && row[1] == 2, "no parameters");
    const wide: number[] = apply(() => [1, 2]);
    assert(wide[0] == 1 && wide[1] == 2, "into numbers");
    const rows = over(["a", "b"], () => [1, 2]);
    rows[0][0] = 9;
    assert(rows[0][0] == 9 && rows[0][1] == 2 && rows[1][0] == 1, "rows");
    const firsts = over(["a", "bc"], x => [x.length]);
    assert(firsts[1][0] == 2, "one parameter of two");

    print("done.");
}
