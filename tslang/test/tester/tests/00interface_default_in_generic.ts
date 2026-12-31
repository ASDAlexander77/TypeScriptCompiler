// A generic interface with a default for its T, named by a function whose own T is another: what the interface names was made
// with the function's T, `Arr<T>` for `Arr<string>`, for good (#2831)
class Arr<T> {
    v: T[];
    constructor(...v: T[]) { this.v = v; }
    first(): T { return this.v[0]; }
}

type Strings = Arr<string>;

interface Init<T = number> { data?: string | Strings; n?: T; }
interface Deep<T = number> { arr: Arr<T>; other: Arr<string>; init?: Init<string>; }

function probe<T = int>(init?: Init): int {
    return init != undefined && init.data ? 1 : 0;
}

function text<T>(value: T, init: Init): string {
    const data = init.data;
    return data instanceof Arr ? `${data.first()}` : `${data}`;
}

function deep<T>(value: T, d: Deep): string {
    return `${d.arr.first() + 1} ${d.other.first()}`;
}

// the parameter's name is that of the class the interface names
interface Other<U = number> { data: Arr<U>; }
function other<T>(value: T, o: Other): number {
    return o.data.first();
}

function main() {
    assert(probe({ data: new Arr<string>("a") }) == 1, "an instance");
    assert(probe({ data: "x" }) == 1 && probe() == 0, "a text, none");
    assert(probe<string>({ n: 2 }) == 0, "of the interface's own T");
    assert(text(1, { data: new Arr<string>("b") }) == "b" && text("s", { data: "t" }) == "t", "read");
    assert(deep(true, { arr: new Arr<number>(4), other: new Arr<string>("c") }) == "5 c", "both");
    assert(other("s", { data: new Arr<number>(6) }) == 6, "another name");

    const init: Init = { data: new Arr<string>("d"), n: 3 };
    assert(probe(init) == 1 && init.n == 3, "outside of a generic");
    print("done.");
}
