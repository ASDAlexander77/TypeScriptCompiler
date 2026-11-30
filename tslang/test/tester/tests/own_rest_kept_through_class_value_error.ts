// -mm=own: a constructor that keeps its rest array, its class given as a value (`new (...args: number[]) => L`), is
// called by callers that keep the array they make: refused, and the error says '@copies' lifts it (TSLANG 233)
class L {
    items: number[];
    constructor(...items: number[]) {
        this.items = items;
    }
}

function make(c: new (...args: number[]) => L): L {
    return new c(1, 2, 3);
}

function main() {
    print(make(L).items.length);
}
