// A generator of integers (`yield i++` of a `let i = 1`, an s32) given where an Iterable<number> is wanted: its `next`
// returns `{ value: s32, done }`, which the interface's slot gets through a thunk that returns it converted. It was
// "can't assign '() => {value:s32, done:boolean}' to '() => {value:number, done:boolean}'" (#2058).
function* naturals() {
    let i = 1;
    while (i < 4) yield i++;
}

function* mapIt<T, U>(it: Iterable<T>, f: (x: T) => U) {
    for (const x of it) yield f(x);
}

function sum(it: Iterable<number>): number {
    let total: number = 0;
    for (const x of it) total += x;
    return total;
}

function main() {
    const g = naturals();
    assert([...mapIt(g, (x: number) => x * x)].join(",") == "1,4,9", "inferred");
    assert([...mapIt<number, number>(naturals(), x => x * 2)].join(",") == "2,4,6", "explicit");
    assert(sum(naturals()) == 6, "Iterable<number> parameter");
    print("done.");
}
