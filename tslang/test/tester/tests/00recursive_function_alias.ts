// A function type that takes or gives an array of itself (#1665)
type Fn = (xs: Fn[]) => number;
type Next = (n: number) => Next[];

function none(n: number): Next[] {
    return [];
}

function main() {
    const f: Fn = xs => xs.length;
    const g: Fn = xs => xs.length * 10;
    assert(f([f, g]) == 2 && g([f, g]) == 20 && f([]) == 0);
    assert(f([xs => 5]) == 1);

    const all: Fn[] = [f, g];
    all.push(xs => 7);
    assert(f(all) == 3 && all[1]([f]) == 10 && all[2]([]) == 7);

    const two: Next = n => n == 0 ? [] : [none, none];
    assert(two(1).length == 2 && two(0).length == 0 && two(1)[0](1).length == 0);
    print("done.");
}

main();
