// An array given where `unknown[]` is wanted (#1589), an array of arrays where `any[]` is; an arrow whose parameter's type
// comes from Readonly<T> (#1590)

class K {
    v = 1;
}

function count(x: unknown[]) {
    return x.length;
}

interface Props {
    c?: (n: number) => void;
    k?: string;
}

type RO<T> = { readonly [K in keyof T]: T[K] };

interface Component<T> {
    props: RO<T>;
}

function take<T extends Props>(i: Component<T>): string {
    return "taken";
}

function main() {
    const numbers: number[] = [1, 2];
    const u: unknown[] = numbers;
    assert(u.length == 2 && `${u[1]}` == "2");
    assert(count([new K()]) == 1 && count(["a", "b"]) == 2 && count([true]) == 1);

    const anys: any[] = [1, "a"];
    const same: unknown[] = anys;
    anys.push(3);
    assert(same.length == 3);
    const back = same as any[];
    assert(back[0] == 1);

    const rows: number[][] = [[1], [2]];
    const k: any[] = rows;
    assert(k.length == 2);

    assert(take({ props: { c: (x) => { print(x + 1); } } }) == "taken");
    print("done.");
}
