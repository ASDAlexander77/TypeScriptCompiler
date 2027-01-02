// `e as string[]` of a union with a list in it: the list it holds is made one element by element, in a tuple's element and in
// lists of lists too (#3055)
type Expr = number | string | Expr[];
type Plain = number | string | (number | string)[];
type Json = null | number | boolean | string | Json[];
type Mixed = number | boolean | string;

function sum(list: number[]) {
    let total = 0;
    for (const n of list) {
        total += n;
    }

    return total;
}

function sumOf(x: Expr) {
    return sum(x as number[]);
}

function text(list: string[]) {
    let all = "";
    for (const s of list) {
        all += s;
    }

    return all;
}

function main() {
    const e: Expr = ["a", "b"];
    assert(text(e as string[]) == "ab", "texts");
    const n: Expr = [1, 2.5];
    assert(sum(n as number[]) == 3.5 && sumOf(n) == 3.5, "numbers");
    const p: Plain = ["c", "d"];
    assert(text(p as string[]) == "cd", "a union that does not name itself");
    const j: Json = [1, 2, 3];
    assert(sum(j as number[]) == 6, "with a null among its types");

    const rows: Expr = [["a"], ["b", "c"]];
    const r = rows as string[][];
    assert(r.length == 2 && text(r[1]) == "bc", "lists of lists");
    const deep: Json = [[[1, 2], [3]], [[4]]];
    const d = deep as number[][][];
    assert(d.length == 2 && sum(d[0][0]) == 3 && sum(d[1][0]) == 4, "three deep");

    const pair: Expr = ["k", [1, 2]];
    const [key, values] = pair as [string, number[]];
    assert(key == "k" && sum(values) == 3, "an element of a tuple");

    const q: Expr = "t";
    assert((q as string | number) == "t", "some plain types of it");
    const m: Mixed[] = [1, "a", 2];
    assert((m as (number | string)[]).length == 3, "a list of them");
    const maybe = (x: Expr | undefined) => (x as string[]).length;
    assert(maybe(["x", "y"]) == 2, "what may be undefined");

    let thrown = false;
    try {
        sumOf(q);
    } catch (err) {
        thrown = true;
    }

    assert(thrown, "a text is no list");
    print("done.");
}

main();
