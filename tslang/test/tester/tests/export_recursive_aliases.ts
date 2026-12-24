// type aliases that hold themselves, exported or not, in a namespace or not (#2430)
type List = number | List[];
export type Nested = (number | Nested)[];
type Pair = number | [string, Pair, Pair];

export function makeList(): List { return [1, [2, 3]]; }

export function sumOf(list: List): number {
    if (typeof list == "number") return list;
    let sum = 0;
    for (const item of list) sum += sumOf(item);
    return sum;
}

export function makeNested(): Nested { return [1, [2, [3]]]; }

export function depthOf(nested: Nested): number {
    let deepest = 0;
    for (const item of nested) {
        if (typeof item != "number") {
            const depth = depthOf(item);
            if (depth > deepest) deepest = depth;
        }
    }

    return deepest + 1;
}

export function makePair(): Pair { return ["a", 1, ["b", 2, 3]]; }

export function countOf(pair: Pair): number {
    return typeof pair == "number" ? 1 : countOf(pair[1]) + countOf(pair[2]);
}

export class ListBox {
    held: List;
    @keeps("held")
    constructor(held: List) { this.held = held; }
    sum(): number { return sumOf(this.held); }
}

export namespace Inner {
    type Rows = string | Rows[];
    export type Cells = number | Cells[];

    export function makeRows(): Rows { return ["a", ["b"]]; }

    export function rowsOf(rows: Rows): number {
        if (typeof rows == "string") return 1;
        let count = 0;
        for (const row of rows) count += rowsOf(row);
        return count;
    }

    export function cellsOf(cells: Cells): number { return typeof cells == "number" ? 1 : cells.length; }
}
