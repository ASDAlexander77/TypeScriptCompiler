// type aliases that hold themselves in a dictionary, exported or not (#2430)
type Tree = number | Record<string, Tree>;
export type Json = string | number | boolean | null | Json[] | { [key: string]: Json };

export function makeTree(): Tree {
    const inner: Record<string, Tree> = {};
    inner["b"] = 2;
    const tree: Record<string, Tree> = {};
    tree["a"] = 1;
    tree["in"] = inner;
    return tree;
}

export function sumOf(tree: Tree): number {
    if (typeof tree == "number") return tree;
    let sum = 0;
    for (const key in tree) sum += sumOf(tree[key]);
    return sum;
}

export function makeJson(): Json {
    const list: Json[] = [1, "x", true];
    return list;
}

export function countOf(json: Json): number {
    return Array.isArray(json) ? json.length : 1;
}

export namespace Inner {
    type Leaf = string | Record<string, Leaf>;
    export function makeLeaf(): Leaf { return "leaf"; }
    export function isText(leaf: Leaf): boolean { return typeof leaf == "string"; }
}
