// types that name themselves, given to another file (#1556)
export type Tree = { n: number, kids: Tree[] };
export type Ex = { t: "a", v: number } | { t: "b", e: Ex };

export function size(t: Tree): number {
    let r = t.n;
    for (const k of t.kids) r += size(k);
    return r;
}

export function deep(e: Ex): number { return e.t === "a" ? e.v : deep(e.e); }
