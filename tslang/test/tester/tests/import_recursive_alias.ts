import { Tree, Ex, size, deep } from './export_recursive_alias'

function main() {
    const t: Tree = { n: 1, kids: [{ n: 2, kids: [] }] };
    assert(size(t) == 3, "a tree of another file's type");
    const e: Ex = { t: "b", e: { t: "a", v: 7 } };
    assert(deep(e) == 7, "a union");
    print("done.");
}
