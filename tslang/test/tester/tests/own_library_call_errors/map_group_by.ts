// -mm=own: Map.groupBy makes a Map of arrays, which a Map cannot hold under -mm=own: refused at this call (#2025),
// not inside the library, with Object.groupBy as the way out
function main() {
    const g = Map.groupBy([1, 2, 3], x => x % 2);
    print(g.size);
}
