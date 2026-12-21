// -mm=own: Map.groupBy inside a callback given to map is refused at its own call, not as map's (#2025)
function main() {
    print([1, 2].map(x => Map.groupBy([x], y => y).size).join(","));
}
