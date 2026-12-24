// arrays with empty ones among elements of other kinds and depths (#2429)
function main() {
    console.log(JSON.stringify([[], [[]], [[1], []]]));
    console.log(JSON.stringify([[], [1], [[]]]));
    console.log(JSON.stringify([[1], [[1], []]]));
    console.log(JSON.stringify([1, []]));
    console.log(JSON.stringify([[], "a"]));
    console.log(JSON.stringify([true, [], null]));
    console.log(JSON.stringify([{ a: 1 }, []]));
    console.log(JSON.stringify([[1, []], []]));
    console.log([1, []], [[1, []], 5]);
    let n = 2;
    console.log([n, []]);
    console.log("done.");
}

main();
