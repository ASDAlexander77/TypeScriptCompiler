// JSON.stringify and for...of of unions of arrays, and of arrays with an empty one in them (#2429)
function main() {
    const strings: string[] | number[] = ["a", "b"];
    console.log(JSON.stringify(strings));
    const numbers: string[] | number[] | number = [1.5, 2];
    console.log(JSON.stringify(numbers));
    console.log(JSON.stringify([["a"], [1]]));
    console.log(JSON.stringify([[1], [], [2, 3]]));
    const mixed: string[] | boolean[] | { a: number } = { a: 1 };
    console.log(JSON.stringify(mixed));
    console.log("done.");
}

main();
