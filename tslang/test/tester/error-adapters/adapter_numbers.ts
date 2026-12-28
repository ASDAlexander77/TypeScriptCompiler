// Keys and values of type any made numbers, and no Date: its executable has nothing of Date.
// See error-adapters-numbers.cmake.

function main() {
    const point: any = { x: 1.5, name: "p" };
    point["x"] = 2.5;
    print(point["x"], point["name"]);

    const pair: [number, string] = [7, "seven"];
    const tuple: any = pair;
    const position: number = 1;
    print(tuple[position]);

    const words: string[] = ["a", "b", "c"];
    const array: any = words;
    const index: any = 2;
    print(array[index]);
    array["length"] = 1;
    print(array["length"], words.length);
}
