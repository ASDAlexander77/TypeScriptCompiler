// #2172: a typed array of what an iterable gives and of an array of other numbers, set(array, offset)
function* numbers() { yield 3; yield 4; }

function main() {
    const nums = [1, 2, 300];
    const fractions: number[] = [1.5, 2.5];
    console.log(new Uint16Array(new Set([1, 2])), new Uint8Array(numbers()));
    console.log(new Uint8Array(nums), new Int32Array(fractions), new Float64Array(fractions));
    const a = new Uint8Array(6);
    a.set([1, 2, 3]);
    a.set(new Uint8Array([9, 8]), 4);
    console.log(a);
    a.set(a.subarray(0, 3), 1);
    console.log(a.join());
    try {
        a.set([1, 2, 3], 4);
        console.log("set");
    } catch (e) {
        console.log("out of bounds");
    }
    const f = new Float32Array(3);
    f.set(fractions, 1);
    console.log(f);
    console.log("done.");
}
