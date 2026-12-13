// -mm=own: a tuple literal nested in a tuple literal (`[x, [2, [3, 4]]]`) is the local's, as a one-level one is: the
// arrays in it move in with its fields, and the local's release frees them. Looped.
function constants(x: number): number {
    const nt: [number, [number, number[]]] = [x, [2, [3, 4]]];
    nt[1][1].push(5);
    return nt[1][1].length;
}
function runtime(x: number): number {
    let a = [x, x];
    for (let k = 0; k < 300; k++) a.push(k);
    const nt: [number, [number, number[]]] = [x, [x, a]];
    nt[1][1].push(5);
    return nt[1][1].length;
}
function letNested(x: number): number {
    let nt: [number, [number, number[]]] = [x, [2, [x]]];
    nt = [x + 1, [3, [x, x, x]]];
    return nt[1][1].length + nt[0];
}
function returned(x: number): [number, [number, number[]]] {
    return [x, [x, [x]]];
}
function main() {
    let s = 0;
    for (let i = 0; i < 10000; i++) {
        s += constants(i) + runtime(i) + letNested(i) + returned(i)[1][1].length;
    }
    print(s);
}
