// `and` has no float instruction: refused, by name
function main() {
    const n: number[] = [1];
    Atomics.and(n, 0, 1);
}
