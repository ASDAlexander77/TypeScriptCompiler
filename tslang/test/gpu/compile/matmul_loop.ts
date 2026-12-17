// gpuMatMul in a `for...of`: "variable .a redeclared", a warning about a name the program does not have (#1732)
function main() {
    const p: float[] = [1, 2, 3, 4];
    const r: float[] = [0, 0, 0, 0];
    const one: float[] = [1, 0, 0, 1];
    const two: float[] = [2, 0, 0, 2];

    let sum: number = 0;
    for (const q of [one, two]) {
        gpuMatMul(r, p, q, 2, 2, 2);
        for (let i = 0; i < 4; i++) sum += r[i] * (i + 1);
    }

    // (1 + 4 + 9 + 16) of p times one, twice that of p times two
    assert(sum == 90);
    print("done.");
}
