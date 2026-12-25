// An exported const of a literal, imported (#2486): `N` was loaded from the other module's global in each pass of a
// loop it bounds, so the loop was not vectorized.
import { N, HALF, ON, NAME, BIG, NEG, counter, bump, addHere } from "./literal_const_module";

export function addImported(out: f32[], x: f32[]): void { for (let i = 0; i < N; i++) { out[i] += x[i]; } }

function main() {
    const a: f32[] = [];
    const b: f32[] = [];
    for (let i = 0; i < N; i++) { a.push(i); b.push(1); }
    addImported(a, b);
    assert(a[0] == 1 && a[127] == 128, "the importer's loop");
    addHere(a, b);
    assert(a[0] == 2 && a[127] == 129, "the module's loop");

    assert(N == 128 && HALF == 0.5 && ON && NAME == "block" && BIG == 4294967296 && NEG == -3, "values");
    // a variable given one is no literal
    const n: number = N;
    let m = N;
    m++;
    assert(n + m == 257, "widened");
    assert(BIG / 2 == 2147483648 && HALF * 4 == 2 && NEG + N == 125, "arithmetic");
    let total = 0;
    for (let i = NEG; i < N; i += 2) total += i;
    assert(total == 4092, "bounds");

    // an exported `let` is still read where it is
    bump();
    bump();
    assert(counter == 2, "a let");

    print("done.");
}
