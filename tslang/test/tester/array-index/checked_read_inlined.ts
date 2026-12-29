// --check-reads --opt: the check is compares where the element is read, in a loop that only reads and in one that
// stores too, not a call of the function that has them
export function sumUpTo(a: number[], n: int): number {
    let s: number = 0;
    for (let i = 0; i < n; i++) s += a[i];
    return s;
}

export function sumAll(a: number[]): number {
    let s: number = 0;
    for (let i = 0; i < a.length; i++) s += a[i];
    return s;
}

export function scaleAll(a: number[], k: number): void {
    for (let i = 0; i < a.length; i++) a[i] = a[i] * k;
}

function main() {
    const a: number[] = [];
    for (let i = 0; i < 10; i++) a.push(i + 0.5);
    scaleAll(a, 2);
    assert(sumAll(a) == 100 && sumUpTo(a, 2) == 4);
    let said = "";
    try {
        sumUpTo(a, 11);
    } catch (e) {
        if (e instanceof RangeError) said = e.message;
    }
    assert(said == "Invalid array index: element 10 read of an array of 10");
    print("done.");
}
