// --check-reads --opt: the check is two compares where the element is read, not a call. Without a default library the
// program's own RangeError is the one thrown.
class RangeError {
    constructor(public message: string) { }
}

function sum(a: number[], n: int): number {
    let s: number = 0;
    for (let i = 0; i < n; i++) s += a[i];
    return s;
}

function main() {
    const a = [1.5, 2.5];
    try {
        print(sum(a, 2));
        print(sum(a, 3));
    } catch (e: RangeError) {
        print(e.message);
    }
    print("done.");
}
