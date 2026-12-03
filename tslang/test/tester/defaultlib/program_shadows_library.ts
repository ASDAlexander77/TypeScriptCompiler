// A function of the program named as a function of the default library is the program's own: the program's code
// calls it, with the type it is declared with, and the library's code (a generic of it instantiated here) still
// calls the library's. Before, the program's function took the library function's type (`sleep(ms: number): string`
// beside the library's `sleep<T>(milliseconds: T): void`: "can't find return variable"), or a call of it called the
// library's (a program `__is_any` gave `false`).

// the library's generic sleep<T>(milliseconds: T): void
function sleep(ms: number): string {
    return "slept " + ms;
}

// the library's generic __is_any<V>, which its hashCode<K> calls for a Map's `any` keys
function __is_any(s: string) {
    return 7;
}

// the library's generic __moveAll<T>(source: T[], target: T[]): void, which its toSpliced calls; the program's is
// generic too, and its instance is not the library's
function __moveAll<T>(source: T[], target: T[]): string {
    return "moved " + source.length;
}

// declared by the library (lib.d.ts): `declare function __jsx_Fragment(props: null, children: any[]): JsxElement`
function __jsx_Fragment(a: int) {
    return a + 1;
}

function main() {
    // the program's own, called before they are declared too
    assert(later(5) == "later 5", "a program function declared after its call");

    assert(sleep(3) == "slept 3", "the program's sleep");
    assert(__is_any("x") == 7, "the program's __is_any");
    assert(__moveAll([1, 2], [3]) == "moved 2", "the program's generic __moveAll");
    assert(__jsx_Fragment(1) == 2, "the program's __jsx_Fragment");

    // the library's code calls the library's
    const m = new Map<any, int>();
    const k1: any = 1;
    const k2: any = "two";
    m.set(k1, 10);
    m.set(k2, 20);
    assert(m.get(k1) == 10 && m.get(k2) == 20, "the library's hashCode calls its own __is_any");

    const spliced = [1, 2, 3, 4].toSpliced(1, 2, 8, 9);
    assert(spliced.length == 4 && spliced[0] == 1 && spliced[1] == 8 && spliced[2] == 9 && spliced[3] == 4,
        "the library's toSpliced calls its own __moveAll");

    print("done.");
}

function later(n: int) {
    return "later " + n;
}
