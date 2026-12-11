// mm_fuzz.py --sanitize: a program with nothing wrong runs clean under the sanitizer (no report from rc or own).
// Copied from tester/sanitize/clean.ts.
class Node {
    constructor(public v: number, public next?: Node) {}
}

function main() {
    let list: Node | undefined;
    for (let i = 0; i < 100; i++) {
        list = new Node(i, list);
    }

    let sum: number = 0;
    for (let n = list; n; n = n.next) {
        sum += n.v;
    }

    assert(sum == 4950, "the list");
    assert("" + [1, 2] + `${{ a: 1 }}` == "1,2[object Object]", "strings");
    print([3, { a: 4 }], "x" + sum);
    print("done.");
}
