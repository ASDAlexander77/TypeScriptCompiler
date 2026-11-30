// --sanitize=address: a program with nothing wrong runs clean under the sanitizer, objects made and released
// (rc, own) or collected (gc), strings joined and printed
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
