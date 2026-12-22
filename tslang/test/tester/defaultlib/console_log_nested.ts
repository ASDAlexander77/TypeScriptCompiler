// console.log stops at the third level inside, as Node does: [Object] and [Array] (#2144), and breaks what is nested;
// compared with console_log_nested.expected
interface LN { v: number; next?: LN }

function main() {
    console.log({ f: { g: { h: { i: 1 } } }, k: [[[[1]]]] });
    const list: LN = { v: 1, next: { v: 2, next: { v: 3, next: { v: 4 } } } };
    console.log(list);
    console.log({ words: ["one", "two"], nested: { list: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] } });
    print("done.");
}
