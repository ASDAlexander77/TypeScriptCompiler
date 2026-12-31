// ...and the call gives the place another list: the write goes into the one read first (#2878). -mm=own refuses it.
let a: number[] = [1, 2];
const first = a;
function swap(i: number): number { a = [i, i, i]; return i + 0.5; }

function main() {
    let r: number = 0;
    for (let i = 0; i < 4; i++) {
        const before = a;
        r += i > 0 ? (a[1] = swap(i)) : 0;
        if (i > 0) { assert(before[1] == i + 0.5, "written into the list read"); assert(a.length == 3 && a[1] == i, "the new list as made"); }
    }
    assert(r == 7.5 && first[1] == 1.5, "result");
    let k = 0;
    while ((a[0] = swap(k)) < 3) k++;
    assert(k == 3 && a[0] == 3, "a loop's condition");
    print("done.");
}
main();
