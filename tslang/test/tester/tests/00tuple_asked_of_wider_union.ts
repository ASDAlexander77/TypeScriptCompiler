// A tuple asked of a union that holds a shorter or a longer one is made of it, the elements it lacks filled (USER RULING
// 2026-11-27) - also where the union has members that are no tuples: those are a TypeError (#2394).
class Mark { constructor(public n: number) {} }
type Short = [number, string];
type Long = [number, string, number];

function plain(x: Short | Long) { return x as Long; }
function shorter(x: Short | Long) { return x as Short; }
function mixed(x: Short | Long | Mark) { return x as Long; }
function mixedShorter(x: Short | Long | Mark) { return x as Short; }

function main() {
    const a = plain([1, "a"]);
    assert(a[0] == 1 && a[1] == "a" && a[2] == 0);
    const b = shorter([2, "b", 5]);
    assert(b[0] == 2 && b[1] == "b");
    const c = mixed([3, "c"]);
    assert(c[0] == 3 && c[1] == "c" && c[2] == 0);
    const d = mixed([4, "d", 7]);
    assert(d[0] == 4 && d[1] == "d" && d[2] == 7);
    const e = mixedShorter([5, "e", 8]);
    assert(e[0] == 5 && e[1] == "e");

    let thrown = false;
    try {
        mixed(new Mark(1));
    } catch (err) {
        thrown = true;
    }

    assert(thrown);
    print("done.");
}
