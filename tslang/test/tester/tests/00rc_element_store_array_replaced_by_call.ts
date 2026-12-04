// -mm=rc (found by mm_fuzz.py --classes): `k.arr[0] = g(k)`, where `g` gives `k.arr` another array. The store goes into
// the array the left side read, as JavaScript has it; rc released that array inside `g` and then stored into it and
// grew it. It is held across the right side, and given back at the scope's end - or on the unwind when `g` throws.

class W { x: number; constructor(x: number) { this.x = x; } }
class K { arr: W[] = [new W(1), new W(2)]; }

function churn() {
    const hold: W[][] = [];
    for (let i = 0; i < 64; i++) {
        hold.push([new W(777), new W(778)]);
    }
}

function replace(k: K, x: number): W {
    k.arr = [new W(9), new W(9)];
    churn();
    return new W(x);
}

function replaceOrThrow(k: K, x: number): W {
    k.arr = [new W(9), new W(9)];
    churn();
    if (x % 3 == 0) {
        throw x;
    }

    return new W(x);
}

function main() {
    let s = 0;
    const k = new K();
    for (let i = 0; i < 100; i++) {
        const old = k.arr;
        k.arr[0] = replace(k, i);
        // the old array got the store, the new one did not
        s += old[0].x + k.arr[0].x + k.arr.length;
        // ...and grown past its end
        const before = k.arr;
        k.arr[3] = replace(k, i + 1);
        s += before.length + before[3].x + k.arr.length;
    }

    let caught = 0;
    for (let i = 0; i < 100; i++) {
        try {
            k.arr[1] = replaceOrThrow(k, i);
            s += k.arr[1].x;
        } catch (e) {
            caught++;
        }
    }

    print(s, caught);
    assert(s == 12294 && caught == 34);
    print("done.");
}
