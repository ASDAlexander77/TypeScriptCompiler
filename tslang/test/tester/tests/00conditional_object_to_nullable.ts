// `c ? null : { n: i }` where nothing types the literal (an argument of push) is an `{ n: int } | null`; given to an
// `{ n: number } | null` it is cast: null stays null, an object becomes one of the receiver's fields. The pointer was
// taken as it was, and the int read as a number (#2588).

type Inner = { n: number };

function take(p: Inner | null): number { return p === null ? -1 : p.n; }

function main() {
    const ps: (Inner | null)[] = [];
    for (let i = 0; i < 6; i++) {
        ps.push(i % 3 == 0 ? null : { n: i });
    }

    assert(ps.length == 6);
    for (let i = 0; i < 6; i++) {
        const p = ps[i];
        if (i % 3 == 0) {
            assert(p === null, "null stays null");
        }
        else {
            assert(p !== null && p.n == i, "an object of the receiver's fields");
            assert(take(p) == i);
        }
    }

    // the other way round, and a fraction written to the field after
    const qs: (Inner | null)[] = [];
    for (let i = 1; i < 4; i++) {
        qs.push(i % 2 == 1 ? { n: i } : null);
    }

    assert(qs[0]!.n == 1 && qs[1] === null && qs[2]!.n == 3);
    qs[0]!.n = 2.5;
    assert(qs[0]!.n == 2.5);

    // given to a parameter, an element, a variable: as before
    const i = 4;
    assert(take(i % 3 == 0 ? null : { n: i }) == 4);
    qs[1] = i % 3 == 0 ? null : { n: i };
    assert(qs[1]!.n == 4);
    let v: Inner | null = null;
    v = i % 3 == 0 ? null : { n: i };
    assert(v!.n == 4);

    print("done.");
}

main();
