// A write to an element of an array slot that holds null (GitHub #1152): the growth gives the slot a header of
// its own, and the element is stored through it, not through the null header read before the growth.
class Grid {
    rows: number[][] = [];
}

function seven(): number {
    return 7;
}

function main() {
    const m: number[][] = [];
    m.length = 2;
    m[1][0] = 5;
    m[0][2] = 3;
    assert(m[1].length == 1 && m[1][0] == 5, "m[1]");
    assert(m[0].length == 3 && m[0][2] == 3 && m[0][0] == 0, "m[0]");

    const g = new Grid();
    g.rows.length = 3;
    for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 4; j++) {
            g.rows[i][j] = i * 10 + j;
        }
    }

    assert(g.rows[2].length == 4 && g.rows[2][3] == 23 && g.rows[0][1] == 1, "g.rows");

    const s: string[][] = [];
    s.length = 1;
    s[0][1] = "b" + m.length;
    assert(s[0].length == 2 && s[0][1] == "b2", "s[0]");

    // a call on the right side: the array read is held in a slot of its own across it, and the place is given the
    // header the growth made there
    const c: number[][] = [];
    c.length = 2;
    c[1][0] = seven();
    assert(c[1].length == 1 && c[1][0] == 7, "c[1] = call");

    const h = new Grid();
    h.rows.length = 2;
    for (let i = 0; i < 5; i++) {
        h.rows[1][i] = seven() + i;
    }

    assert(h.rows[1].length == 5 && h.rows[1][4] == 11 && h.rows[0].length == 0, "h.rows[1] = call");

    print("done.");
}
