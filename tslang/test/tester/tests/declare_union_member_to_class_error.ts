// A typed declaration given a union is an error when one of its members goes to none of the type's
// (TS2322).
class N {
    s = 1;
}

// (a parameter: a local declared `= 1` is a number there, #2088)
function given(v: number | null) {
    const n: N | null = v;
    print(n ? n.s : 0);
}

function main() {
    given(1);
}
