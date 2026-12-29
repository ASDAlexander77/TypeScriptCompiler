// An arrow that is another's expression body is typed by the return type written, when it captures too (#2674). Not under
// -mm=own, which cannot give the closure a text of the caller's.

type Result = { ok: true, v: string, i: number } | { ok: false, i: number };
type Parser = (s: string, i: number) => Result;

const either = (c: string): Parser => (s, i) => s == c ? { ok: true, v: c, i: i + 1 } : { ok: false, i };
const eitherBlock = (c: string): Parser => (s, i) => {
    if (s == c) {
        return { ok: true, v: c, i: i + 1 };
    }

    return { ok: false, i };
};

function main() {
    assert(either("a")("a", 0).ok && !either("a")("b", 0).ok, "a returned arrow");
    const r = eitherBlock("a")("a", 3);
    assert(r.ok && r.v == "a" && r.i == 4, "a returned arrow with a block");
    print("done.");
}

main();
