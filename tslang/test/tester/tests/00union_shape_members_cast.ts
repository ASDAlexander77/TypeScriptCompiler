// not own: which of the branches owns the object can't be proven there
// a union of object shapes given where a member's field is of a wider type (#1755)
type Result<T, E> = { ok: true; value: T } | { ok: false; error: E };

function ok<T>(value: T): Result<T, never> {
    return { ok: true, value };
}

function fail<E>(error: E): Result<never, E> {
    return { ok: false, error };
}

function parse(good: boolean): Result<number, string> {
    return good ? ok(1.5) : fail("bad");
}

function text(r: Result<number, string>) {
    return r.ok ? "v" + r.value : "e" + r.error;
}

type Narrow = { ok: false; e: number } | { ok: true; v: string };
type Wide = { ok: false; e: number | string } | { ok: true; v: string };

function widen(n: Narrow): Wide {
    return n;
}

function main() {
    assert(text(parse(true)) == "v1.5" && text(parse(false)) == "ebad", "never in a member");
    const w = widen({ ok: false, e: 3 });
    assert(!w.ok && w.e == 3, "a wider field");
    const v = widen({ ok: true, v: "x" });
    assert(v.ok && v.v == "x", "the other member");
    print("done.");
}
