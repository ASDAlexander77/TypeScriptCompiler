// What next() sends to a generator declared as a Generator<T>, whose TNext is an `any` (#3100), through a wider one too (#3092)
type IterateResult<T> = { value: T, done: boolean };
interface Generator<T = unknown, TReturn = any, TNext = any> {
    next: (value?: TNext) => IterateResult<T>;
    return?: (value: T) => IterateResult<T>;
    throw?: (e: any) => IterateResult<T>;
}

let seen = "";
function* asks(): Generator<string> { const a = yield "name?"; seen += <string>a + ";"; const b = yield "town?"; seen += <string>b + ";"; }
function* plain() { try { yield "a"; yield "b"; } catch (e) { seen += "caught;"; } }

function main() {
    const g = asks(); g.next(); g.next("Ann"); g.next("Riga");
    assert(seen == "Ann;Riga;", "sent");

    seen = "";
    const w: Generator<number | string> = asks(); w.next(); w.next("Bob"); w.next("Oslo");
    assert(seen == "Bob;Oslo;", "sent through a wider one");

    seen = "";
    const t: Generator<number | string> = plain(); t.next();
    assert(t.throw?.("x").done == true && seen == "caught;", "thrown");
    print("done.");
}

main();
