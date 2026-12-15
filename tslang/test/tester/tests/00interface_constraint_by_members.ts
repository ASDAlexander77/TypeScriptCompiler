// #1513: an object, or one of a class with no `implements`, is given where a generic's constraint is an interface it
// has the members of
let log = "";

interface Handler { c: (max: number) => void }

interface Method { c(max: number): void }

interface Named { n: number; s?: string }

interface Both extends Named { t: string }

interface Linked { n: number; next?: Linked }

interface Reads { read(): number }

function call<M extends Handler>(m: M) { m.c(7.5); }

function callMethod<M extends Method>(m: M) { m.c(7.5); }

function half<M extends Named>(m: M): number { return m.n / 2; }

function both<M extends Both>(m: M): string { return m.t + m.n; }

function linked<M extends Linked>(m: M): number { return m.n; }

function reads<M extends Reads>(m: M): number { return m.read(); }

class Plain { n = 4.5; }

class Reader { read() { return 2.5; } }

type Which<T> = T extends Named ? string : number;

function main() {
    call({ c: (max: number) => { log += `${max};`; } });
    call({ c: (max?: number) => { log += `${max};`; } });
    call({ c: (max = 3) => { log += `${max};`; } });
    call({ c(max: number) { log += `${max};`; } });
    let base = 1;
    call({ c: (max) => { log += `${max + base};`; } });
    assert(log == "7.5;7.5;7.5;7.5;8.5;", "a property of a function type");

    log = "";
    callMethod({ c: (max: number) => { log += `${max};`; } });
    callMethod({ c(max: number) { log += `${max};`; } });
    assert(log == "7.5;7.5;", "a method");

    assert(half({ n: 2.5 }) == 1.25, "an optional member left out");
    assert(half({ n: 2.5, s: "a", more: true }) == 1.25, "an optional member given, and one more");
    assert(both({ n: 2.5, t: "t" }) == "t2.5", "an inherited member");
    assert(linked({ n: 3.5, next: { n: 1.5 } }) == 3.5, "an interface naming itself");
    assert(half(new Plain()) == 2.25, "a class with the field");
    assert(reads(new Reader()) == 2.5, "a class with the method");

    const yes: Which<{ n: number }> = "yes";
    const no: Which<{ z: number }> = 1.5;
    assert(yes == "yes" && no == 1.5, "a conditional type");

    print("done.");
}
