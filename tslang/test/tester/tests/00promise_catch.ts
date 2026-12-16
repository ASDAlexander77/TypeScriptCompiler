// `f().catch(g)` and `.finally(g)` of a promise that is rejected: the exception went on past them (#1640)
let log = "";

async function bad(): Promise<number> {
    if (log.length >= 0) throw "x";
    return 1;
}

async function ok() {
    return "v";
}

async function nothing() {
    log += "ran ";
}

class Own {
    catch(f: (x: number) => void) {
        f(9);
        return this;
    }
}

function own() {
    return new Own();
}

async function main() {
    bad().catch(e => { log += (e as string) + " "; });
    assert(await bad().catch(() => 5) == 5);
    assert(await ok().catch(() => "bad") == "v");
    nothing().catch(e => { log += "no "; });
    bad().catch(e => { log += "c "; }).finally(() => { log += "fin "; });
    const handler = (e: any) => { log += "h "; };
    bad().catch(handler);
    // a `catch` of the object's own
    own().catch(x => { log += x; });
    assert(log == "x ran c fin h 9");
    print("done.");
}

main();
