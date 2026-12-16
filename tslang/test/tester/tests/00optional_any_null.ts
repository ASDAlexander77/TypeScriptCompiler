// #1538: `c == null` of an optional `any` did not compile; and one given a value that is undefined is undefined
let log = "";

class Holder { f?: any; }

interface Options { f?: any }

function loose(c?: any) { log += `${c == null}${c == undefined}${c != null}${undefined != c};`; }

function strict(c?: any) { log += `${c === null}${c === undefined}${null !== c}${c !== undefined};`; }

function values(c?: any) { log += `${c == 1.5}${c === "q"}${"q" !== c};`; }

function both(c?: any, d?: any) { log += `${c === d}${c == d};`; }

function unknowns(c?: unknown) { log += `${c == null}${c === undefined}${c === null};`; }

function readField(o: Options) { log += `${o.f == null}${o.f === undefined};`; }

function main() {
    const nothing: any = undefined;

    loose(); loose(null); loose(nothing); loose(1.5);
    assert(log == "truetruefalsefalse;truetruefalsefalse;truetruefalsefalse;falsefalsetruetrue;", "== and !=");

    log = "";
    strict(); strict(null); strict(nothing); strict(1.5);
    assert(log == "falsetruetruefalse;truefalsefalsetrue;falsetruetruefalse;falsefalsetruetrue;", "=== and !==");

    log = "";
    values(); values(1.5); values("q" + "");
    assert(log == "falsefalsetrue;truefalsetrue;falsetruefalse;", "a number, a string");

    log = "";
    both(); both(1.5); both(1.5, 1.5); both("a", "a"); both(nothing); both(null);
    assert(log == "truetrue;falsefalse;truetrue;truetrue;truetrue;falsetrue;", "two optionals");

    log = "";
    unknowns(); unknowns(null); unknowns(nothing); unknowns("q");
    assert(log == "truetruefalse;truefalsetrue;truetruefalse;falsefalsefalse;", "an optional unknown");

    log = "";
    const h = new Holder();
    log += `${h.f == null}${h.f === undefined};`;
    h.f = 2.5;
    log += `${h.f == null};`;
    readField({ f: 1.5 });
    assert(log == "truetrue;false;falsefalse;", "a field");

    print("done.");
}
