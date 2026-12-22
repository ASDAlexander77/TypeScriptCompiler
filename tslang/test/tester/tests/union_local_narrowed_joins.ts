// #2091: a narrowed union local assigned in an inner scope - a branch, a case, a try, a block, a loop, the right side
// of `&&` - or by a closure is read as it is after it, not as it was when it was narrowed

let out = "";
function put(...v: any[]) { for (const e of v) { out += `${e} `; } }

function ifelseAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { x = 7; } else { x = "no"; } put(x); }
function ifelseThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { x = 7; } else { x = "no"; } put(x); }
function ifelseTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { x = 7; } else { x = "no"; } put(x); } }
function iftwiceAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { x = "a"; x = "b"; } put(x); }
function iftwiceThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { x = "a"; x = "b"; } put(x); }
function iftwiceTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { x = "a"; x = "b"; } put(x); } }
function ifnestAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { if (k > 0) { x = "deep"; } } put(x); }
function ifnestThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { if (k > 0) { x = "deep"; } } put(x); }
function ifnestTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { if (k > 0) { x = "deep"; } } put(x); } }
function switchAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; switch (k) { case 1: x = "one"; break; case 2: x = 2; break; } put(x); }
function switchThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; switch (k) { case 1: x = "one"; break; case 2: x = 2; break; } put(x); }
function switchTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { switch (k) { case 1: x = "one"; break; case 2: x = 2; break; } put(x); } }
function fallAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; switch (k) { case 1: x = "one"; case 2: put("in2", x); break; } put(x); }
function fallThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; switch (k) { case 1: x = "one"; case 2: put("in2", x); break; } put(x); }
function fallTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { switch (k) { case 1: x = "one"; case 2: put("in2", x); break; } put(x); } }
function tryAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; try { x = "in try"; throw "e"; } catch (e) { put("catch", x); } put(x); }
function tryThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; try { x = "in try"; throw "e"; } catch (e) { put("catch", x); } put(x); }
function tryTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { try { x = "in try"; throw "e"; } catch (e) { put("catch", x); } put(x); } }
function finallyAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; try { x = "t"; } finally { put("fin", x); } put(x); }
function finallyThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; try { x = "t"; } finally { put("fin", x); } put(x); }
function finallyTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { try { x = "t"; } finally { put("fin", x); } put(x); } }
function closureAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; const g = () => { x = "closure"; }; g(); put(x); }
function closureThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; const g = () => { x = "closure"; }; g(); put(x); }
function andAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; c && (x = "and"); put(x); }
function andThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; c && (x = "and"); put(x); }
function andTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { c && (x = "and"); put(x); } }
function orAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; !c || (x = "or"); put(x); }
function orThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; !c || (x = "or"); put(x); }
function orTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { !c || (x = "or"); put(x); } }
function condAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; const r = c ? (x = "yes") : "z"; put(r); put(x); }
function condThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; const r = c ? (x = "yes") : "z"; put(r); put(x); }
function condTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { const r = c ? (x = "yes") : "z"; put(r); put(x); } }
function blockAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; { x = "blk"; } put(x); }
function blockThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; { x = "blk"; } put(x); }
function blockTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { { x = "blk"; } put(x); } }
function labelAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; lab: { x = "lab"; if (c) break lab; x = 3; } put(x); }
function labelThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; lab: { x = "lab"; if (c) break lab; x = 3; } put(x); }
function labelTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { lab: { x = "lab"; if (c) break lab; x = 3; } put(x); } }
function forofAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; for (const q of [1, 2]) { x = "q" + q; } put(x); }
function forofThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; for (const q of [1, 2]) { x = "q" + q; } put(x); }
function forofTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { for (const q of [1, 2]) { x = "q" + q; } put(x); } }
function forofTAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; for (x of ["p", "r"]) { } put(x); }
function forofTThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; for (x of ["p", "r"]) { } put(x); }
function forofTTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { for (x of ["p", "r"]) { } put(x); } }
function destrAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { [x] = ["d"]; } put(x); }
function destrThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { [x] = ["d"]; } put(x); }
function destrTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { [x] = ["d"]; } put(x); } }
function destrflatAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; [x] = ["d"]; put(x); }
function destrflatThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; [x] = ["d"]; put(x); }
function destrflatTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { [x] = ["d"]; put(x); } }
function incAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { x++; } put(x); }
function incThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { x++; } put(x); }
function incTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { x++; } put(x); } }
function more3Assign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { const k = "local"; x = k; } put(x); }
function more3Three(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { const k = "local"; x = k; } put(x); }
function more3Typeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { const k = "local"; x = k; } put(x); } }
function nestnarrowAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { let y: number | string = 1; y = "yy"; x = y; y = 3; } put(x); }
function nestnarrowThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { let y: number | string = 1; y = "yy"; x = y; y = 3; } put(x); }
function nestnarrowTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { let y: number | string = 1; y = "yy"; x = y; y = 3; } put(x); } }
function compreAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { x = "p"; x += "q"; } put(x); }
function compreThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { x = "p"; x += "q"; } put(x); }
function compreTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { x = "p"; x += "q"; } put(x); } }
function landeqAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { x = ""; x ||= "dflt"; } put(x); }
function landeqThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { x = ""; x ||= "dflt"; } put(x); }
function landeqTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { x = ""; x ||= "dflt"; } put(x); } }
function nestedloopAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; for (let i = 0; i < 2; i++) { if (i == 1) { x = "i" + i; } else { x = i; } } put(x); }
function nestedloopThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; for (let i = 0; i < 2; i++) { if (i == 1) { x = "i" + i; } else { x = i; } } put(x); }
function nestedloopTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { for (let i = 0; i < 2; i++) { if (i == 1) { x = "i" + i; } else { x = i; } } put(x); } }
function thenclosAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { x = "s"; } const g = () => x; put(g()); put(x); }
function thenclosThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { x = "s"; } const g = () => x; put(g()); put(x); }
function thenclosTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { x = "s"; } const g = () => x; put(g()); put(x); } }
function addeqAssign(c: boolean, k: number) { let x: number | string = "init"; x = k; if (c) { x += 1; } put(x); }
function addeqThree(c: boolean, k: number) { let x: number | string | boolean = "init"; x = k; if (c) { x += 1; } put(x); }
function addeqTypeof(c: boolean, k: number) { let x: number | string = k; if (typeof x == "number") { if (c) { x += 1; } put(x); } }

function check(name: string, expected: string) {
    if (out != expected) { print(name, "got", out, "expected", expected); }
    assert(out == expected, name);
    out = "";
}

function main() {
    ifelseAssign(true, 1); ifelseAssign(false, 2); check("ifelseAssign", "7 no ");
    ifelseThree(true, 1); ifelseThree(false, 2); check("ifelseThree", "7 no ");
    ifelseTypeof(true, 1); ifelseTypeof(false, 2); check("ifelseTypeof", "7 no ");
    iftwiceAssign(true, 1); iftwiceAssign(false, 2); check("iftwiceAssign", "b 2 ");
    iftwiceThree(true, 1); iftwiceThree(false, 2); check("iftwiceThree", "b 2 ");
    iftwiceTypeof(true, 1); iftwiceTypeof(false, 2); check("iftwiceTypeof", "b 2 ");
    ifnestAssign(true, 1); ifnestAssign(false, 2); check("ifnestAssign", "deep 2 ");
    ifnestThree(true, 1); ifnestThree(false, 2); check("ifnestThree", "deep 2 ");
    ifnestTypeof(true, 1); ifnestTypeof(false, 2); check("ifnestTypeof", "deep 2 ");
    switchAssign(true, 1); switchAssign(false, 2); check("switchAssign", "one 2 ");
    switchThree(true, 1); switchThree(false, 2); check("switchThree", "one 2 ");
    switchTypeof(true, 1); switchTypeof(false, 2); check("switchTypeof", "one 2 ");
    fallAssign(true, 1); fallAssign(false, 2); check("fallAssign", "in2 one one in2 2 2 ");
    fallThree(true, 1); fallThree(false, 2); check("fallThree", "in2 one one in2 2 2 ");
    fallTypeof(true, 1); fallTypeof(false, 2); check("fallTypeof", "in2 one one in2 2 2 ");
    tryAssign(true, 1); tryAssign(false, 2); check("tryAssign", "catch in try in try catch in try in try ");
    tryThree(true, 1); tryThree(false, 2); check("tryThree", "catch in try in try catch in try in try ");
    tryTypeof(true, 1); tryTypeof(false, 2); check("tryTypeof", "catch in try in try catch in try in try ");
    finallyAssign(true, 1); finallyAssign(false, 2); check("finallyAssign", "fin t t fin t t ");
    finallyThree(true, 1); finallyThree(false, 2); check("finallyThree", "fin t t fin t t ");
    finallyTypeof(true, 1); finallyTypeof(false, 2); check("finallyTypeof", "fin t t fin t t ");
    closureAssign(true, 1); closureAssign(false, 2); check("closureAssign", "closure closure ");
    closureThree(true, 1); closureThree(false, 2); check("closureThree", "closure closure ");
    andAssign(true, 1); andAssign(false, 2); check("andAssign", "and 2 ");
    andThree(true, 1); andThree(false, 2); check("andThree", "and 2 ");
    andTypeof(true, 1); andTypeof(false, 2); check("andTypeof", "and 2 ");
    orAssign(true, 1); orAssign(false, 2); check("orAssign", "or 2 ");
    orThree(true, 1); orThree(false, 2); check("orThree", "or 2 ");
    orTypeof(true, 1); orTypeof(false, 2); check("orTypeof", "or 2 ");
    condAssign(true, 1); condAssign(false, 2); check("condAssign", "yes yes z 2 ");
    condThree(true, 1); condThree(false, 2); check("condThree", "yes yes z 2 ");
    condTypeof(true, 1); condTypeof(false, 2); check("condTypeof", "yes yes z 2 ");
    blockAssign(true, 1); blockAssign(false, 2); check("blockAssign", "blk blk ");
    blockThree(true, 1); blockThree(false, 2); check("blockThree", "blk blk ");
    blockTypeof(true, 1); blockTypeof(false, 2); check("blockTypeof", "blk blk ");
    labelAssign(true, 1); labelAssign(false, 2); check("labelAssign", "lab 3 ");
    labelThree(true, 1); labelThree(false, 2); check("labelThree", "lab 3 ");
    labelTypeof(true, 1); labelTypeof(false, 2); check("labelTypeof", "lab 3 ");
    forofAssign(true, 1); forofAssign(false, 2); check("forofAssign", "q2 q2 ");
    forofThree(true, 1); forofThree(false, 2); check("forofThree", "q2 q2 ");
    forofTypeof(true, 1); forofTypeof(false, 2); check("forofTypeof", "q2 q2 ");
    forofTAssign(true, 1); forofTAssign(false, 2); check("forofTAssign", "r r ");
    forofTThree(true, 1); forofTThree(false, 2); check("forofTThree", "r r ");
    forofTTypeof(true, 1); forofTTypeof(false, 2); check("forofTTypeof", "r r ");
    destrAssign(true, 1); destrAssign(false, 2); check("destrAssign", "d 2 ");
    destrThree(true, 1); destrThree(false, 2); check("destrThree", "d 2 ");
    destrTypeof(true, 1); destrTypeof(false, 2); check("destrTypeof", "d 2 ");
    destrflatAssign(true, 1); destrflatAssign(false, 2); check("destrflatAssign", "d d ");
    destrflatThree(true, 1); destrflatThree(false, 2); check("destrflatThree", "d d ");
    destrflatTypeof(true, 1); destrflatTypeof(false, 2); check("destrflatTypeof", "d d ");
    incAssign(true, 1); incAssign(false, 2); check("incAssign", "2 2 ");
    incThree(true, 1); incThree(false, 2); check("incThree", "2 2 ");
    incTypeof(true, 1); incTypeof(false, 2); check("incTypeof", "2 2 ");
    more3Assign(true, 1); more3Assign(false, 2); check("more3Assign", "local 2 ");
    more3Three(true, 1); more3Three(false, 2); check("more3Three", "local 2 ");
    more3Typeof(true, 1); more3Typeof(false, 2); check("more3Typeof", "local 2 ");
    nestnarrowAssign(true, 1); nestnarrowAssign(false, 2); check("nestnarrowAssign", "yy 2 ");
    nestnarrowThree(true, 1); nestnarrowThree(false, 2); check("nestnarrowThree", "yy 2 ");
    nestnarrowTypeof(true, 1); nestnarrowTypeof(false, 2); check("nestnarrowTypeof", "yy 2 ");
    compreAssign(true, 1); compreAssign(false, 2); check("compreAssign", "pq 2 ");
    compreThree(true, 1); compreThree(false, 2); check("compreThree", "pq 2 ");
    compreTypeof(true, 1); compreTypeof(false, 2); check("compreTypeof", "pq 2 ");
    landeqAssign(true, 1); landeqAssign(false, 2); check("landeqAssign", "dflt 2 ");
    landeqThree(true, 1); landeqThree(false, 2); check("landeqThree", "dflt 2 ");
    landeqTypeof(true, 1); landeqTypeof(false, 2); check("landeqTypeof", "dflt 2 ");
    nestedloopAssign(true, 1); nestedloopAssign(false, 2); check("nestedloopAssign", "i1 i1 ");
    nestedloopThree(true, 1); nestedloopThree(false, 2); check("nestedloopThree", "i1 i1 ");
    nestedloopTypeof(true, 1); nestedloopTypeof(false, 2); check("nestedloopTypeof", "i1 i1 ");
    thenclosAssign(true, 1); thenclosAssign(false, 2); check("thenclosAssign", "s s 2 2 ");
    thenclosThree(true, 1); thenclosThree(false, 2); check("thenclosThree", "s s 2 2 ");
    thenclosTypeof(true, 1); thenclosTypeof(false, 2); check("thenclosTypeof", "s s 2 2 ");
    addeqAssign(true, 1); addeqAssign(false, 2); check("addeqAssign", "2 2 ");
    addeqThree(true, 1); addeqThree(false, 2); check("addeqThree", "2 2 ");
    addeqTypeof(true, 1); addeqTypeof(false, 2); check("addeqTypeof", "2 2 ");
    print("done.");
}
