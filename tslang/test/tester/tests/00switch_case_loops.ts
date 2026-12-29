// The variables of a block or a loop in a switch's case are its own: one for each turn, given back by it (#2681, #2680)
function call(f: (x: number) => string): number { let n = 0; for (let i = 0; i < 3; i++) n += f(i).length; return n; }
function bad(x: number): string { if (x == 1) throw 7; return "b"; }

function closures(k: number): string {
    const fs: (() => number)[] = [];
    switch (k) {
        case 1: for (let i = 0; i < 3; i++) { let d = i * 10; fs.push(() => d); d++; } break;
        case 2: for (const x of [4, 5, 6]) { fs.push(() => x); } break;
        case 3: for (let i = 0; i < 3; i++) fs.push(() => i); break;
        case 4: let j = 0; while (j < 3) { const e = j * 2; let g = e + 1; j++; fs.push(() => e + g); } break;
        case 5: for (const q in { a: 1, b: 2 }) { let l = q.length; fs.push(() => l); l += 5; } break;
        case 6: let m = 0; do { let d = m; try { let t = m * 2; fs.push(() => d + t); bad(m); t++; } catch (e) { let c = 50; fs.push(() => c + d); } } while (++m < 3); break;
        case 7: for (let i = 0; i < 4; i++) { switch (i) { case 1: continue; default: let s = i; if (i > 0) { let w = i * 3; fs.push(() => w + s); } s++; } } break;
        case 8: a: for (let i = 0; i < 3; i++) { b: { let d = i; fs.push(() => d); if (i == 1) break b; d += 7; } } break;
    }
    let r = "";
    for (const g of fs) r += g() + ",";
    return r;
}

function texts(k: number): number {
    let r = 0;
    switch (k) {
        case 1:
            for (let i = 0; i < 3; i++) {
                let d = "t" + i;
                if (i == 1) continue;
                call(x => { d += x + i; return d; });
                r += d.length;
                if (r > 90) break;
            }
            break;
        case 2: for (let i = 0; i < 3; i++) { bad(i); let d = 3; call(x => { d = x; return "b"; }); r += d; }
        case 3: return r;
        case 4: { let d = "z" + k; call(x => { d += x; return d; }); return d.length; }
        case 5: { const s = "z" + k; const o = [s]; call(x => o[0] + x); r = o[0].length; }
        case 6: lab: { let d = 4; if (r == 0) break lab; call(x => { d += x; return "b"; }); r += d; }
    }
    return r;
}

function main() {
    const expected = ["1,11,21,", "4,5,6,", "0,1,2,", "1,5,9,", "6,6,", "1,3,51,7,", "9,13,", "7,1,9,", ""];
    for (let k = 1; k < 10; k++) {
        assert(closures(k) == expected[k - 1], "closures");
    }

    for (let i = 0; i < 5; i++) {
        let r = "";
        for (let k = 1; k < 8; k++) {
            try { r += texts(k) + ";"; } catch (e) { r += "e;"; }
        }
        assert(r == "10;e;0;5;9;0;0;", "texts");
    }

    print("done.");
}

main();
