// --sanitize=address under rc: an array made where a value is chosen, read and kept by nothing (#2755)
let n = 0;
type A = (p: any) => void;
function use(q: number[]) { n += q.length; }
function on(f: (q: number[]) => void): A { return f as A; }
function rest(f: (...a: [string, number[]]) => void): (...a: any[]) => void { return f as (...a: any[]) => void; }

// `[i, i + 1]` is held as an int[]: a number[] is made of it. One of numbers is read as it is
function given(a: any) { use(a as number[]); }
function read(a: any) { n += (a as number[]).length; }
function spread(a: any) { use([...(a as number[]), 1]); }
function local(a: any) { const q = a as number[]; use(q); use(q); }
function returned(a: any): number[] { return a as number[]; }
function pairs(a: any) { const p = a as [string, number][]; n += p[0][0].length + p[0][1]; }
function rows(a: any) { n += (a as string[][])[0][0].length; }
function chosen(c: boolean, i: number, q: string[]) { const f = (r: string[]) => { n += r.length; }; f(c ? [...q, "b" + i] : q); f(c ? ["a" + i] : q); }

function main() {
    const floats: number[] = [1.5, 2.5];
    for (let i = 0; i < 3; i++) {
        given([i, i + 1]); given(floats);
        read([i, i + 1]); read(floats);
        spread([i, i + 1]); spread(floats);
        local([i, i + 1]); local(floats);
        n += returned([i, i + 1]).length + returned(floats).length;
        on(q => { n += q.length; })([i, i + 1]);
        on(q => { n += q.length; })(floats);
        rest((s, q) => { n += s.length + q.length; })("s" + i, [i, i + 1]);
        pairs([["k" + i, i]]);
        rows([["q" + i], ["r"]]);
        chosen(i % 2 == 0, i, ["z"]);
    }

    assert(n == 125 && floats.length == 2, "n " + n);
    print("done.");
}
