// an object held as `object` gives back what its fields hold, whoever made it (#3094)
function a(i: number): object { return { s: "a" + i }; }
function b(i: number): object { return { k: i, s: "b" + i, p: { t: "c" + i }, l: ["d" + i] }; }
function c(i: number): object { const t = "e" + i; return { f: () => t, s: t + "x" }; }
function d(i: number): object { return { k: i }; }
const makers: ((i: number) => object)[] = [a, b, c, d];

interface Maker { m(i: number): object; }
class Direct implements Maker { m(i: number): object { return { s: "f" + i }; } }
class Listed implements Maker { m(i: number): object { return { k: i, u: ["g" + i] }; } }

class Holder { o: object; constructor(i: number) { this.o = { s: "h" + i }; } }

let kept: object = { z: 1 };

function main() {
    const byInterface: Maker[] = [new Direct(), new Listed()];
    let n = 0;
    for (let i = 0; i < 8; i++) {
        const made = makers[i % 4](i);
        n += made ? 1 : 0;
        const other = byInterface[i % 2].m(i);
        n += other ? 1 : 0;
        const holder = new Holder(i);
        n += holder.o ? 1 : 0;
        kept = a(i);
        const list: object[] = [];
        list.push(b(i));
        list.push({ s: "j" + i });
        n += list.length;
    }
    const back = b(7) as { k: number, s: string };
    assert(back.s == "b7" && back.k == 7, back.s);
    assert(n == 40, `${n}`);
}

main();
print("done.");
