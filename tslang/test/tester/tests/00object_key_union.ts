// #1554: an object indexed by a variable of a union of its keys, read and written
type State = "idle" | "run" | "done";

const next: Record<State, State> = { idle: "run", run: "done", done: "idle" };

function side(o: { w: number, h: number }, k: "w" | "h") { return o[k]; }

function widen(o: { w: number, h: number }, k: "w" | "h", by: number) { o[k] = o[k] + by; }

function mixed(o: { n: number, s: string }, k: "n" | "s") { return `${o[k]}`; }

function total(o: { w: number, h: number }) {
    let sum: number = 0;
    const keys: ("w" | "h")[] = ["w", "h"];
    for (const k of keys) sum += o[k];
    return sum;
}

interface Named { first: string; last: string }

function part(n: Named, k: keyof Named) { return n[k]; }

enum Dir { Up, Down }

enum Tone { Low = "low", High = "high" }

function label(m: Record<Dir, string>, d: Dir) { return m[d]; }

function level(m: { [k in Tone]: number }, t: Tone) { return m[t]; }

function main() {
    let s: State = "idle";
    let path = "";
    for (let i = 0; i < 4; i++) { s = next[s]; path += s + ","; }
    assert(path == "run,done,idle,run,", "states");

    const box = { w: 2.5, h: 4 + 0.5 };
    assert(side(box, "w") == 2.5 && side(box, "h") == 4.5, "a field by its key");
    widen(box, "h", 1);
    assert(box.h == 5.5 && box.w == 2.5, "written");
    assert(total(box) == 8, "in a loop");

    assert(mixed({ n: 1.5, s: "t" }, "n") == "1.5" && mixed({ n: 1.5, s: "t" }, "s") == "t", "fields of two types");

    assert(part({ first: "f", last: "l" }, "last") == "l", "an interface by its keyof");

    const names: Record<Dir, string> = { [Dir.Up]: "up", [Dir.Down]: "down" };
    assert(names[Dir.Up] == "up" && names[Dir.Down] == "down", "an enum's members");
    assert(label(names, Dir.Down) == "down" && label(names, Dir.Up) == "up", "a value of an enum");
    assert(level({ [Tone.Low]: 1.5, [Tone.High]: 2.5 }, Tone.High) == 2.5, "a string enum");

    print("done.");
}
