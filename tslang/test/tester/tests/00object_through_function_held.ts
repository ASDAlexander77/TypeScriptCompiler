// An object made of whole numbers stays the one object where a function that returns it, or a list or an object that holds it, is given
// as what an interface says (#3023): it was copied, and what was written there was lost
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

interface Size { name: string; h: number }

const held = { name: "c", h: 3 };
const list = [held];
const sizes: Size[] = list;
sizes[0].h = 0.5;
same("list", `${held.h}`, "0.5");

const left = { name: "l", h: 1 };
const right = { name: "r", h: 2 };
const pair = { left: left, right: right };
function widen(p: { left: Size; right: Size }) { p.left.h = 1.5; }
widen(pair);
same("pair", `${left.h} ${right.h}`, "1.5 2");

function make() { const o = { name: "m", h: 1 }; return o; }
const made = make();
const seen: Size = made;
seen.h = 6.5;
same("made", `${made.h}`, "6.5");

print("done.");
