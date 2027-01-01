// An object made of whole numbers stays the one object where a function that returns it, or a list or an object that holds it, is given
// as what an interface says (#3023): it was copied, and what was written there was lost
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

interface Size { name: string; h: number }

const shared = { name: "a", h: 1 };
const get = () => shared;
const s: Size = get();
s.h = 4.5;
same("arrow", `${shared.h}`, "4.5");

const second = { name: "b", h: 2 };
function inner() { return second; }
function outer() { return inner(); }
function grow(z: Size) { z.h = 2.5; }
grow(outer());
same("functions", `${second.h}`, "2.5");

const whole = { h: 7 };
function wholeOf() { return whole; }
same("whole", `${wholeOf().h / 2} ${whole.h % 4}`, "3.5 3");
print("done.");
