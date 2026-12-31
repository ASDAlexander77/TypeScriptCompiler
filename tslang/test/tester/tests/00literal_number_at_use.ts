// An untyped object literal with integer values, its variable given where `number` fields are expected (#1316, USER
// RULING 2026-12-13 "type from first use"): the literal's integer fields are s32, so the call took a copy in the
// parameter type's layout and the callee's change was lost (tslang printed 100 where Node prints 70). A literal declared
// into an untyped `const` or `let` now types such a field `number` where its variable is given for one - a call's
// argument (a function, a method, a static method, a function value declared after it), a typed variable - so the
// variable is that object. Other integer fields stay s32. Every model, -mm=own too (there a
// second holder that keeps the object moves it, as a class object: see own/own_literal_number_at_use.ts).
interface Unit { hp: number; x: number }
type Pos = { x: number; y: number };

function hurt(u: Unit): void { u.hp -= 30; }
function move(p: Pos) { p.x += 2; }
function sum(p: { x: number; y: number }) { return p.x + p.y; }

class Game {
    hit(u: Unit) { u.hp -= 1; }
    static heal(u: Unit) { u.hp += 2; }
}

function main() {
    // the issue's program
    const a = { hp: 100, x: 0 };
    hurt(a);
    const b = { hp: 100.5, x: 0.5 };
    hurt(b);
    const c = { x: 0.5, hp: 100.5 };
    hurt(c);
    assert(a.hp == 70 && b.hp == 70.5 && c.hp == 70.5);

    // an object type, an inline one, a method, a static method, a function value declared after the literal
    const p = { x: 1, y: 2 };
    move(p);
    assert(p.x == 3);
    const q = { x: 3, y: 4 };
    assert(sum(q) == 7);
    const g = new Game();
    const m = { hp: 10, x: 0 };
    g.hit(m);
    assert(m.hp == 9);
    const s = { hp: 10, x: 0 };
    Game.heal(s);
    assert(s.hp == 12);
    const d = { hp: 10, x: 0 };
    const f = (u: Unit) => { u.hp -= 4; };
    f(d);
    assert(d.hp == 6);

    // a typed variable given it, and a literal with a field the type does not have
    let n = { hp: 5, x: 1 };
    const u: Unit = n;
    u.hp = 99;
    assert(n.hp == 99);
    const k = { hp: 7, x: 1, tag: "t" };
    hurt(k);
    assert(k.hp == -23);

    // a plain integer local is a `number` where one is stored in it (#2911)
    let i = 0;
    i = 2.5;
    assert(i == 2.5);

    print("done.");
}
