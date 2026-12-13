// #1316 under -mm=own (USER RULING 2026-12-13 "type from first use"): an untyped object literal with integer values,
// its variable given where `number` fields are expected, has those fields typed `number` at its declaration, so the
// callee is given the same object (no copy, no "Cloned object is used" warning) and its change is seen. A call lends
// the object; a callee that keeps it takes it as its last use.
interface Unit { hp: number; x: number }
type Pos = { x: number; y: number };

function hurt(u: Unit): void { u.hp -= 30; }
function move(p: Pos) { p.x += 2; }
function sum(p: { x: number; y: number }) { return p.x + p.y; }

class Game {
    hit(u: Unit) { u.hp -= 1; }
    static heal(u: Unit) { u.hp += 2; }
}

class Squad {
    all: Unit[] = [];
    add(u: Unit) { this.all.push(u); }
}

function main() {
    // the issue's program
    const a = { hp: 100, x: 0 };
    hurt(a);
    const b = { hp: 100.5, x: 0.5 };
    hurt(b);
    const c = { x: 0.5, hp: 100.5 };
    hurt(c);
    assert(a.hp == 70 && b.hp == 70.5 && c.hp == 70.5, "the issue");

    // an object type, an inline one, a method, a static method, a function value declared after the literal
    const p = { x: 1, y: 2 };
    move(p);
    assert(p.x == 3, "object type");
    const q = { x: 3, y: 4 };
    assert(sum(q) == 7, "inline type");
    const g = new Game();
    const m = { hp: 10, x: 0 };
    g.hit(m);
    assert(m.hp == 9, "method");
    const s = { hp: 10, x: 0 };
    Game.heal(s);
    assert(s.hp == 12, "static method");
    const d = { hp: 10, x: 0 };
    const f = (u: Unit) => { u.hp -= 4; };
    f(d);
    assert(d.hp == 6, "function value");

    // given to a callee that keeps it, as its last use: the kept object is the literal itself
    const squad = new Squad();
    const e = { hp: 5, x: 1 };
    hurt(e);
    squad.add(e);
    assert(squad.all[0].hp == -25, "kept");

    print("done.");
}
