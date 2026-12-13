// #1316 follow-up (USER RULING 2026-12-13 "type from first use"): an untyped object literal with integer values is
// the same object - not a copy with a "Cloned object is used" warning - where it reaches a type with `number` fields
// through a function that returns it, an array of that type it is pushed into, a field of that type it is assigned
// to, or an alias. (Every model; under -mm=own each holder that keeps the object takes it as its last use.)
interface Unit { hp: number; x: number }

class Squad {
    lead: Unit | null = null;
}

function hurt(u: Unit): void { u.hp -= 30; }

function make() { return { hp: 100, x: 0 }; }

function returned() {
    const c = make();
    hurt(c);
    return c.hp;
}

function pushed() {
    const d = { hp: 100, x: 0 };
    const units: Unit[] = [];
    units.push(d);
    hurt(units[0]);
    return units[0].hp;
}

function assigned() {
    const e = { hp: 100, x: 0 };
    const s = new Squad();
    s.lead = e;
    const lead = s.lead;
    if (lead) hurt(lead);
    return lead ? lead.hp : 0;
}

function aliased() {
    const f = { hp: 100, x: 0 };
    const g = f;
    hurt(g);
    return g.hp;
}

function main() {
    assert(returned() == 70, "returned from a function");
    assert(pushed() == 70, "pushed into a Unit[]");
    assert(assigned() == 70, "assigned to a Unit field");
    assert(aliased() == 70, "passed through an alias");
    hurt(make());
    print("done.");
}
