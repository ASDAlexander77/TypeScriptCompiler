// #1339: a class this module does not export, whose object another module of the program gets and calls a method
// of through its vtable (unread_slots_main.ts). This module calls none of its methods: the slot must still stay.

import { Sprite } from "./unread_slots_binding";

// #1451: a subclass of another module's class, whose override a third module (unread_slots_main.ts) calls through
// the base's slot
export class Deep extends Sprite {
    used(): number {
        return this.id + 1000;
    }
}

class Hidden {
    n = 5;
    foo(): number {
        return this.n * 2;
    }
}

const kept: Hidden[] = [];

export function makeHidden() {
    const hidden = new Hidden();
    kept.push(hidden);
    return hidden;
}
