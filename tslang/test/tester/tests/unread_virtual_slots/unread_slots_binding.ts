// #1339: a binding's classes, exported to the program that imports them (unread_slots_main.ts). The program calls
// some of their methods; unread-virtual-slots-exe.cmake checks the others are not in its executable (their
// MARKER_ strings with them) and that the ones it calls run.

export class Handle {
    id: number;
    constructor(id: number) {
        this.id = id;
    }

    // called through the vtable
    used(): number {
        return this.id + 1;
    }

    // called by nothing
    unusedA(): number {
        print("MARKER_UNREAD_SLOT_A");
        return this.id * 1000;
    }

    // called only as `super.helper()`, from a subclass in the program: its slot is read by nothing, but the
    // program calls the function itself
    helper(): number {
        return this.id * 2;
    }
}

export class Sprite extends Handle {
    used(): number {
        return this.id + 100;
    }

    // called by nothing
    unusedB(): number {
        print("MARKER_UNREAD_SLOT_B");
        return 0;
    }
}
