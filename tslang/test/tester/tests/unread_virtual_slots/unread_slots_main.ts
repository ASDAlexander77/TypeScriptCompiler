// #1339: a program built with --emit=exe from its modules is the whole program, and a method no call of any of
// them names leaves its class's vtable - and the executable. unread-virtual-slots-exe.cmake builds it.
import { Handle, Sprite, Body } from "./unread_slots_binding";
import { makeHidden, Deep } from "./unread_slots_hidden";

class Mine extends Handle {
    twiceViaSuper(): number {
        return super.helper();
    }
}

// kept in arrays: the vtables stay
const handles: Handle[] = [];
const mine: Mine[] = [];
const bodies: Body[] = [];

function main() {
    handles.push(new Handle(1));
    handles.push(new Sprite(2));
    handles.push(new Deep(3));
    assert(handles[0].used() == 2, "a method of another module's class through its vtable");
    assert(handles[1].used() == 102, "an override in another module's subclass, through the base's slot");
    assert(handles[2].used() == 1003, "an override in a third module's subclass, through the base's slot");

    // Body.used: a method of Handle's name, of a class that does not extend it (#1451)
    bodies.push(new Body(4));
    assert(bodies[0].mass() == 40);

    mine.push(new Mine(21));
    assert(mine[0].twiceViaSuper() == 42, "a base method only called as super.helper()");

    assert(makeHidden().foo() == 10, "a method of a class its module does not export");

    print("done.");
}
