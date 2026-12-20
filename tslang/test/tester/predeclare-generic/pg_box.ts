// Referenced by pg_user.ts: generated for real before the discovery pass when pg_user.ts declares
// pg_shapes.ts from its finished declarations. Holder's getters name Box<string> before twice() is
// declared, which a method of Box calls (#2006).
class Box<T> {
    items: T[] = [];
    get(at: int): T {
        return this.items[at];
    }
    set(at: int, value: T) {
        if (this.check(at) < 0) {
            return;
        }
        this.items[at] = value;
    }
    private check(at: int): number {
        return twice(at);
    }
}

declare class Holder {
    get first(): Box<string>;
    get second(): Box<string>;
}

function twice(x: int): number {
    return x * 2;
}
