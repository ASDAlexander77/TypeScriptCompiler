// What a generic declared elsewhere is given is read where it is written: `Box<L>` of a script's Box in this module, or
// in a namespace, names the L there (#1577). And what a module imports of a script, or takes out of a module by
// destructuring.

// (the reference compiles the script in: its object is not linked too)
/// <reference path="import_module_type_args_script.ts" />
import { Shape as Form, sides as count } from './import_module_type_args_script'
import * as lib from './import_module_type_args_lib'
import tag from './import_module_type_args_lib'

class L {
    v = 7;
}

interface P {
    w: number;
}

type Pair<A, B> = { a: A, b: B };

namespace Inner {
    class Own {
        n = 3;
    }

    interface Q {
        w: number;
        z: string;
    }

    type Key<T> = T;

    export function run() {
        const b: Box<Own> = new Box<Own>(new Own());
        assert(b.x.n == 3);
        const p: Pair<Q, Key<Own>> = { a: { w: 1, z: "z" }, b: new Own() };
        assert(p.a.z == "z" && p.b.n == 3);
        assert(wrap<Own>(new Own()).x.n == 3);
    }
}

// an interface of the name is a type alone: the value is the module's
interface tag {
}

const { Base, two, three: third } = lib;
const { Base: Again } = lib;

class Derived extends Base {
    more() {
        return this.b() + 1;
    }
}

export function run() {
    const b: Box<L> = new Box<L>(new L());
    assert(b.x.v == 7);
    assert(wrap<L>(new L()).x.v == 7);
    const h: Holder<P> = { held: { w: 4 } };
    assert(h.held.w == 4);

    const f = new Form();
    assert(f.n == 4 && count() == 4);

    assert(tag == 12);
    assert(new Derived().more() == 6 && new Again().b() == 5);
    assert(two == 2 && third() == 3);
}

function main() {
    run();
    Inner.run();
    print("done.");
}
