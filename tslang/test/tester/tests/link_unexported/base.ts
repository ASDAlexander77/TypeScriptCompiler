// GitHub #2628: what another module uses of this one, though it has no `export` (link-unexported.cmake).
class Hidden {                        // not exported: B's base
    public h = 1;
    hid(): number { return 10 + this.h; }
    protected prot(): number { return 20; }
    private priv(): number { return 30; }
    usePriv(): number { return this.priv(); }
    static st(): number { return 40; }
    get acc(): number { return 50; }
    private get pacc(): number { return 60; }
    usePacc(): number { return this.pacc; }
}
export class B extends Hidden {
    private own(): number { return 70; }
    useOwn(): number { return this.own(); }
    private static ps(): number { return 80; }
    static useps(): number { return B.ps(); }
    #hash(): number { return 90; }
    useHash(): number { return this.#hash(); }
}
class Impl { private secret(): number { return 5; } show(): number { return this.secret(); } }
export function make(): Impl { return new Impl(); }
export abstract class Abs { abstract a(): number; private z(): number { return 7; } both(): number { return this.a() + this.z(); } }
@final export class Fin { private f(): number { return 8; } g(): number { return this.f(); } }
export class Gen<T> { constructor(public v: T) {} private pg(): T { return this.v; } get(): T { return this.pg(); } }
function helper(): number { return 9; }
export class NumGen extends Gen<number> { private q(): number { return helper(); } useQ(): number { return this.q() + this.get(); } }
export interface Shape { area(): number; }
export function mk(): Shape { return new Sq(); }
class Sq implements Shape { area(): number { return this.w(); } private w(): number { return 16; } }
