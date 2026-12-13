// -mm=own --own-fallback=count: an exported module global's value given to the constructor of an object that leaves the
// function (raytrace's `new Sphere(.., Surfaces.shiny)` in a returned scene), the global then given a new value: the
// constructor is given a count of its own, as under rc, and the object outlives the global's value. Looped.
class C { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 300; k++) this.a.push(k); } }
class Sphere { constructor(public r: number, public surface: C) {} }
class Scene { things: Sphere[] = []; }
module Surfaces {
    export let shiny = new C(1);
    export let matte = new C(2);
}
function scene(i: number): Scene {
    const s = new Scene();
    s.things = [new Sphere(1, Surfaces.shiny), new Sphere(2, Surfaces.matte), new Sphere(3, Surfaces.shiny)];
    return s;
}
function single(): Sphere { return new Sphere(4, Surfaces.matte); }
function main() {
    let t = 0;
    for (let i = 0; i < 10000; i++) {
        const s = scene(i);
        const o = single();
        Surfaces.shiny = new C(i);
        if (i % 3 == 0) Surfaces.matte = new C(i + 1);
        t += s.things[0].surface.x + s.things[2].surface.x + o.surface.x + s.things.length;
    }
    print(t);
}
