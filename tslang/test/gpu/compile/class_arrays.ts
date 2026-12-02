// a class object whose fields are arrays (`verts: number[]`): its table entry has their offsets (16 and 24, after the
// vtable's pointer and scale) with their elements' sizes in the top 16 bits (8 << 16 and 4 << 16), for the runtime
// to copy them to the GPU with the object; a base class's array is the subclass's; an array of class objects
// (`bodies: Derived[]`, at 8) has 0xffff for its element's size (-65528 as an i32)
class Mesh {
    scale: number = 2;
    verts: number[] = [];
    ids: int[] = [];
}

class Base {
    values: number[] = [];
}

class Derived extends Base {
    offset: number = 1;
}

class World {
    bodies: Derived[] = [];
}

@kernel
function k(i: int, m: Mesh, d: Derived, w: World) {
    m.verts[i] = m.verts[i] * m.scale + m.ids[i];
    d.values[i] = d.values[i] + d.offset + w.bodies[i].offset;
}

function main() {
    const m = new Mesh();
    m.verts.push(1);
    m.ids.push(1);
    const d = new Derived();
    d.values.push(1);
    const w = new World();
    w.bodies.push(d);
    gpuLaunch(k, 1, m, d, w);
}
