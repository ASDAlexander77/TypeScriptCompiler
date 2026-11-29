// TSLANG 228, the parameter case: a function giving its parameter to a borrowing object's constructor
// (`function f(m: Mesh) { new Builder(m).build(); }`) only borrows it under -mm=own - the object made there stays
// there - so `f(meshes[0])` is no move ("a value that borrows 'meshes[]' cannot be stored, returned or captured"
// before), and an owned mesh given to it stays its caller's. The same program under gc, rc and none.

class Mesh {
    faces: number[] = [];
    name: string = "m" + 1;
}

class Builder {
    private mesh: Mesh;
    constructor(mesh: Mesh) {
        this.mesh = mesh;
    }

    build() {
        this.mesh.faces.push(1);
    }

    count(): number {
        return this.mesh.faces.length;
    }
}

function build(m: Mesh) {
    new Builder(m).build();
}

function buildTwice(m: Mesh): number {
    const b = new Builder(m);
    b.build();
    b.build();
    return b.count();
}

function buildAt(ms: Mesh[], i: number) {
    new Builder(ms[i]).build();
}

function main() {
    const meshes: Mesh[] = [new Mesh(), new Mesh()];
    build(meshes[0]);
    build(meshes[0]);
    assert(meshes[0].faces.length == 2, "a parameter given to a borrowing object");
    assert(buildTwice(meshes[1]) == 2, "a local borrowing object of a parameter");
    buildAt(meshes, 0);
    assert(meshes[0].faces.length == 3, "an element read out of a parameter");

    // the caller's own mesh, lent twice and still its own
    const own = new Mesh();
    build(own);
    build(own);
    assert(own.faces.length == 2 && own.name == "m1", "an owned mesh lent");

    for (let i = 0; i < 10; i++) {
        build(meshes[i % 2]);
    }

    assert(meshes[0].faces.length == 8 && meshes[1].faces.length == 7, "in a loop");
    print("done.");
}
