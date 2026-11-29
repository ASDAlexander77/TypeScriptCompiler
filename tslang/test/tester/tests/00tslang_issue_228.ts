// TSLANG 228 (USER RULING 11-29): under -mm=own an object made here and kept nowhere may hold a value it does not own,
// stored by its constructor in a field nothing else writes or takes - a borrowing object. `new Builder(meshes[1])
// .build()` was "a value that borrows 'meshes[]' cannot be stored, returned or captured". The object's end leaves the
// field to its owner, so nothing is counted, and the owner may not change while the object is used
// (own_err_borrowing_object_*). The same program under gc, rc and none.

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

// a field it owns beside the one it borrows
class TaggedBuilder {
    private mesh: Mesh;
    private tag: string;
    constructor(mesh: Mesh, i: number) {
        this.mesh = mesh;
        this.tag = "t" + i;
    }

    build() {
        this.mesh.faces.push(2);
    }
}

class Thrower {
    private mesh: Mesh;
    constructor(mesh: Mesh) {
        this.mesh = mesh;
    }

    build(fail: boolean) {
        this.mesh.faces.push(3);
        if (fail) {
            throw "boom";
        }
    }
}

class Holder {
    m: Mesh = new Mesh();
}

function fill(mesh: Mesh) {
    mesh.faces.push(2);
}

function main() {
    const meshes: Mesh[] = [];
    meshes.push(new Mesh());
    meshes.push(new Mesh());

    // the issue's program: a temporary, and a local
    fill(meshes[0]);
    new Builder(meshes[1]).build();
    assert(meshes[0].faces.length == 1 && meshes[1].faces.length == 1, "a temporary borrowing object");
    const b = new Builder(meshes[1]);
    b.build();
    b.build();
    assert(b.count() == 3 && meshes[1].faces.length == 3, "a local borrowing object");

    // in a loop: each round's object leaves the mesh to the array
    for (let i = 0; i < 10; i++) {
        new Builder(meshes[i % 2]).build();
        new TaggedBuilder(meshes[(i + 1) % 2], i).build();
    }
    assert(meshes[0].faces.length == 11 && meshes[1].faces.length == 13, "borrowing objects in a loop");

    // a field of another object as the owner
    const h = new Holder();
    new Builder(h.m).build();
    assert(h.m.faces.length == 1, "a field as the owner");

    // the owner changes after the object's last use
    const last = new Builder(meshes[1]);
    last.build();
    meshes.pop();
    assert(meshes.length == 1, "the owner changed after the last use");

    // an object it owns is still its own
    const owned = new Builder(new Mesh());
    owned.build();
    assert(owned.count() == 1, "an owned mesh");

    // thrown out of a method: the object's end on the way out leaves the mesh too
    let caught = 0;
    for (let i = 0; i < 4; i++) {
        try {
            new Thrower(meshes[0]).build(i % 2 == 1);
        } catch (e) {
            caught++;
        }
    }
    assert(caught == 2 && meshes[0].faces.length == 15 && meshes[0].name == "m1", "thrown out of a borrowing object's method");

    print("done.");
}
