// An object made here that borrows what its constructor is given (`new Builder(meshes[1]).build()`, TSLANG 228), whose
// methods write a field - another object's, or one of its own that borrows nothing (#2412). Under -mm=own it was refused
// as soon as any field of the object was written: only a write of the field that borrows would free what it borrows.
class Mesh {
    faces: int[] = [];
}

class Builder {
    private mesh: Mesh;
    constructor(mesh: Mesh) {
        this.mesh = mesh;
    }
    build() {
        this.split();
    }
    private split() {
        const faces: int[] = [];
        for (const i of this.mesh.faces) {
            faces.push(i);
            faces.push(i);
        }
        this.mesh.faces = faces;
    }
}

class Keyed {
    private mesh: Mesh;
    private keys: int[] = [];
    private spare: Mesh = new Mesh();
    private count = 0;
    constructor(mesh: Mesh) {
        this.mesh = mesh;
    }
    build() {
        this.keys = [4, 5, 6];
        this.spare = new Mesh();
        this.spare.faces.push(1);
        this.count++;
        this.mesh.faces.push(this.keys.length);
        return this.keys.length + this.count + this.spare.faces.length;
    }
    // what it runs is not known
    buildWith(done: (n: int) => void) {
        this.keys = [7];
        done(this.keys.length);
        run(done, 2);
    }
}

class Replacer {
    private mesh: Mesh;
    constructor(mesh: Mesh) {
        this.mesh = mesh;
    }
    replace(old: int[]) {
        this.mesh.faces = [9, 9, 9];
        churn();
        return old[0];
    }
}

function churn() {
    const blocks: int[][] = [];
    for (let i = 0; i < 50; i++) {
        blocks.push([77, 78, 79]);
    }
    return blocks.length;
}

function run(f: (n: int) => void, n: int) {
    f(n);
}

function main() {
    const meshes: Mesh[] = [];
    for (let i = 0; i < 2; i++) {
        meshes.push(new Mesh());
    }

    meshes[1].faces.push(7);
    new Builder(meshes[1]).build();
    assert(meshes[1].faces.length == 2 && meshes[1].faces[1] == 7);

    const b = new Builder(meshes[1]);
    b.build();
    b.build();
    assert(meshes[1].faces.length == 8 && meshes[1].faces[7] == 7);

    for (let i = 0; i < 3; i++) {
        assert(new Keyed(meshes[0]).build() == 5);
    }
    assert(meshes[0].faces.length == 3 && meshes[0].faces[2] == 3);

    let total = 0;
    const k = new Keyed(meshes[0]);
    k.buildWith(n => { total += n; });
    k.build();
    assert(total == 3 && meshes[0].faces.length == 4);

    // an array read before a method replaces it lives on: the object does not own what its method reaches through the mesh
    const old = meshes[1].faces;
    new Builder(meshes[1]).build();
    churn();
    assert(old.length == 8 && old[0] == 7 && meshes[1].faces.length == 16);
    assert(new Replacer(meshes[1]).replace(meshes[1].faces) == 7 && meshes[1].faces[0] == 9);
    for (const m of meshes) {
        const faces = m.faces;
        const first = faces[0];
        new Replacer(m).replace(faces);
        churn();
        assert(faces[0] == first && m.faces.length == 3);
    }
    print("done.");
}
