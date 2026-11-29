// TSLANG 228: a function that stores a borrowing object made of its parameter keeps the parameter, so its caller
// cannot give it a borrow
class Mesh {
    faces: number[] = [];
}

class Builder {
    private mesh: Mesh;
    constructor(mesh: Mesh) {
        this.mesh = mesh;
    }

    build() {
        this.mesh.faces.push(1);
    }
}

const keep: Builder[] = [];

function remember(m: Mesh) {
    keep.push(new Builder(m));
}

function main() {
    const meshes: Mesh[] = [new Mesh()];
    remember(meshes[0]);
    print(keep.length);
}
