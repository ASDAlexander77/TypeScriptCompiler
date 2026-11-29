// TSLANG 228: a borrowing object stored where it may outlive the borrow's owner stays an error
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

function main() {
    const meshes: Mesh[] = [new Mesh()];
    keep.push(new Builder(meshes[0]));
    print(keep.length);
}
