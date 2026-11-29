// TSLANG 228: a borrowing object returned outlives the borrow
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

function make(meshes: Mesh[]): Builder {
    return new Builder(meshes[0]);
}

function main() {
    const meshes: Mesh[] = [new Mesh()];
    make(meshes).build();
    print(1);
}
