// TSLANG 228: a class whose method writes the field the constructor stores the borrow in is no borrowing object (the
// write would free what the field borrows)
class Mesh {
    faces: number[] = [];
}

class Builder {
    private mesh: Mesh;
    constructor(mesh: Mesh) {
        this.mesh = mesh;
    }

    reset() {
        this.mesh = new Mesh();
    }
}

function main() {
    const meshes: Mesh[] = [new Mesh()];
    new Builder(meshes[0]).reset();
    print(meshes.length);
}
