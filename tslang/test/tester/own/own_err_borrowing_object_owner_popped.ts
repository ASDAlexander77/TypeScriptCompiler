// TSLANG 228: the owner of what a borrowing object borrows may not change while the object is used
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

function main() {
    const meshes: Mesh[] = [new Mesh(), new Mesh()];
    const b = new Builder(meshes[1]);
    meshes.pop();
    b.build();
    print(meshes.length);
}
