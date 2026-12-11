// A C function taking or returning a record by value (CFunctionAbi) is called as the C ABI passes the
// record: a call through its value would pass it as tslang does, so it is an error, not a wrong call.
type Vec3 = [x: f32, y: f32, z: f32];
declare function rec_vec3(x: f32, y: f32, z: f32): Vec3;

function call(make: (x: f32, y: f32, z: f32) => Vec3) {
    return make(1, 2, 3);
}

function main() {
    print(call(rec_vec3).y);
    print("done.");
}
