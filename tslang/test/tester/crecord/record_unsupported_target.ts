// A record passed by value to a C function on a target whose C ABI isn't done here (Windows on ARM): an
// error, not a wrong call.
type Vec3 = [x: f32, y: f32, z: f32];
declare function rec_vec3_weigh(v: Vec3): f32;

function main() {
    const v: Vec3 = [1, 2, 3];
    print(rec_vec3_weigh(v));
    print("done.");
}
