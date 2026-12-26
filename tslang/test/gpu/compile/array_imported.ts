// A GpuArray made here, the kernel that takes it launched in an imported file (#2535): this file launches none
// and was refused. It prints 2 4 6 on a GPU.
import { run } from "./array_imported_lib";

function main() {
    const a: f32[] = [1, 2, 3];
    const y = gpuArray(a);
    run(y, 3);
    gpuRead(y, a);
    print(a[0], a[1], a[2]);
}
