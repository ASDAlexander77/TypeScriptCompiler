// an object here keeps no property descriptors: Object.getOwnPropertyDescriptors is a clear error (TSLANG 233)
function main() {
    const o = { b: 2 };
    const d = Object.getOwnPropertyDescriptors(o);
    print(o.b);
}
