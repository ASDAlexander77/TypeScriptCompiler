// -mm=own: an optional function-typed interface field is not written through the interface.
// The other memory models write it (#2954, 00interface_functions_replaced.ts), and a field that is
// not optional is written under -mm=own too (00interface_function_field_write.ts).
//
interface MaybeFn { fn?: () => int; }
class O { fn?: () => int; }
function main() {
    const m: MaybeFn = new O();
    m.fn = () => 9;
}
