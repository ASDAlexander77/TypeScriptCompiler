// A library's print() comes out where it ran, between the program's lines, as an executable and under the
// JIT (#1997) - see library-print-order.cmake
import './library_print_order_lib'

function main() {
    print("before");
    const r = twice(21);
    print("got", r);
    print("done.");
}
