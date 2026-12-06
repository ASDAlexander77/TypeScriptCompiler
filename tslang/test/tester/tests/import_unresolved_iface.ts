// The library's declarations declare `Hidden`, the type of a field of the `A` it exports, though it
// does not export `Hidden` itself: the import used to fail with "can't find type by name: Hidden".
import './export_unresolved_iface'

function main() {
    const a = mkA(2);
    assert(a.h.k == 3 && a.n == 2, "a field of a type the library does not export");
    print("done.");
}
