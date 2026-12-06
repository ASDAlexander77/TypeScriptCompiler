import './export_class_field_types'

// The declarations of F.Track name Anchor, a class of the other module it does not export: the walk over a
// class's field types ended at a type met twice (`int[]`, then inside `int[][]`), so Anchor was left out of
// them and the import failed with "can't find type by name: Anchor".
function main() {
    const t = new F.Track();
    t.add(1.5);
    t.add(2.5);
    assert(t.sum() == 4 + 2 + 2, "fields of the other module's class");
    print("done.");
}
