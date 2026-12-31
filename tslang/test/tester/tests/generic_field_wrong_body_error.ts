// what is wrong in the body of a generic class that only a field names (#2837)
class Box<T> {
    f() { return nope; }
}
class Uses { h: Box<u8> | null = null; }
print(1);
