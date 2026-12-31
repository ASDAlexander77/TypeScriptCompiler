import { add, getHidden, total, count, Box, sum, viaCall, table, place, put, scale, halfOf } from "./export_number_storage";

add(0.5);
add(1.25);
assert(total == 1.75 && count == 2 && getHidden() == 1.75, "variables");
const b = new Box();
b.setW(1.5);
assert(b.w == 1.5 && b.h == 2 && b.n == 0 && b.tag == 7 && b.area() == 3 && b.cells[1] == 1.5, "a class's fields");
assert(sum([{ v: 0.5 }, { v: 2 }]) == 2.5 && viaCall(g => { g(0.5); g(1.5); }) == 2, "locals");
put(1, 0.25);
assert(table[0] == 0 && table[1] == 0.25 && place.x == 0.25 && place.y == 1, "a list and an object");
table[0] = 0.75;
assert(table[0] == 0.75, "written here");
assert(scale(3) == 6 && scale(3, 0.5) == 0 && halfOf(3) == 0, "a parameter's default is an int");
print("done.");
