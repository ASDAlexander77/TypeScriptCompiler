import { len, w, getV, getN, total, r1, r2, joined, isBig } from './export_code_order';

assert(len == 3, "a list pushed to");
assert(w == 7 && getV() == 7, "a field assigned");
assert(getN() == 5, "an object's field assigned");
assert(total == 6, "a loop");
assert(r1 == 1 && r2 == 3 && joined == 3, "calls");
assert(isBig, "a condition");

print("done.");
