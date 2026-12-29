// The remainder of two integers by zero is NaN, as in JavaScript: it ended the program (#2698). An integer still where one
// is wanted, and of the least value by -1.
function isNaNValue(x: number) { return x !== x; }

let one = 1, zero = 0, nine = 9, four = 4, minusOne = -1;
assert(isNaNValue(one % zero));
assert(isNaNValue(9 % zero));
assert(isNaNValue(one % 0));
assert(nine % four == 1 && -nine % four == -1 && nine % -four == 1);
assert(!(one % zero > 0) && !(one % zero == 0));
assert(`${one % zero}` == "NaN" && `${nine % four}` == "1");
const kept = one % zero;
assert(isNaNValue(kept));

// the least value of an int by -1 was the same fault
let least = -2147483648;
assert(least % minusOne == 0);
assert(five() % minusOne == 0);
function five() { return 5; }

// an integer is wanted: NaN is 0 there, as `NaN | 0` is
assert(((one % zero) | 0) == 0 && ((nine % four) << 2) == 4);
const xs = [10, 20, 30];
assert(xs[nine % four] == 20);
let whole: int = nine % four;
assert(whole == 1);
whole = nine % zero;
assert(whole == 0);

// each width, with and without a sign
const bytes: u8[] = [0, 0, 0];
bytes[0] = 200;
bytes[1] = 7;
assert(bytes[0] % bytes[1] == 4 && isNaNValue(bytes[0] % bytes[2]));
let u: u32 = 4000000000, v: u32 = 7, none: u32 = 0;
assert(u % v == 3 && isNaNValue(u % none));
assert(u % four == 0 && isNaNValue(u % zero));

// 64-bit integers stay integers, 0 by zero
let big: s64 = 9007199254740993, bigZero: s64 = 0, bigThree: s64 = 10;
assert(big % bigThree == 3);
assert(big % bigZero == 0);

// in a loop, whose first turn divides by zero
let divisors = 0;
for (let i = 0; i < 7; i++) if (6 % i === 0) divisors++;
assert(divisors == 4);

function gcd(a: int, b: int) { while (b) { const t = b; b = a % b; a = t; } return a; }
assert(gcd(48, 36) == 12);

print("done.");
