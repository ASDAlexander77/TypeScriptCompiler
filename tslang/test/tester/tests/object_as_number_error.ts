// An object literal or an array given to a number is an error: the number was the object's address (#2242)
const o = { a: 1 };
const y: number = o;
print(y);
