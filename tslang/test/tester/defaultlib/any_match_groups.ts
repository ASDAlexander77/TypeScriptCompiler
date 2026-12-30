// The groups of a match held as an `any`: a dictionary the library made, whose keys a program knows (#2794)
const re = /(?<k>\w)=(\d+)/;
const m: any = re.exec("a=12");
console.log(m.groups.k, m[1], m[2], m.index, m.length);

const g = re.exec("b=3")!.groups!;
console.log(Object.isSealed(g), Object.isFrozen(g), Object.isExtensible(g));
const held: any = g;
console.log(held.k, Object.keys(held).join());

const c: any = "c=4".match(re);
console.log(c.groups.k, c.length);
console.log("done.");
