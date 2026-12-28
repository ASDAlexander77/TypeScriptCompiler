// A Map: the default library's generics, instantiated here, throw errors of their own.
const ages = new Map<string, number>();
ages.set("ann", 31);
ages.set("bob", 27);
ages.set("ann", 32);
for (const [name, age] of ages) {
    console.log(name, age);
}

console.log(ages.size, ages.has("bob"), ages.get("nobody"));
ages.delete("bob");
console.log(ages.size);
console.log("ALL DONE");
