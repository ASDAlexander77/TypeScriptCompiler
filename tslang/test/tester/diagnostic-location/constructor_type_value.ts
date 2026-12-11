// A class given for a constructor type of an interface is a function that makes one (#1195); it was an error here
// (`new () => A` with `A` a class is the class value `typeof A`, and takes `A` or a subclass).
interface I { }
class A implements I { }
declare function make(c: new () => I): I;
make(A);
