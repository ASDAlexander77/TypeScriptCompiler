// GitHub #1198 (tsc's genericFunctionsAndConditionalInference.ts, contextualParamTypeVsNestedReturnTypeInference1.ts):
// - a generic method of an interface whose type parameter is the whole type through an alias (`Result<F, I>` of
//   `type Result<F, A> = Targets<A>[F]`, F known) was left out of the interface, without a word in a generic one.
// (An array or a tuple satisfying `Array<X>`, the library's class, needs the default library: not here.)
interface Targets<A> {
    left: A;
    right: A;
}

type Target = keyof Targets<any>;
type Result<F extends Target, A> = Targets<A>[F];
type Same<L> = L;

interface Ops<F extends Target> {
    lr<I>(a: Result<F, I>): Result<F, I>;
    same<I>(a: Same<I>): Same<I>;
}

class LeftOps implements Ops<"left"> {
    lr<I>(a: I): I {
        return a;
    }

    same<I>(a: I): I {
        return a;
    }
}

function main() {
    const left: Ops<"left"> = new LeftOps();
    const n = left.lr(5);
    assert(n + 1 == 6, "lr through Result<F, I>");
    const s = left.same("s");
    assert(s == "s", "same through Same<I>");


    print("done.");
}
