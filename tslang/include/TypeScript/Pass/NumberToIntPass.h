#ifndef NUMBER_TO_INT_PASS__H
#define NUMBER_TO_INT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `x | 0`, `s ^= a[i]`, `ints[i] = numbers[i] * 16`, `t[Math.floor(x)]` (#2530): a `number` made a 32-bit
    // integer goes through 64 bits - `fptosi double to i64`, cut to 32, and another value for what is 2^63 or more or no number -
    // since a number of 2^31 or more wraps round, as in JavaScript. No x86 before AVX-512 converts doubles to 64-bit
    // integers in a vector, so a loop with one in it is not vectorized, or converts its elements one at a time.
    //
    // Nearly every number so converted is inside 32 bits, and those have a vector instruction. Before the vectorizer,
    // the conversions in innermost loops are written as calls of a function the vectorizer is told the vector forms
    // of (the pass with no `expand`); after it, the calls are written out again (`expand`): one left alone as it was,
    // one of a vector as the 32-bit conversion of all its elements, and - when one of them is not inside 32 bits, told
    // by one test of the whole vector - each element as before.
    // `Math.floor`, `Math.ceil` and `Math.trunc` of the number first are part of the call: a vector of them is the
    // conversion and a step down or up, with no call of floor() where the processor has no instruction for it.
    class NumberToIntPass : public llvm::PassInfoMixin<NumberToIntPass>
    {
        bool expand;

      public:
        explicit NumberToIntPass(bool expand = false) : expand(expand)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };

    // A number of 2^63 or more made a 32-bit integer (#2532) wraps round as every other does: `1e20 | 0` is
    // 1661992960. `fptosi` has no value for it, so the conversion chooses, by the test of the number's size, a call
    // of `__ts_number_wrap_to_int32` instead - the low 32 bits of the whole number, worked out of the double's own
    // bits; 0 for an infinity and a NaN. The call stays one through the optimizer, so the conversion is one shape for
    // the passes that read it. This pass, the last one at every level, writes the call out: in a block of its own
    // that only a number that large enters where the call is one side of the choice, in place otherwise.
    class NumberWrapPass : public llvm::PassInfoMixin<NumberWrapPass>
    {
      public:
        static constexpr const char *Name = "__ts_number_wrap_to_int32";

        // what the optimizer may know of the call: it reads its argument and nothing else
        static void declare(llvm::Module &module);

        // the calls of a function written out; of a whole module, for one that leaves before the pass runs (a GPU's)
        static bool writeOut(llvm::Function &F);
        static void writeOut(llvm::Module &module);

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);

        static bool isRequired()
        {
            return true;
        }
    };

    // Math.trunc, Math.floor and Math.ceil whose result stays a number are llvm.trunc/floor/ceil, and for a vector of
    // them a target with no instruction - x86-64 before SSE4.1, the default - calls the C library for each element
    // (#2547: up to 3 times Node's time). After the optimizer each vector one is written as what such a target has:
    // where every element is inside an int32 (one test for the vector), the conversion to integers and back, with
    // the number's sign for a zero, and for floor and ceil a step where that is on the wrong side; the call
    // otherwise. A single number is left to the backend, whose own form is as fast.
    class RoundingPass : public llvm::PassInfoMixin<RoundingPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // NUMBER_TO_INT_PASS__H
