#ifndef CONSTRUCTOR_FIELDS_PASS__H
#define CONSTRUCTOR_FIELDS_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // What a constructor that was not inlined leaves in the object's fields, told to the code that called it
    // (#2557). Under rc the constructor of a typed array is too long for the inliner (its array is grown and
    // released in it, a RangeError is thrown), so after `new Int32Array(32)` the function did not know that the
    // view starts at element 0 and has 32: each access in its loops tested against a count it had read and added
    // a first element it had read.
    //
    // For a constructor that, on every way to its return, has stored a constant or one of its own arguments into
    // a field of `this` with nothing after that may write the field, the pass stores the same value again right
    // after each call of it that is given an object just made (one nothing else has the address of): the store
    // changes nothing, and what the caller reads from the field afterwards is that value.
    class ConstructorFieldsPass : public llvm::PassInfoMixin<ConstructorFieldsPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM);
    };
}

#endif // CONSTRUCTOR_FIELDS_PASS__H
