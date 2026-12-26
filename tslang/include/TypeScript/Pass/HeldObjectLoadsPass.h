#ifndef HELD_OBJECT_LOADS_PASS__H
#define HELD_OBJECT_LOADS_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // A typed array read or written at an index that is not the loop's counter - `o[2 * i]`, a binary search's
    // `a[mid]`, a bin `h[(x * 4) | 0]` - keeps its window test, and behind the test the view's store, the store's
    // array and the array's data pointer were read again at each access: they sit in the test's block, where LICM
    // moves nothing that might not be reached (#2548). This pass reads them once in front of the loop.
    //
    // A read is moved where the loop writes nothing that may be it (no call, no store that may alias) and where
    // reading it early is safe: its object is a local or was read from before the loop on every way to it; or
    // every round comes to the read before it can leave the loop (#2556); or,
    // with `held`, the read is of a class instance's field, a Shared box's value or an array's header (its alias
    // tag says so, AliasTags.h). Under gc and rc a reference of those kinds is null or an object that is there,
    // whether or not the loop comes to read it - then the read goes through the reference, or through a block of
    // zeros where it is null. Not under own and none, where a reference may outlive its object.
    class HeldObjectLoadsPass : public llvm::PassInfoMixin<HeldObjectLoadsPass>
    {
        bool held;

      public:
        explicit HeldObjectLoadsPass(bool held) : held(held)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // HELD_OBJECT_LOADS_PASS__H
