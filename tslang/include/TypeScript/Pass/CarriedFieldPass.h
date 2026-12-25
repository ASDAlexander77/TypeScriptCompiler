#ifndef CARRIED_FIELD_PASS__H
#define CARRIED_FIELD_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `for (...) h.v = h.v + 1` of a field that is an `any` (#2500): each pass reads the field's box and stores a new
    // one, so the box is never the loop's own and is made in every pass.
    //
    // The field is carried in a variable through the loop instead - read before it, stored where the loop is left - and
    // CarriedBoxPass, which runs next, then carries what the box holds and makes one box, at the end.
    //
    // LLVM's own promotion does not do it: the loop calls what may read the field (the helper for an `any` that is
    // not a number), and reads boxes, which it cannot tell from the field. So here a call that may read or write the
    // field has the field stored before it and read again after it - those are on the ways a number does not take -
    // and a read through the field's own value is known for what it is: the box of an `any` is a block of its own,
    // nobody writes it after it is made, and its tag points at a type's name.
    //
    // Only a field that holds an `any` (one of its values is read through the block a null `any` is read as), with a
    // store on every pass round the loop and no handler inside the loop.
    class CarriedFieldPass : public llvm::PassInfoMixin<CarriedFieldPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // CARRIED_FIELD_PASS__H
