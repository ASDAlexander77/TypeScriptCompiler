#ifndef CARRIED_BOX_PASS__H
#define CARRIED_BOX_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `function add(x: any) { for (...) x = x + 1; return <number>x; }` (#2489): the box of an `any` made in each pass
    // of a loop and read in the next, through the variable that carries it. The variable is a phi of the boxes and of
    // what it held before the loop - a parameter's box, a field's - which keeps each box in memory.
    //
    // What a box is made of is carried instead: its tag, its data, and whether it is one of the loop's own. A read
    // through the variable takes the carried value where the box is the loop's own and reads the memory of any other, as
    // before. Where the variable itself goes somewhere - passed on, returned, stored - the box is made there, from what
    // is carried. A box that nothing but the variable holds is then not made at all.
    //
    // Boxes nobody frees and nobody writes after they are made: an `any`'s under the collector, and with no memory
    // management.
    //
    // A counted box (`counted`, -mm=rc, #2500) has its count as uses too: each reference taken through the variable
    // and given back, and the last one given up, which frees it. Where only the variable holds the box and there is
    // nothing in it to release - a number's, a boolean's - all of those are done to a block that is never freed
    // instead, which they leave as it is, and the box is not made. Lent to a helper that reads it and keeps no
    // pointer to it (the number of an `any`, `+` of two), it is a box on the stack for as long as the call. One that
    // goes anywhere else - returned, stored, passed on - is left as it is.
    //
    // An owned box (`owned`, -mm=own, #2502) is the same with its owner's mark in place of a count: giving it up
    // frees it, which is done to the block that is never freed instead.
    class CarriedBoxPass : public llvm::PassInfoMixin<CarriedBoxPass>
    {
        bool counted;
        bool owned;

      public:
        explicit CarriedBoxPass(bool counted = false, bool owned = false) : counted(counted), owned(owned)
        {
        }

        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // CARRIED_BOX_PASS__H
