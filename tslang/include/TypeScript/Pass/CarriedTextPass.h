#ifndef CARRIED_TEXT_PASS__H
#define CARRIED_TEXT_PASS__H

#include "llvm/IR/PassManager.h"

namespace ts
{
    // `for (...) o.add("ab")` with `add(t) { this.name += t; }`, `for (...) o.name += i.toString()` (#2494), under the
    // collector: a text that is carried round a loop and has a piece joined to it in each pass. A joined text is a new
    // block with the old text copied to its start, so n appends copy n * n / 2 characters. The builder of #2488 sees
    // an append to a field where the function itself appends; these are appends only after the method is inlined and
    // the object's field is a value, which is here.
    //
    // The text is a phi of the loop, and nothing holds it but the phi: it is read, copied from, compared, and carried
    // on. Then the text of the pass before is no one's but the loop's, and the new one is made in its block: with room
    // left, the piece is written after it; with none, the block is made twice as large. The room is carried beside the
    // text, 0 for a text the loop did not make, which is copied as before.
    //
    // A text given to a call and not used after it (`r = f(r, x)`, where `f` is tested against the functions known and
    // called through the pointer otherwise, #2689) is one the call may keep: what the call gives has no room.
    //
    // A text that goes anywhere else inside the loop - stored, returned from inside - or is read again after its append,
    // is left as it is.
    class CarriedTextPass : public llvm::PassInfoMixin<CarriedTextPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // CARRIED_TEXT_PASS__H
