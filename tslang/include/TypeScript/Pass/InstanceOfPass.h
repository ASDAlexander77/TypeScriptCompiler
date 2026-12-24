#ifndef INSTANCE_OF_PASS__H
#define INSTANCE_OF_PASS__H

#include "llvm/IR/PassManager.h"

namespace llvm
{
class CallBase;
class GlobalVariable;
}

namespace ts
{
    // `s instanceof Sq` of an object: a call through the object's class table of `.instanceOf`, which compares names.
    // The class whose name is asked about, by the name's global; null for another call.
    llvm::GlobalVariable *instanceOfClassName(const llvm::CallBase &call);

    // Asked in place first (#2449): the classes of this module that are a Sq, and those related to it that are not, are
    // told by their tables' addresses. The call is left for a class of another module.
    class InstanceOfPass : public llvm::PassInfoMixin<InstanceOfPass>
    {
      public:
        llvm::PreservedAnalyses run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);
    };
}

#endif // INSTANCE_OF_PASS__H
