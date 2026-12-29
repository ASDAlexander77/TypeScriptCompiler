#ifndef TSLANG_LLVMDIAGNOSTICS_H_
#define TSLANG_LLVMDIAGNOSTICS_H_

#include "heldmessages.h"

#include "llvm/ADT/StringSet.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

// Records that there was an error: LLVMContext without a handler prints one and goes on, and the compile succeeded
// (#2633). Prints as it does, to the module's messages. An assembler's message comes here too. To be set on the
// module's own context, before the module is made: what compiles it returns an object all the same.
struct LLCDiagnosticHandler : public llvm::DiagnosticHandler {
  bool *HasError;
  llvm::raw_ostream &Messages;
  // an instruction the optimizer copied (its function inlined) has its error once for each copy, the same text
  llvm::StringSet<> Said;
  LLCDiagnosticHandler(bool *HasErrorPtr, llvm::raw_ostream &MessageStream)
      : HasError(HasErrorPtr), Messages(MessageStream) {}
  bool handleDiagnostics(const llvm::DiagnosticInfo &DI) override {
    if (auto *Remark = llvm::dyn_cast<llvm::DiagnosticInfoOptimizationBase>(&DI))
      // (a noisy one only with hotness information to sort them, as LLVMContext has it)
      if (!Remark->isEnabled() || (Remark->isVerbose() && !Remark->getHotness()))
        return true;

    // held, then printed at once: the JIT cache compiles modules at the same time, each writing to stderr (on a colour
    // terminal in some parts, which two of them could still mix)
    HeldMessages Message;
    llvm::DiagnosticPrinterRawOStream DP(Message);
    Message << llvm::LLVMContext::getDiagnosticMessagePrefix(DI.getSeverity()) << ": ";
    DI.print(DP);
    Message << "\n";

    if (DI.getSeverity() == llvm::DS_Error)
    {
      *HasError = true;
      if (!Said.insert(Message.held()).second)
        return true;
    }

    Message.printTo(Messages);
    return true;
  }
};

#endif // TSLANG_LLVMDIAGNOSTICS_H_
