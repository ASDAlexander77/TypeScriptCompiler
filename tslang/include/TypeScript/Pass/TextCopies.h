#ifndef TEXT_COPIES__H
#define TEXT_COPIES__H

#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"

#include <optional>

namespace ts
{
    // the operands of a copy: to, from, how many bytes (an operand's index)
    struct TextCopy
    {
        unsigned to;
        unsigned from;
        unsigned count;
    };

    inline std::optional<TextCopy> textCopyOf(const llvm::CallBase *call)
    {
        if (llvm::isa<llvm::MemCpyInst>(call) || llvm::isa<llvm::MemMoveInst>(call))
        {
            return TextCopy{0, 1, 2};
        }

        auto *callee = call->getCalledFunction();
        if (!callee)
        {
            return std::nullopt;
        }

        // errno_t memcpy_s(void *dest, size_t destSize, const void *src, size_t count)
        if (callee->getName() == "memcpy_s" && call->arg_size() == 4)
        {
            return TextCopy{0, 2, 3};
        }

        // void *__memcpy_chk(void *dest, const void *src, size_t count, size_t destSize)
        if (callee->getName() == "__memcpy_chk" && call->arg_size() == 4)
        {
            return TextCopy{0, 1, 2};
        }

        return std::nullopt;
    }
}

#endif // TEXT_COPIES__H
