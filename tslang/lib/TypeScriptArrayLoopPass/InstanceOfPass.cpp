#include "TypeScript/Pass/InstanceOfPass.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

namespace
{

constexpr StringLiteral NAME_SUFFIX("..rtti");
constexpr StringLiteral TABLE_SUFFIX("..vtbl");
constexpr StringLiteral INSTANCE_OF_SUFFIX("..instanceOf");
// more tables to compare than this are slower than the call
constexpr unsigned MAX_TABLES = 6;

// the table the called function was read from, the first of it
Value *tableOf(const CallBase &call)
{
    auto *function = call.getCalledOperand();
    if (auto *part = dyn_cast<ExtractValueInst>(function))
    {
        function = FindInsertedValue(part->getAggregateOperand(), part->getIndices());
    }

    auto *read = dyn_cast_or_null<LoadInst>(function);
    if (!read)
    {
        return nullptr;
    }

    auto *table = read->getPointerOperand();
    if (auto *place = dyn_cast<GEPOperator>(table); place && place->hasAllZeroIndices())
    {
        table = place->getPointerOperand();
    }

    return isa<LoadInst>(table) ? table : nullptr;
}

// whether all that `table`'s `.instanceOf` asks is known here: it is this module's, and so are those of the classes it extends
bool isKnown(const GlobalVariable &table)
{
    auto *fields = table.hasInitializer() ? dyn_cast<ConstantStruct>(table.getInitializer()) : nullptr;
    auto *function = fields && fields->getNumOperands() ? dyn_cast<Function>(fields->getOperand(0)) : nullptr;
    if (!function || !function->getName().ends_with(INSTANCE_OF_SUFFIX))
    {
        return false;
    }

    SmallVector<const Function *, 4> asked{function};
    SmallPtrSet<const Function *, 4> seen;
    while (!asked.empty())
    {
        auto *next = asked.pop_back_val();
        if (!seen.insert(next).second)
        {
            continue;
        }

        if (next->isDeclaration())
        {
            return false;
        }

        for (auto &instruction : instructions(*next))
        {
            if (auto *call = dyn_cast<CallBase>(&instruction))
            {
                auto *callee = call->getCalledFunction();
                if (!callee)
                {
                    return false;
                }

                if (callee->getName().ends_with(INSTANCE_OF_SUFFIX))
                {
                    asked.push_back(callee);
                }
            }
        }
    }

    return true;
}

// a class's table holds the name of each class it is
SmallVector<const GlobalVariable *, 4> namesIn(const GlobalVariable &table)
{
    SmallVector<const GlobalVariable *, 4> names;
    if (auto *fields = table.hasInitializer() ? dyn_cast<ConstantStruct>(table.getInitializer()) : nullptr)
    {
        for (auto &field : fields->operands())
        {
            if (auto *name = dyn_cast<GlobalVariable>(field); name && name->getName().ends_with(NAME_SUFFIX))
            {
                names.push_back(name);
            }
        }
    }

    return names;
}

} // namespace

GlobalVariable *ts::instanceOfClassName(const CallBase &call)
{
    if (call.getCalledFunction() || call.isInlineAsm() || call.arg_size() != 2 || !call.getType()->isIntegerTy(1)
        || !call.getArgOperand(0)->getType()->isPointerTy())
    {
        return nullptr;
    }

    auto *read = dyn_cast<LoadInst>(call.getArgOperand(1));
    auto *name = read ? dyn_cast<GlobalVariable>(read->getPointerOperand()) : nullptr;
    return name && name->getName().ends_with(NAME_SUFFIX) && tableOf(call) ? name : nullptr;
}

PreservedAnalyses ts::InstanceOfPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    if (F.hasOptSize())
    {
        return PreservedAnalyses::all();
    }

    SmallVector<CallInst *, 4> calls;
    for (auto &instruction : instructions(F))
    {
        if (auto *call = dyn_cast<CallInst>(&instruction); call && !call->hasOperandBundles() && instanceOfClassName(*call))
        {
            calls.push_back(call);
        }
    }

    auto changed = false;
    for (auto *call : calls)
    {
        auto *name = instanceOfClassName(*call);
        auto *own = F.getParent()->getGlobalVariable((name->getName().drop_back(NAME_SUFFIX.size()) + TABLE_SUFFIX).str(), /*AllowInternal=*/true);
        if (!own || !is_contained(namesIn(*own), name))
        {
            continue;
        }

        SmallVector<GlobalVariable *, MAX_TABLES> are{own};
        SmallVector<GlobalVariable *, MAX_TABLES> others;
        auto family = namesIn(*own);
        for (auto &table : F.getParent()->globals())
        {
            if (&table == own || !table.getName().ends_with(TABLE_SUFFIX))
            {
                continue;
            }

            auto names = namesIn(table);
            if (is_contained(names, name))
            {
                are.push_back(&table);
            }
            else if (any_of(names, [&](auto *other) { return is_contained(family, other); }) && isKnown(table))
            {
                others.push_back(&table);
            }
        }

        if (are.size() > MAX_TABLES)
        {
            are.resize(1);
        }

        if (are.size() + others.size() > MAX_TABLES)
        {
            others.clear();
        }

        IRBuilder<> builder(call);
        auto *table = tableOf(*call);
        auto isOneOf = [&](ArrayRef<GlobalVariable *> tables) {
            Value *is = builder.getFalse();
            for (auto *each : tables)
            {
                is = builder.CreateOr(is, builder.CreateICmpEQ(table, each));
            }

            return is;
        };

        auto *isInstance = isOneOf(are);
        auto *isKnownClass = builder.CreateOr(isInstance, isOneOf(others));
        auto *start = call->getParent();
        auto *ask = SplitBlockAndInsertIfThen(builder.CreateNot(isKnownClass), call->getIterator(), /*Unreachable=*/false,
                                              others.empty() ? nullptr : MDBuilder(F.getContext()).createUnlikelyBranchWeights());
        auto *answer = PHINode::Create(call->getType(), 2, "instance", call->getParent()->begin());
        call->replaceAllUsesWith(answer);
        call->moveBefore(ask->getIterator());
        answer->addIncoming(isInstance, start);
        answer->addIncoming(call, ask->getParent());
        changed = true;
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
