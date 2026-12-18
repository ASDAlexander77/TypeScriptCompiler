#include "TypeScript/Pass/ArrayNestAliasPass.h"

#include "LoopCopy.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

using namespace llvm;

namespace
{

// One loop nest (ArrayNestAliasPass.h): the accesses of each array, the bytes they reach, and a copy of the nest in
// which each array's are in a scope of their own, entered when no array written overlaps another.
class NestAlias
{
  public:
    NestAlias(Loop &loop, LoopInfo &loopInfo, DominatorTree &dt, ScalarEvolution &se)
        : loop(loop), loopInfo(loopInfo), dt(dt), se(se)
    {
    }

    bool run()
    {
        preheader = loop.getLoopPreheader();
        auto *latch = loop.getLoopLatch();
        if (!preheader || !latch || !loop.isSafeToClone())
        {
            return false;
        }

        // every instruction of the nest that reads or writes memory is a load or a store of an address whose first
        // and last values in the nest are known: what the nest touches is all in the groups
        for (auto *block : loop.blocks())
        {
            for (auto &instruction : *block)
            {
                if (!instruction.mayReadOrWriteMemory())
                {
                    continue;
                }

                if (auto *marker = dyn_cast<IntrinsicInst>(&instruction);
                    marker && (marker->isLifetimeStartOrEnd() || marker->getIntrinsicID() == Intrinsic::assume))
                {
                    continue;
                }

                auto *load = dyn_cast<LoadInst>(&instruction);
                auto *store = dyn_cast<StoreInst>(&instruction);
                if ((!load || !load->isSimple()) && (!store || !store->isSimple()))
                {
                    return false;
                }

                auto *pointer = load ? load->getPointerOperand() : store->getPointerOperand();
                auto *type = load ? load->getType() : store->getValueOperand()->getType();
                if (!add(&instruction, pointer, type, !!store))
                {
                    return false;
                }
            }
        }

        if (groups.size() < 2 || groups.size() > 8 || llvm::none_of(groups, [](auto &group) { return group.written; }))
        {
            return false;
        }

        auto *noOverlap = check();
        if (!noOverlap)
        {
            return false;
        }

        version(noOverlap);
        return true;
    }

  private:
    Loop &loop;
    LoopInfo &loopInfo;
    DominatorTree &dt;
    ScalarEvolution &se;
    BasicBlock *preheader = nullptr;

    struct Group
    {
        const SCEV *base;
        // the first byte reached and the one after the last
        const SCEV *low;
        const SCEV *high;
        bool written;
        SmallVector<Instruction *, 8> accesses;
    };

    SmallVector<Group, 4> groups;
    // what the bounds below need to hold: an index of a narrower type that is extended to an address does not wrap
    SmallVector<std::tuple<const SCEV *, const SCEV *, bool>, 4> fits;

    // The lowest (or highest) value `value` takes in the nest, of `type`: each recurrence of a loop of the nest at its
    // start (or after its last trip), its step known not negative. Inside an extension (`extend`), the values are
    // computed as the wider type has them, and `fits` says the narrow one held them.
    const SCEV *bound(const SCEV *value, bool highest, Type *type, Instruction::CastOps extend)
    {
        if (se.isLoopInvariant(value, &loop))
        {
            return widen(value, type, extend);
        }

        if (auto *recurrence = dyn_cast<SCEVAddRecExpr>(value))
        {
            if (!recurrence->isAffine() || !loop.contains(recurrence->getLoop()))
            {
                return nullptr;
            }

            const SCEV *step = recurrence->getStepRecurrence(se);
            if (!se.isLoopInvariant(step, &loop) || !se.isKnownNonNegative(step))
            {
                return nullptr;
            }

            const SCEV *start = bound(recurrence->getStart(), highest, type, extend);
            if (!start || !highest)
            {
                return start;
            }

            const SCEV *trips = se.getSymbolicMaxBackedgeTakenCount(recurrence->getLoop());
            if (isa<SCEVCouldNotCompute>(trips) || !se.isLoopInvariant(trips, &loop))
            {
                return nullptr;
            }

            const SCEV *stepWide = widen(step, type, extend);
            if (!stepWide)
            {
                return nullptr;
            }

            return se.getAddExpr(start, se.getMulExpr(stepWide, se.getTruncateOrZeroExtend(trips, stepWide->getType())));
        }

        if (auto *sum = dyn_cast<SCEVAddExpr>(value))
        {
            SmallVector<SCEVUse, 4> terms;
            for (const SCEV *term : sum->operands())
            {
                const SCEV *termBound = bound(term, highest, type, extend);
                if (!termBound)
                {
                    return nullptr;
                }

                terms.push_back(termBound);
            }

            return se.getAddExpr(terms);
        }

        // a constant times a recurrence: the element size times an index
        if (auto *product = dyn_cast<SCEVMulExpr>(value); product && product->getNumOperands() == 2)
        {
            auto *factor = dyn_cast<SCEVConstant>(static_cast<const SCEV *>(product->getOperand(0)));
            if (!factor || factor->getAPInt().isNegative())
            {
                return nullptr;
            }

            const SCEV *other = bound(product->getOperand(1), highest, type, extend);
            return other ? se.getMulExpr(widen(factor, other->getType(), extend), other) : nullptr;
        }

        // an index of a narrower type extended: its bounds as the wider type has them, and that the narrower held them
        // (then no value between wrapped either: each is the start plus steps not negative)
        if (auto *cast = dyn_cast<SCEVIntegralCastExpr>(value);
            cast && extend == Instruction::CastOpsEnd && isa<SCEVSignExtendExpr, SCEVZeroExtendExpr>(cast))
        {
            auto kind = isa<SCEVSignExtendExpr>(cast) ? Instruction::SExt : Instruction::ZExt;
            const SCEV *narrow = cast->getOperand();
            const SCEV *low = bound(narrow, false, cast->getType(), kind);
            const SCEV *high = bound(narrow, true, cast->getType(), kind);
            if (!low || !high)
            {
                return nullptr;
            }

            fits.push_back({low, high, kind == Instruction::SExt});
            auto bits = narrow->getType()->getIntegerBitWidth();
            fitsBits.push_back(bits);
            return highest ? high : low;
        }

        return nullptr;
    }

    SmallVector<unsigned, 4> fitsBits;

    const SCEV *widen(const SCEV *value, Type *type, Instruction::CastOps extend)
    {
        if (extend == Instruction::CastOpsEnd || !value->getType()->isIntegerTy() ||
            value->getType()->getIntegerBitWidth() >= type->getIntegerBitWidth())
        {
            return value;
        }

        return extend == Instruction::SExt ? se.getSignExtendExpr(value, type) : se.getZeroExtendExpr(value, type);
    }

    bool add(Instruction *access, Value *pointer, Type *type, bool written)
    {
        const SCEV *address = se.getSCEV(pointer);
        auto *base = dyn_cast<SCEVUnknown>(static_cast<const SCEV *>(se.getPointerBase(address)));
        if (!base || !se.isLoopInvariant(base, &loop) || !type->isSized())
        {
            return false;
        }

        const SCEV *offset = se.getMinusSCEV(address, base);
        if (isa<SCEVCouldNotCompute>(offset) || !offset->getType()->isIntegerTy())
        {
            return false;
        }

        const SCEV *low = bound(offset, false, offset->getType(), Instruction::CastOpsEnd);
        const SCEV *high = bound(offset, true, offset->getType(), Instruction::CastOpsEnd);
        if (!low || !high)
        {
            return false;
        }

        auto size = access->getModule()->getDataLayout().getTypeStoreSize(type).getFixedValue();
        const SCEV *first = se.getAddExpr(base, low);
        const SCEV *end = se.getAddExpr(base, se.getAddExpr(high, se.getConstant(high->getType(), size)));

        auto *group = llvm::find_if(groups, [&](auto &group) { return group.base == base; });
        if (group == groups.end())
        {
            groups.push_back({base, first, end, written, {access}});
            return true;
        }

        group->low = se.getUMinExpr(group->low, first);
        group->high = se.getUMaxExpr(group->high, end);
        group->written |= written;
        group->accesses.push_back(access);
        return true;
    }

    Value *expand(SCEVExpander &expander, const SCEV *value)
    {
        auto *insertBefore = preheader->getTerminator();
        if (!expander.isSafeToExpandAt(value, insertBefore))
        {
            return nullptr;
        }

        return expander.expandCodeFor(value, value->getType(), insertBefore);
    }

    // no array written overlaps another; the narrow indexes did not wrap
    Value *check()
    {
        SCEVExpander expander(se, "array.nest");
        IRBuilder<> builder(preheader->getTerminator());
        Value *result = builder.getTrue();
        for (auto [index, entry] : llvm::enumerate(fits))
        {
            auto [low, high, isSigned] = entry;
            auto bits = fitsBits[index];
            auto *lowValue = expand(expander, low);
            auto *highValue = expand(expander, high);
            if (!lowValue || !highValue)
            {
                return nullptr;
            }

            auto wideBits = lowValue->getType()->getIntegerBitWidth();
            auto *wideType = lowValue->getType();
            if (isSigned)
            {
                result = builder.CreateAnd(
                    result, builder.CreateAnd(builder.CreateICmpSGE(lowValue, ConstantInt::get(wideType, APInt::getSignedMinValue(bits).sext(wideBits))),
                                              builder.CreateICmpSLE(highValue, ConstantInt::get(wideType, APInt::getSignedMaxValue(bits).sext(wideBits)))));
            }
            else
            {
                result = builder.CreateAnd(result,
                                           builder.CreateICmpULE(highValue, ConstantInt::get(wideType, APInt::getMaxValue(bits).zext(wideBits))));
            }
        }

        SmallVector<std::pair<Value *, Value *>, 4> ranges;
        for (auto &group : groups)
        {
            auto *low = expand(expander, group.low);
            auto *high = expand(expander, group.high);
            if (!low || !high)
            {
                return nullptr;
            }

            ranges.push_back({low, high});
        }

        for (unsigned one = 0; one < groups.size(); one++)
        {
            for (unsigned other = one + 1; other < groups.size(); other++)
            {
                if (!groups[one].written && !groups[other].written)
                {
                    continue;
                }

                auto [oneLow, oneHigh] = ranges[one];
                auto [otherLow, otherHigh] = ranges[other];
                auto *apart = builder.CreateOr(builder.CreateICmpULE(oneHigh, otherLow), builder.CreateICmpULE(otherHigh, oneLow));
                result = builder.CreateAnd(result, apart);
            }
        }

        return builder.CreateFreeze(result, "array.nest.apart");
    }

    void version(Value *apart)
    {
        formLCSSARecursively(loop, dt, &loopInfo, &se);
        auto *header = loop.getHeader();
        auto *apartPreheader =
            SplitBlock(preheader, preheader->getTerminator(), &dt, &loopInfo, nullptr, header->getName() + ".apart.ph");
        ValueToValueMapTy map;
        auto *copy = ts::copyLoop(loop, preheader, apartPreheader, ".may.overlap", loopInfo, dt, map);
        ts::enterEither(preheader, apart, apartPreheader, copy->getLoopPreheader(), dt);

        // the accesses of the loop itself, which runs when they are apart: each array's in a scope of its own, and not
        // in those of the arrays checked against it
        auto &context = header->getContext();
        MDBuilder builder(context);
        auto *domain = builder.createAnonymousAliasScopeDomain("ts.array.nest");
        SmallVector<MDNode *, 4> scopes;
        for (auto &group : groups)
        {
            (void)group;
            scopes.push_back(builder.createAnonymousAliasScope(domain));
        }

        for (unsigned one = 0; one < groups.size(); one++)
        {
            SmallVector<Metadata *, 4> others;
            for (unsigned other = 0; other < groups.size(); other++)
            {
                if (other != one && (groups[one].written || groups[other].written))
                {
                    others.push_back(scopes[other]);
                }
            }

            auto *scope = MDNode::get(context, {scopes[one]});
            auto *noAlias = others.empty() ? nullptr : MDNode::get(context, others);
            for (auto *access : groups[one].accesses)
            {
                access->setMetadata(LLVMContext::MD_alias_scope,
                                    MDNode::concatenate(access->getMetadata(LLVMContext::MD_alias_scope), scope));
                if (noAlias)
                {
                    access->setMetadata(LLVMContext::MD_noalias,
                                        MDNode::concatenate(access->getMetadata(LLVMContext::MD_noalias), noAlias));
                }
            }
        }

        se.forgetTopmostLoop(&loop);
    }
};

} // namespace

PreservedAnalyses ts::ArrayNestAliasPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto &loopInfo = FAM.getResult<LoopAnalysis>(F);
    auto &dt = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &se = FAM.getResult<ScalarEvolutionAnalysis>(F);

    // the outermost nest that can be checked: the loops there are now, outer before inner, and not one inside a nest
    // already copied (nor the copies)
    auto loops = loopInfo.getLoopsInPreorder();
    SmallPtrSet<Loop *, 8> done;
    auto changed = false;
    for (auto *loop : loops)
    {
        if (loop->isInnermost())
        {
            continue;
        }

        auto inside = false;
        for (auto *outer = loop->getParentLoop(); outer; outer = outer->getParentLoop())
        {
            inside |= done.contains(outer);
        }

        if (inside)
        {
            continue;
        }

        if (NestAlias(*loop, loopInfo, dt, se).run())
        {
            done.insert(loop);
            changed = true;
        }
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
