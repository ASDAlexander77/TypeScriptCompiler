#include "TypeScript/Pass/CharacterTextPass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace
{

constexpr int64_t TEXT_BYTES = 16;
constexpr int64_t HEADER_BYTES = 8;
constexpr int64_t COUNT_BYTES = 4;

// a place in the table: `scale` bytes for each step of a character's code, and `offset`
struct Place
{
    Value *character = nullptr;
    int64_t scale = 1;
    int64_t offset = 0;
};

// `value`, an index, as `character * scale + offset`
bool placeOf(Value *value, Place &place)
{
    if (match(value, m_ZExt(m_Value(place.character))) && place.character->getType()->isIntegerTy(8))
    {
        place.scale = 1;
        place.offset = 0;
        return true;
    }

    // (no wrap: the largest is 255 * 16 + 15)
    if (auto *cast = dyn_cast<CastInst>(value); cast && (isa<ZExtInst>(cast) || isa<SExtInst>(cast)))
    {
        return cast->getSrcTy()->getIntegerBitWidth() >= 32 && placeOf(cast->getOperand(0), place);
    }

    Value *inner;
    const APInt *constant;
    if (match(value, m_AddLike(m_Value(inner), m_APInt(constant))) && placeOf(inner, place))
    {
        place.offset += constant->getSExtValue();
        return true;
    }

    if (match(value, m_Mul(m_Value(inner), m_APInt(constant))) && placeOf(inner, place))
    {
        place.scale *= constant->getSExtValue();
        place.offset *= constant->getSExtValue();
        return true;
    }

    if (match(value, m_Shl(m_Value(inner), m_APInt(constant))) && constant->ult(16) && placeOf(inner, place))
    {
        place.scale <<= constant->getZExtValue();
        place.offset *= int64_t(1) << constant->getZExtValue();
        return true;
    }

    return false;
}

// the place `pointer` is, one step of the character a text
bool placeInTable(const DataLayout &layout, Value *pointer, const GlobalVariable *table, Place &place)
{
    int64_t offset = 0;
    auto found = false;
    while (pointer != table)
    {
        auto *step = dyn_cast<GEPOperator>(pointer);
        if (!step)
        {
            return false;
        }

        for (auto index = gep_type_begin(step), end = gep_type_end(step); index != end; ++index)
        {
            auto *value = index.getOperand();
            if (index.isStruct())
            {
                offset += layout.getStructLayout(index.getStructType())->getElementOffset(cast<ConstantInt>(value)->getZExtValue());
                continue;
            }

            auto size = static_cast<int64_t>(index.getSequentialElementStride(layout).getKnownMinValue());
            if (auto *constant = dyn_cast<ConstantInt>(value))
            {
                offset += constant->getSExtValue() * size;
            }
            else if (found || !placeOf(value, place))
            {
                return false;
            }
            else
            {
                found = true;
                place.scale *= size;
                place.offset *= size;
            }
        }

        pointer = step->getPointerOperand();
    }

    place.offset += offset;
    return found && place.scale == TEXT_BYTES && place.offset >= 0 && place.offset < TEXT_BYTES;
}

} // namespace

PreservedAnalyses ts::CharacterTextPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto *table = F.getParent()->getGlobalVariable("__tslang_character_texts", /*AllowInternal=*/true);
    if (!table || !table->isConstant())
    {
        return PreservedAnalyses::all();
    }

    SmallVector<LoadInst *, 8> loads;
    for (auto &instruction : instructions(F))
    {
        if (auto *load = dyn_cast<LoadInst>(&instruction); load && load->isSimple() && load->getType()->isIntegerTy())
        {
            loads.push_back(load);
        }
    }

    auto changed = false;
    for (auto *load : loads)
    {
        Place place;
        if (!placeInTable(F.getDataLayout(), load->getPointerOperand(), table, place))
        {
            continue;
        }

        IRBuilder<> builder(load);
        auto bytes = static_cast<int64_t>(load->getType()->getIntegerBitWidth() / 8);
        auto *type = load->getType();
        Value *value = nullptr;
        if (bytes * 8 != static_cast<int64_t>(type->getIntegerBitWidth()) || place.offset + bytes > TEXT_BYTES)
        {
            continue;
        }

        if (place.offset == 0 && bytes == COUNT_BYTES)
        {
            // (the zero character's text is empty)
            value = builder.CreateZExt(builder.CreateICmpNE(place.character, builder.getInt8(0)), type);
        }
        else if (place.offset == HEADER_BYTES - COUNT_BYTES && bytes == COUNT_BYTES)
        {
            value = ConstantInt::getAllOnesValue(type);
        }
        else if (place.offset == HEADER_BYTES)
        {
            value = builder.CreateZExt(place.character, type);
        }
        else if (place.offset > HEADER_BYTES)
        {
            value = ConstantInt::getNullValue(type);
        }

        if (value)
        {
            load->replaceAllUsesWith(value);
            RecursivelyDeleteTriviallyDeadInstructions(load);
            changed = true;
        }
    }

    if (!changed)
    {
        return PreservedAnalyses::all();
    }

    PreservedAnalyses preserved;
    preserved.preserveSet<CFGAnalyses>();
    return preserved;
}
