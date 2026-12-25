#include "TypeScript/Pass/CarriedBoxPass.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/DomTreeUpdater.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/EHPersonalities.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"

#include <map>
#include <memory>

using namespace llvm;

namespace
{

// more than these are left as they are
constexpr unsigned MAX_NODES = 64;
constexpr uint64_t MAX_BOX_BYTES = 256;
// the block of zero bytes a null `any` is read as (AnyLogic::boxOf), and its size
constexpr auto NULL_BOX = ".null_any_box";
constexpr uint64_t NULL_BOX_BYTES = 32;
// a type's descriptor, which holds its name: an `any`'s tag
constexpr auto TYPE_DESCRIPTOR = "td_";

// a value a box's field holds: a number, an address
bool isScalar(Type *type)
{
    return (type->isIntegerTy() && type->getIntegerBitWidth() <= 64) || type->isFloatTy() || type->isDoubleTy() || type->isPointerTy();
}

struct Write
{
    // from the pointer that is carried
    int64_t offset;
    uint64_t size;
    StoreInst *store;
};

// a box made here that nothing holds but the variable: its pointer is used by the stores that fill it, next to where it
// is made, and by the phis and selects that carry it
struct Box
{
    CallInst *call = nullptr;
    // the pointer that is carried: the call, or the block's address past a header
    Instruction *entry = nullptr;
    int64_t entryOffset = 0;
    uint64_t bytes = 0;
    SmallVector<Write, 4> writes;
    // the addresses made of the call
    SmallVector<Instruction *, 4> pointers;
};

std::unique_ptr<Box> boxOf(const DataLayout &layout, CallInst *call)
{
    if (!call->getCalledFunction() || call->arg_size() != 1 || call->isMustTailCall() || !call->getType()->isPointerTy())
    {
        return nullptr;
    }

    auto kind = call->getFnAttr(Attribute::AllocKind);
    if (!kind.isValid() || (kind.getAllocKind() & AllocFnKind::Alloc) == AllocFnKind::Unknown)
    {
        return nullptr;
    }

    auto *bytes = dyn_cast<ConstantInt>(call->getArgOperand(0));
    if (!bytes || bytes->getValue().ugt(MAX_BOX_BYTES))
    {
        return nullptr;
    }

    auto box = std::make_unique<Box>();
    box->call = call;
    box->bytes = bytes->getZExtValue();

    SmallVector<std::pair<Instruction *, int64_t>, 4> found;
    SmallVector<std::pair<Instruction *, int64_t>, 4> work{{call, 0}};
    while (!work.empty())
    {
        auto [pointer, offset] = work.pop_back_val();
        for (auto &use : pointer->uses())
        {
            auto *user = use.getUser();
            if (auto *address = dyn_cast<GetElementPtrInst>(user))
            {
                APInt by(layout.getIndexTypeSizeInBits(address->getType()), 0);
                if (!address->accumulateConstantOffset(layout, by))
                {
                    return nullptr;
                }

                box->pointers.push_back(address);
                work.push_back({address, offset + by.getSExtValue()});
                continue;
            }

            if (auto *store = dyn_cast<StoreInst>(user))
            {
                auto *type = store->getValueOperand()->getType();
                if (store->getPointerOperand() != pointer || store->getValueOperand() == pointer || !store->isSimple()
                    || store->getParent() != call->getParent() || !isScalar(type))
                {
                    return nullptr;
                }

                found.push_back({store, offset});
                continue;
            }

            if (isa<PHINode>(user) || (isa<SelectInst>(user) && use.getOperandNo() != 0))
            {
                if (box->entry && box->entry != pointer)
                {
                    return nullptr;
                }

                box->entry = pointer;
                box->entryOffset = offset;
                continue;
            }

            return nullptr;
        }
    }

    if (!box->entry)
    {
        return nullptr;
    }

    for (auto [instruction, offset] : found)
    {
        auto *store = cast<StoreInst>(instruction);
        Write write{offset - box->entryOffset, layout.getTypeStoreSize(store->getValueOperand()->getType()).getFixedValue(), store};
        // each byte written once, inside the block
        if (offset < 0 || offset + write.size > box->bytes)
        {
            return nullptr;
        }

        for (auto &other : box->writes)
        {
            if (write.offset < other.offset + static_cast<int64_t>(other.size)
                && other.offset < write.offset + static_cast<int64_t>(write.size))
            {
                return nullptr;
            }
        }

        box->writes.push_back(write);
    }

    // An `any`'s box, which nobody writes once it is made (AnyLogic::castToAny): the size of its value, then its tag -
    // the name in a type's descriptor - then the value. Any other object made here may be written later, through the
    // variable or by whoever it is given to.
    auto written = [&](int64_t offset) -> Value * {
        auto found = find_if(box->writes, [&](const Write &write) { return write.offset == offset; });
        return found == box->writes.end() ? nullptr : found->store->getValueOperand();
    };
    auto *size = written(0);
    auto *tag = size ? written(layout.getTypeStoreSize(size->getType()).getFixedValue()) : nullptr;
    auto *descriptor = tag && isa<Constant>(tag) ? dyn_cast<GlobalVariable>(tag->stripInBoundsConstantOffsets()) : nullptr;
    if (!size || !isa<ConstantInt>(size) || !descriptor || !descriptor->getName().starts_with(TYPE_DESCRIPTOR))
    {
        return nullptr;
    }

    // filled before it is carried on
    for (auto *user : box->entry->users())
    {
        auto *select = dyn_cast<SelectInst>(user);
        if (select && select->getParent() == call->getParent()
            && any_of(box->writes, [&](const Write &write) { return select->comesBefore(write.store); }))
        {
            return nullptr;
        }
    }

    return box;
}

// a read of a field through the variable
struct Read
{
    LoadInst *load;
    Instruction *node;
    int64_t offset;
};

// the variable going somewhere as a pointer: an operand of an instruction, `offset` bytes on
struct Escape
{
    Use *use;
    Instruction *node;
    int64_t offset;
};

// what is carried in place of a pointer
struct Parts
{
    // the pointer, where the box is not one of the web's own (the block of zero bytes where it is)
    Value *other = nullptr;
    // whether it is one of the web's own
    Value *own = nullptr;
    // what the reads take, a value for each offset and type read
    SmallVector<Value *, 4> fields;
    // all that a box of the web's own is filled with, to make it where the variable goes on: an integer for each offset
    // written, and the block's size
    SmallVector<Value *, 4> stored;
    Value *bytes = nullptr;
};

class Web
{
    Function &F;
    const DataLayout &layout;
    DominatorTree &DT;
    LoopInfo &LI;
    GlobalVariable *nullBox;
    // the handler each block of code is part of, where the function has handlers that are functions of their own
    const DenseMap<BasicBlock *, ColorVector> &handlers;

    SmallVector<Box *, 4> boxes;
    SmallSetVector<Instruction *, 16> nodes;

    SmallVector<Read, 8> reads;
    SmallVector<Escape, 4> escapes;
    SmallVector<Use *, 8> nullTests;
    SmallVector<Instruction *, 8> addresses;

    // the offsets and types read
    SmallVector<std::pair<int64_t, Type *>, 4> fieldKeys;
    // the offsets written, and how wide
    SmallVector<std::pair<int64_t, uint64_t>, 4> storedKeys;

    DenseMap<Value *, Parts> parts;
    DenseMap<Instruction *, SmallVector<Instruction *, 2>> made;

  public:
    Web(Function &F, DominatorTree &DT, LoopInfo &LI, GlobalVariable *nullBox, const DenseMap<BasicBlock *, ColorVector> &handlers)
        : F(F), layout(F.getDataLayout()), DT(DT), LI(LI), nullBox(nullBox), handlers(handlers)
    {
    }

    // the boxes and the phis and selects that carry `first`, and one another's
    bool collect(Box *first, const DenseMap<Value *, Box *> &byEntry, SmallPtrSetImpl<Box *> &seen)
    {
        SmallVector<Value *, 8> work;
        auto addBox = [&](Box *box) {
            if (seen.insert(box).second)
            {
                boxes.push_back(box);
                work.push_back(box->entry);
            }
        };

        addBox(first);
        auto whole = true;
        while (!work.empty())
        {
            auto *value = work.pop_back_val();
            for (auto &use : value->uses())
            {
                auto *user = dyn_cast<Instruction>(use.getUser());
                if (!user || !(isa<PHINode>(user) || (isa<SelectInst>(user) && use.getOperandNo() != 0)))
                {
                    continue;
                }

                if (!nodes.insert(user))
                {
                    continue;
                }

                if (nodes.size() > MAX_NODES)
                {
                    whole = false;
                    continue;
                }

                work.push_back(user);
                for (auto &operand : user->operands())
                {
                    auto found = byEntry.find(operand.get());
                    if (found != byEntry.end())
                    {
                        addBox(found->second);
                    }
                }
            }
        }

        return whole;
    }

    bool analyse()
    {
        // carried round a loop: a box made in a loop whose header has one of the phis
        auto carried = any_of(boxes, [&](Box *box) {
            return any_of(nodes, [&](Instruction *node) {
                auto *loop = isa<PHINode>(node) ? LI.getLoopFor(node->getParent()) : nullptr;
                return loop && loop->getHeader() == node->getParent() && loop->contains(box->call->getParent());
            });
        });
        if (!carried)
        {
            return false;
        }

        // one way to make a box
        for (auto *box : boxes)
        {
            if (box->entryOffset != boxes.front()->entryOffset || box->call->getCalledFunction() != boxes.front()->call->getCalledFunction())
            {
                return false;
            }
        }

        auto readable = [&](LoadInst *load, int64_t offset) {
            return load->isSimple() && isScalar(load->getType()) && offset >= 0
                   && offset + layout.getTypeStoreSize(load->getType()).getFixedValue() <= NULL_BOX_BYTES;
        };

        for (auto *node : nodes)
        {
            for (auto &use : node->uses())
            {
                auto *user = cast<Instruction>(use.getUser());
                if (nodes.count(user) && !(isa<SelectInst>(user) && use.getOperandNo() == 0))
                {
                    continue;
                }

                if (auto *test = dyn_cast<ICmpInst>(user))
                {
                    if (test->isEquality() && isa<ConstantPointerNull>(test->getOperand(1 - use.getOperandNo())))
                    {
                        nullTests.push_back(&use);
                        continue;
                    }
                }

                if (auto *load = dyn_cast<LoadInst>(user))
                {
                    if (readable(load, 0))
                    {
                        reads.push_back({load, node, 0});
                        continue;
                    }
                }

                if (auto *store = dyn_cast<StoreInst>(user))
                {
                    // written through the variable: a box is not what this takes it for
                    if (store->getPointerOperand() == node)
                    {
                        return false;
                    }
                }

                if (auto *address = dyn_cast<GetElementPtrInst>(user))
                {
                    APInt by(layout.getIndexTypeSizeInBits(address->getType()), 0);
                    if (address->accumulateConstantOffset(layout, by) && by.getSExtValue() >= 0)
                    {
                        auto offset = by.getSExtValue();
                        addresses.push_back(address);
                        for (auto &addressUse : address->uses())
                        {
                            auto *reader = dyn_cast<LoadInst>(addressUse.getUser());
                            if (reader && readable(reader, offset))
                            {
                                reads.push_back({reader, node, offset});
                                continue;
                            }

                            auto *writer = dyn_cast<StoreInst>(addressUse.getUser());
                            if (writer && writer->getPointerOperand() == address)
                            {
                                return false;
                            }

                            escapes.push_back({&addressUse, node, offset});
                        }

                        continue;
                    }
                }

                escapes.push_back({&use, node, 0});
            }
        }

        for (auto &read : reads)
        {
            std::pair<int64_t, Type *> key{read.offset, read.load->getType()};
            if (!is_contained(fieldKeys, key))
            {
                fieldKeys.push_back(key);
            }
        }

        // a read takes what one store wrote, or bytes nothing wrote
        for (auto *box : boxes)
        {
            for (auto [offset, type] : fieldKeys)
            {
                auto size = static_cast<int64_t>(layout.getTypeStoreSize(type).getFixedValue());
                for (auto &write : box->writes)
                {
                    if (write.offset != offset && write.offset < offset + size && offset < write.offset + static_cast<int64_t>(write.size))
                    {
                        return false;
                    }
                }
            }
        }

        // a box holds no pointer of the web: what is carried of it would be a pointer that is no more
        for (auto *box : boxes)
        {
            for (auto &write : box->writes)
            {
                auto *held = dyn_cast<Instruction>(write.store->getValueOperand());
                if (held && (nodes.count(held) || any_of(boxes, [&](Box *other) { return other->entry == held; })))
                {
                    return false;
                }
            }
        }

        if (escapes.empty())
        {
            return true;
        }

        // A box is made in a block of code put before the instruction it goes to: not inside a handler, whose calls
        // say which handler they are in, and not on the way into one
        for (auto &escape : escapes)
        {
            auto *user = cast<Instruction>(escape.use->getUser());
            auto *phi = dyn_cast<PHINode>(user);
            auto *block = phi ? phi->getIncomingBlock(*escape.use) : user->getParent();
            auto colors = handlers.find(block);
            if (block->isEHPad() || (phi && !isa<BranchInst>(block->getTerminator()))
                || (colors != handlers.end() && (colors->second.size() != 1 || colors->second.front() != &F.getEntryBlock())))
            {
                return false;
            }
        }

        // to make a box where the variable goes on: every offset one of them writes, as wide as the widest written there
        for (auto *box : boxes)
        {
            for (auto &write : box->writes)
            {
                auto found = find_if(storedKeys, [&](auto &key) { return key.first == write.offset; });
                if (found == storedKeys.end())
                {
                    storedKeys.push_back({write.offset, write.size});
                }
                else
                {
                    found->second = std::max(found->second, write.size);
                }
            }
        }

        for (auto &key : storedKeys)
        {
            for (auto &other : storedKeys)
            {
                if (&key != &other && key.first < other.first + static_cast<int64_t>(other.second)
                    && other.first < key.first + static_cast<int64_t>(key.second))
                {
                    return false;
                }
            }

            for (auto *box : boxes)
            {
                if (box->entryOffset + key.first + key.second > box->bytes)
                {
                    return false;
                }
            }
        }

        return true;
    }

    void change()
    {
        // the phis first: they carry one another
        for (auto *node : nodes)
        {
            auto *phi = dyn_cast<PHINode>(node);
            if (!phi)
            {
                continue;
            }

            auto count = phi->getNumIncomingValues();
            auto at = phi->getIterator();
            auto &own = parts[phi];
            own.other = PHINode::Create(phi->getType(), count, "", at);
            own.own = PHINode::Create(Type::getInt1Ty(F.getContext()), count, "carried.own", at);
            for (auto [offset, type] : fieldKeys)
            {
                own.fields.push_back(PHINode::Create(type, count, "", at));
            }

            for (auto [offset, size] : storedKeys)
            {
                own.stored.push_back(PHINode::Create(IntegerType::get(F.getContext(), size * 8), count, "", at));
            }

            if (!escapes.empty())
            {
                own.bytes = PHINode::Create(boxes.front()->call->getArgOperand(0)->getType(), count, "", at);
            }
        }

        for (auto *node : nodes)
        {
            auto *phi = dyn_cast<PHINode>(node);
            if (!phi)
            {
                partsOf(node);
                continue;
            }

            auto own = parts[phi];
            for (unsigned index = 0; index < phi->getNumIncomingValues(); index++)
            {
                auto *from = phi->getIncomingBlock(index);
                // (by value: making a select's parts adds to the map)
                auto incoming = partsOf(phi->getIncomingValue(index));
                cast<PHINode>(own.other)->addIncoming(incoming.other, from);
                cast<PHINode>(own.own)->addIncoming(incoming.own, from);
                for (unsigned field = 0; field < fieldKeys.size(); field++)
                {
                    cast<PHINode>(own.fields[field])->addIncoming(incoming.fields[field], from);
                }

                for (unsigned field = 0; field < storedKeys.size(); field++)
                {
                    cast<PHINode>(own.stored[field])->addIncoming(incoming.stored[field], from);
                }

                if (own.bytes)
                {
                    cast<PHINode>(own.bytes)->addIncoming(incoming.bytes, from);
                }
            }
        }

        // a read: what is carried of a box of the web's own, the memory of another
        for (auto &read : reads)
        {
            auto of = parts[read.node];
            auto index = static_cast<unsigned>(
                find(fieldKeys, std::pair<int64_t, Type *>{read.offset, read.load->getType()}) - fieldKeys.begin());
            IRBuilder<> builder(read.load);
            auto *from = read.offset ? builder.CreatePtrAdd(of.other, builder.getInt64(read.offset)) : of.other;
            read.load->setOperand(LoadInst::getPointerOperandIndex(), from);
            auto *either = SelectInst::Create(of.own, of.fields[index], read.load, "", std::next(read.load->getIterator()));
            read.load->replaceUsesWithIf(either, [&](Use &use) { return use.getUser() != either; });
        }

        // a box of the web's own is not null
        for (auto *use : nullTests)
        {
            use->set(parts[cast<Instruction>(use->get())].other);
        }

        // going on as a pointer: made there
        DomTreeUpdater updater(DT, DomTreeUpdater::UpdateStrategy::Eager);
        for (auto &escape : escapes)
        {
            auto *user = cast<Instruction>(escape.use->getUser());
            auto *phi = dyn_cast<PHINode>(user);
            auto *before = phi ? phi->getIncomingBlock(*escape.use)->getTerminator() : user;
            Value *pointer = makeAt(escape.node, before, updater);
            if (escape.offset)
            {
                // (the block may be another by now)
                before = phi ? phi->getIncomingBlock(*escape.use)->getTerminator() : user;
                IRBuilder<> builder(before);
                pointer = builder.CreatePtrAdd(pointer, builder.getInt64(escape.offset));
            }

            escape.use->set(pointer);
        }

        for (auto *address : addresses)
        {
            if (address->use_empty())
            {
                address->eraseFromParent();
            }
        }

        for (auto *node : nodes)
        {
            node->replaceAllUsesWith(PoisonValue::get(node->getType()));
        }

        for (auto *node : nodes)
        {
            node->eraseFromParent();
        }

        for (auto *box : boxes)
        {
            for (auto &write : box->writes)
            {
                write.store->eraseFromParent();
            }

            for (auto *pointer : reverse(box->pointers))
            {
                if (pointer->use_empty())
                {
                    pointer->eraseFromParent();
                }
            }

            if (box->call->use_empty())
            {
                box->call->eraseFromParent();
            }
        }
    }

  private:
    // `value` as a `to`, the bytes it has in memory kept: before `at`
    Value *as(Value *value, Type *to, IRBuilder<> &builder)
    {
        auto *from = value->getType();
        if (from == to)
        {
            return value;
        }

        auto *bits = value;
        if (from->isPointerTy())
        {
            bits = builder.CreatePtrToInt(bits, builder.getInt64Ty());
        }
        else if (!from->isIntegerTy())
        {
            bits = builder.CreateBitCast(bits, builder.getIntNTy(from->getPrimitiveSizeInBits().getFixedValue()));
        }
        else if (from->getIntegerBitWidth() % 8 != 0)
        {
            // (stored in whole bytes)
            bits = builder.CreateZExt(bits, builder.getIntNTy(layout.getTypeStoreSizeInBits(from).getFixedValue()));
        }

        auto width = to->isPointerTy() ? 64 : to->isIntegerTy() ? to->getIntegerBitWidth() : to->getPrimitiveSizeInBits().getFixedValue();
        bits = builder.CreateZExtOrTrunc(bits, builder.getIntNTy(width));
        if (to->isPointerTy())
        {
            return builder.CreateIntToPtr(bits, to);
        }

        return to->isIntegerTy() ? bits : builder.CreateBitCast(bits, to);
    }

    Parts partsOf(Value *value)
    {
        auto known = parts.find(value);
        if (known != parts.end())
        {
            return known->second;
        }

        Parts result;
        auto *instruction = dyn_cast<Instruction>(value);
        auto *select = instruction && nodes.count(instruction) ? cast<SelectInst>(instruction) : nullptr;
        auto ofBox = find_if(boxes, [&](Box *box) { return box->entry == value; });
        if (select)
        {
            auto whenTrue = partsOf(select->getTrueValue());
            auto whenFalse = partsOf(select->getFalseValue());
            IRBuilder<> builder(select);
            auto either = [&](Value *one, Value *other) { return builder.CreateSelect(select->getCondition(), one, other); };
            result.other = either(whenTrue.other, whenFalse.other);
            result.own = either(whenTrue.own, whenFalse.own);
            for (unsigned field = 0; field < fieldKeys.size(); field++)
            {
                result.fields.push_back(either(whenTrue.fields[field], whenFalse.fields[field]));
            }

            for (unsigned field = 0; field < storedKeys.size(); field++)
            {
                result.stored.push_back(either(whenTrue.stored[field], whenFalse.stored[field]));
            }

            if (!escapes.empty())
            {
                result.bytes = either(whenTrue.bytes, whenFalse.bytes);
            }
        }
        else if (ofBox != boxes.end())
        {
            // after the box is filled
            auto *box = *ofBox;
            Instruction *last = box->entry;
            if (box->call->getParent() == last->getParent() && last->comesBefore(box->call))
            {
                last = box->call;
            }

            for (auto &write : box->writes)
            {
                if (last->getParent() != write.store->getParent() || last->comesBefore(write.store))
                {
                    last = write.store;
                }
            }

            IRBuilder<> builder(last->getParent(), std::next(last->getIterator()));
            auto written = [&](int64_t offset) -> Value * {
                auto found = find_if(box->writes, [&](const Write &write) { return write.offset == offset; });
                return found == box->writes.end() ? nullptr : found->store->getValueOperand();
            };

            result.other = nullBox;
            result.own = builder.getTrue();
            for (auto [offset, type] : fieldKeys)
            {
                auto *stored = written(offset);
                result.fields.push_back(stored ? as(stored, type, builder) : Constant::getNullValue(type));
            }

            for (auto [offset, size] : storedKeys)
            {
                auto *type = builder.getIntNTy(size * 8);
                auto *stored = written(offset);
                result.stored.push_back(stored ? as(stored, type, builder) : Constant::getNullValue(type));
            }

            if (!escapes.empty())
            {
                result.bytes = box->call->getArgOperand(0);
            }
        }
        else
        {
            // any other pointer: itself
            result.other = value;
            result.own = ConstantInt::getFalse(F.getContext());
            for (auto [offset, type] : fieldKeys)
            {
                result.fields.push_back(PoisonValue::get(type));
            }

            for (auto [offset, size] : storedKeys)
            {
                result.stored.push_back(PoisonValue::get(IntegerType::get(F.getContext(), size * 8)));
            }

            if (!escapes.empty())
            {
                result.bytes = PoisonValue::get(boxes.front()->call->getArgOperand(0)->getType());
            }
        }

        parts[value] = result;
        return result;
    }

    // the pointer `node` stands for, before `before`: the other box's, or a box made here of what is carried
    Value *makeAt(Instruction *node, Instruction *before, DomTreeUpdater &updater)
    {
        auto of = parts[node];
        if (auto *own = dyn_cast<ConstantInt>(of.own))
        {
            if (own->isZero())
            {
                return of.other;
            }
        }

        for (auto *earlier : made[node])
        {
            if (DT.dominates(earlier, before))
            {
                return earlier;
            }
        }

        auto *model = boxes.front()->call;
        auto *then = SplitBlockAndInsertIfThen(of.own, before->getIterator(), /*Unreachable=*/false, nullptr, &updater, &LI);
        IRBuilder<> builder(then);
        auto *call = builder.CreateCall(model->getFunctionType(), model->getCalledOperand(), {of.bytes});
        call->setCallingConv(model->getCallingConv());
        call->setAttributes(model->getAttributes());
        call->setDebugLoc(before->getDebugLoc() ? before->getDebugLoc() : model->getDebugLoc());
        auto entryOffset = boxes.front()->entryOffset;
        auto *entry = entryOffset ? builder.CreatePtrAdd(call, builder.getInt64(entryOffset)) : call;
        for (unsigned field = 0; field < storedKeys.size(); field++)
        {
            auto offset = storedKeys[field].first;
            auto *to = offset ? builder.CreatePtrAdd(entry, builder.getInt64(offset)) : entry;
            builder.CreateAlignedStore(of.stored[field], to, commonAlignment(Align(8), static_cast<uint64_t>(entryOffset + offset)));
        }

        auto *tail = before->getParent();
        auto *pointer = PHINode::Create(node->getType(), 2, "", tail->begin());
        for (auto *from : predecessors(tail))
        {
            pointer->addIncoming(from == then->getParent() ? entry : of.other, from);
        }

        made[node].push_back(pointer);
        return pointer;
    }
};

} // namespace

PreservedAnalyses ts::CarriedBoxPass::run(Function &F, FunctionAnalysisManager &FAM)
{
    auto *nullBox = F.getParent()->getNamedGlobal(NULL_BOX);
    if (!nullBox || !nullBox->isConstant() || !nullBox->hasInitializer() || !nullBox->getInitializer()->isNullValue()
        || F.getDataLayout().getTypeAllocSize(nullBox->getValueType()).getFixedValue() < NULL_BOX_BYTES)
    {
        return PreservedAnalyses::all();
    }

    auto &layout = F.getDataLayout();
    SmallVector<std::unique_ptr<Box>, 8> all;
    DenseMap<Value *, Box *> byEntry;
    for (auto &instruction : instructions(F))
    {
        if (auto *call = dyn_cast<CallInst>(&instruction))
        {
            if (auto box = boxOf(layout, call))
            {
                byEntry[box->entry] = box.get();
                all.push_back(std::move(box));
            }
        }
    }

    if (all.empty())
    {
        return PreservedAnalyses::all();
    }

    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    auto &LI = FAM.getResult<LoopAnalysis>(F);

    DenseMap<BasicBlock *, ColorVector> handlers;
    if (F.hasPersonalityFn() && isScopedEHPersonality(classifyEHPersonality(F.getPersonalityFn())))
    {
        handlers = colorEHFunclets(F);
    }

    auto changed = false;
    SmallPtrSet<Box *, 8> seen;
    for (auto &box : all)
    {
        if (seen.count(box.get()))
        {
            continue;
        }

        Web web(F, DT, LI, nullBox, handlers);
        if (web.collect(box.get(), byEntry, seen) && web.analyse())
        {
            web.change();
            changed = true;
        }
    }

    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
