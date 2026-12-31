#ifndef MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LLVMCODEHELPERWRAP_H_
#define MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LLVMCODEHELPERWRAP_H_

#include "TypeScript/LowerToLLVM/TypeConverterHelper.h"
#include "TypeScript/LowerToLLVM/TypeHelper.h"
#include "TypeScript/LowerToLLVM/LLVMGlobalsIndex.h"
#include "TypeScript/LowerToLLVM/AliasTags.h"
#include "TypeScript/StringHash.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include <array>
#include <type_traits>

using namespace mlir;
namespace mlir_ts = mlir::typescript;

namespace typescript
{

enum class MemoryAllocSet
{
    None,
    Zero,
    Atomic
};

template <typename T>
mlir::Value castLogic(mlir::Value, mlir::Type, mlir::Operation *, PatternRewriter &, TypeConverterHelper, CompileOptions&);

class LLVMCodeHelperBase
{
  protected:
    mlir::Operation *op;
    PatternRewriter &rewriter;
    const TypeConverter *typeConverter;
    CompileOptions &compileOptions;

  public:
    LLVMCodeHelperBase(mlir::Operation *op, PatternRewriter &rewriter, const TypeConverter *typeConverter, CompileOptions &compileOptions)
        : op(op), rewriter(rewriter), typeConverter(typeConverter), compileOptions(compileOptions)
    {
    }

    // The seekLast family puts the insertion point after the last operation of a kind in the
    // module's body. Those operations (globals, global constructors) only sit at the top level of
    // the module, so the body is scanned backwards and the function bodies are never entered: a
    // walk of the whole module for every new global made compile time grow with globals x module
    // size.
    //
    // While the LLVM lowering pass converts the module, its LLVMGlobalsIndex knows the LLVM globals
    // and no scan is made at all: lookupGlobal, createGlobal and seekLast go through it. Every
    // LLVM global made during the conversion has to be made with createGlobal.

    // module.lookupSymbol<LLVM::GlobalOp>(name)
    LLVM::GlobalOp lookupGlobal(mlir::ModuleOp module, StringRef name)
    {
        auto *index = LLVMGlobalsIndex::of(compileOptions);
        if (index && index->isFor(module))
        {
            return index->lookup(name);
        }

        return module.lookupSymbol<LLVM::GlobalOp>(name);
    }

    // module.lookupSymbol(name)
    mlir::Operation *lookupSymbol(mlir::ModuleOp module, StringRef name)
    {
        auto *index = LLVMGlobalsIndex::of(compileOptions);
        if (index && index->isFor(module))
        {
            return index->lookupSymbol(name);
        }

        return module.lookupSymbol(name);
    }

    // rewriter.create<LLVM::GlobalOp>(...), told to the index
    template <typename... Args> LLVM::GlobalOp createGlobal(Args &&...args)
    {
        auto globalOp = rewriter.create<LLVM::GlobalOp>(std::forward<Args>(args)...);
        if (auto *index = LLVMGlobalsIndex::of(compileOptions))
        {
            index->created(globalOp);
        }

        return globalOp;
    }

    template <typename T>
    void seekLast(mlir::Block *block)
    {
        auto *index = LLVMGlobalsIndex::of(compileOptions);
        if (index && index->isFor(block) && (std::is_same_v<T, StringAttr> || std::is_same_v<T, DenseElementsAttr>))
        {
            auto kind = std::is_same_v<T, StringAttr> ? LLVMGlobalsIndex::Kind::String : LLVMGlobalsIndex::Kind::Dense;
            if (auto *last = index->last(kind))
            {
                rewriter.setInsertionPointAfter(last);
            }

            return;
        }

        // find last string
        for (auto &blockOp : llvm::reverse(*block))
        {
            if (auto globalOp = dyn_cast<LLVM::GlobalOp>(&blockOp))
            {
                if (globalOp.getValueAttr() && isa<T>(globalOp.getValueAttr()))
                {
                    rewriter.setInsertionPointAfter(globalOp);
                    return;
                }
            }
        }
    }

    void seekLast(mlir::Block *block)
    {
        auto *index = LLVMGlobalsIndex::of(compileOptions);
        if (index && index->isFor(block))
        {
            if (auto *last = index->last(LLVMGlobalsIndex::Kind::Any))
            {
                rewriter.setInsertionPointAfter(last);
            }

            return;
        }

        seekLastOp<LLVM::GlobalOp>(block);
    }

    void seekLastWithBody(mlir::Block *block)
    {
        for (auto &blockOp : llvm::reverse(*block))
        {
            if (auto globalOp = dyn_cast<LLVM::GlobalOp>(&blockOp))
            {
                if (globalOp.getInitializerBlock())
                {
                    rewriter.setInsertionPointAfter(globalOp);
                    return;
                }
            }
        }
    }

    template <typename T> void seekLastOp(mlir::Block *block)
    {
        for (auto &blockOp : llvm::reverse(*block))
        {
            if (auto opT = dyn_cast<T>(&blockOp))
            {
                rewriter.setInsertionPointAfter(opT);
                return;
            }
        }
    }

    template <typename T> Operation *seekFirstNonConstantOp(T funcOp)
    {
        auto found = false;
        Operation *foundOp;
        // find last string
        auto lastUse = [&](Operation *op) {
            if (found)
            {
                return;
            }

            auto constantOp = dyn_cast_or_null<mlir_ts::ConstantOp>(op);
            if (!constantOp)
            {
                auto constOp = dyn_cast_or_null<mlir::arith::ConstantOp>(op);
                if (!constOp)
                {
                    found = true;
                    foundOp = op;
                }
            }
        };

        funcOp.walk(lastUse);

        return foundOp;
    }

    std::string getStorageStringName(std::string value)
    {
        auto opHash = std::hash<std::string>{}(value);

        std::stringstream strVarName;
        strVarName << "s_" << opHash;

        return strVarName.str();
    }

  private:
    /// Return a value representing an access into a global string with the given
    /// name, creating the string if necessary.
    mlir::Value getOrCreateGlobalString_(StringRef name, StringRef value)
    {
        auto loc = op->getLoc();
        auto parentModule = op->getParentOfType<ModuleOp>();

        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto llvmIndexType = tch.convertType(th.getIndexType());

        // A static string is a block like any other: the same header word sits in front of
        // the characters, marked immortal, so a pointer to a string literal and a pointer to
        // a heap string are the same shape and a release can tell them apart. All-ones bytes
        // encode HEAP_BLOCK_IMMORTAL whatever the word size or endianness.
        //
        // In front of the count is the text's length, as in every string's block: up to the first zero
        // byte, as text ends there (little-endian, as every target is).
        std::string blockBytes;
        auto textLength = static_cast<uint32_t>(value.take_until([](char c) { return c == '\0'; }).size());
        for (unsigned i = 0; i < sizeof(textLength); i++)
        {
            blockBytes.push_back(static_cast<char>((textLength >> (i * 8)) & 0xFF));
        }

        blockBytes.append(CompileOptions::heapBlockCountBytes, (char)0xFF);
        // ...the text, and after it its hash (StringHash.h). What a literal has after a zero byte is no text (#1898):
        // it comes after the hash, which stands where the text's end says. A symbol's name is there, which tells it
        // from another of the same description (getOrCreateGlobalSymbol).
        blockBytes.append(ts_stringhash::textWithHash(value.take_front(textLength)));
        if (value.size() > static_cast<size_t>(textLength) + 1)
        {
            blockBytes.append(value.data() + textLength + 1, value.size() - textLength - 1);
        }

        // Create the global at the entry of the module.
        LLVM::GlobalOp global;
        if (!(global = lookupGlobal(parentModule, name)))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());

            seekLast<StringAttr>(parentModule.getBody());

            auto type = th.getArrayType(th.getI8Type(), blockBytes.size());
            global = createGlobal(loc, type, true, LLVM::Linkage::Internal, name, rewriter.getStringAttr(blockBytes));
            // the header is read by halves, and a payload is as aligned as on the heap
            global.setAlignment(CompileOptions::heapBlockHeaderBytes);
        }

        // Get the pointer to the first character in the global string - past the header.
        mlir::Value globalPtr = rewriter.create<LLVM::AddressOfOp>(loc, global);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), global.getType(), globalPtr,
                                            ArrayRef<LLVM::GEPArg>{0, CompileOptions::heapBlockHeaderBytes});
    }

  public:
    // The text of one character: one of the 256 there are, each a block like a literal's, in a table of 16 bytes a text
    // (the header, the character, the NUL after it). `s[i]` and each ASCII character of `for (const c of s)` made a new
    // string each time (#2445). The zero character's is no text: its length is 0
    mlir::Value getCharacterText(mlir::Location loc, mlir::Value character)
    {
        constexpr auto name = "__tslang_character_texts";
        constexpr auto textBytes = 2 * CompileOptions::heapBlockHeaderBytes;
        TypeHelper th(rewriter);
        auto parentModule = op->getParentOfType<ModuleOp>();
        auto table = lookupGlobal(parentModule, name);
        if (!table)
        {
            std::string texts;
            for (unsigned code = 0; code < 256; code++)
            {
                std::string text(textBytes, '\0');
                text[0] = code ? 1 : 0;
                std::fill_n(text.begin() + CompileOptions::heapBlockHeaderBytes - CompileOptions::heapBlockCountBytes,
                            CompileOptions::heapBlockCountBytes, static_cast<char>(0xFF));
                text[CompileOptions::heapBlockHeaderBytes] = static_cast<char>(code);
                // (its hash: the 4 bytes after the character, its NUL and the padding - StringHash.h)
                auto withHash = ts_stringhash::textWithHash(code ? StringRef(&text[CompileOptions::heapBlockHeaderBytes], 1) : StringRef());
                static_assert(textBytes == CompileOptions::heapBlockHeaderBytes + 8);
                assert(withHash.size() == 8);
                std::copy(withHash.begin(), withHash.end(), text.begin() + CompileOptions::heapBlockHeaderBytes);
                texts += text;
            }

            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());
            seekLast<StringAttr>(parentModule.getBody());
            table = createGlobal(loc, th.getArrayType(th.getI8Type(), texts.size()), true, LLVM::Linkage::Internal, name,
                                 rewriter.getStringAttr(texts));
            table.setAlignment(textBytes);
        }

        auto indexType = rewriter.getI32Type();
        auto constantOf = [&](int64_t value) -> mlir::Value {
            return rewriter.create<LLVM::ConstantOp>(loc, indexType, rewriter.getIntegerAttr(indexType, value));
        };
        mlir::Value code = rewriter.create<LLVM::ZExtOp>(loc, indexType, character);
        mlir::Value place = rewriter.create<LLVM::AddOp>(
            loc, rewriter.create<LLVM::MulOp>(loc, code, constantOf(textBytes)), constantOf(CompileOptions::heapBlockHeaderBytes));
        mlir::Value tablePtr = rewriter.create<LLVM::AddressOfOp>(loc, table);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), tablePtr, ValueRange{place},
                                            LLVM::GEPNoWrapFlags::inbounds);
    }

    mlir::Value getOrCreateGlobalString(std::string value)
    {
        return getOrCreateGlobalString(getStorageStringName(value), value);
    }

    mlir::Value getOrCreateGlobalString(StringRef name, std::string value)
    {
        return getOrCreateGlobalString_(name, StringRef(value.data(), value.length() + 1));
    }

    LLVM::LLVMFuncOp getOrInsertFunction(mlir::Location loc, ModuleOp parentModule, const StringRef &name, const LLVM::LLVMFunctionType &llvmFnType)
    {
        if (auto funcOp = LLVMGlobalsIndex::lookupSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            return funcOp;
        }

        PatternRewriter::InsertionGuard insertGuard(rewriter);
        rewriter.setInsertionPointToStart(parentModule.getBody());
        return LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, loc, name, llvmFnType);
    }    

    LLVM::LLVMFuncOp getOrInsertFunction(const StringRef &name, const LLVM::LLVMFunctionType &llvmFnType)
    {
        return getOrInsertFunction(mlir::UnknownLoc::get(op->getContext()) /*op->getLoc()*/, op->getParentOfType<ModuleOp>(), name, llvmFnType);
    }

    // A call of a C function the runtime needs (`strtod`, `memcmp`): the default library may declare it itself
    // (lib.native.d.ts), and where its declaration is not lowered yet there is a symbol of that name that is no LLVM
    // function - a second one was "redefinition of symbol named 'strtod'". That one is called by name.
    LLVM::CallOp callOrInsertFunction(mlir::Location loc, const StringRef &name, const LLVM::LLVMFunctionType &llvmFnType,
                                      ValueRange args)
    {
        auto parentModule = op->getParentOfType<ModuleOp>();
        auto *declared = parentModule.lookupSymbol(name);
        if (declared && !isa<LLVM::LLVMFuncOp>(declared))
        {
            return rewriter.create<LLVM::CallOp>(loc, llvmFnType, FlatSymbolRefAttr::get(rewriter.getContext(), name), args);
        }

        return rewriter.create<LLVM::CallOp>(loc, getOrInsertFunction(name, llvmFnType), args);
    }

    mlir::Value MemoryAlloc(mlir::Value sizeOfAlloc, MemoryAllocSet zero = MemoryAllocSet::None)
    {
        return _MemoryAlloc<int>(sizeOfAlloc, zero);
    }

    // A copy of `count` bytes into a block with `destSize` bytes left, which ends the process
    // rather than write past the block. A Windows target calls the CRT's memcpy_s (its invalid
    // parameter handler ends the process); glibc, Bionic and Darwin have no memcpy_s, and get the
    // fortified __memcpy_chk instead ("buffer overflow detected"), which LLVM turns back into a
    // plain memcpy where it can prove the copy fits. Wasm has neither: llvm.memcpy.
    //
    // It is `void __tslang_copy(ptr dest, size destSize, ptr src, size count)`, internal to the module and inlined: a plain
    // copy where it fits, which LLVM makes a move or two of when it is short, and that function where it does not. As a
    // call of the function it was one for each piece of a text (#2446).
    void MemoryCopy(mlir::Value dest, mlir::Value destSize, mlir::Value src, mlir::Value count)
    {
        auto loc = op->getLoc();
        if (compileOptions.isWasm)
        {
            rewriter.create<LLVM::MemcpyOp>(loc, dest, src, count, /*isVolatile=*/false);
            return;
        }

        TypeHelper th(rewriter);
        auto llvmIndexType = count.getType();
        auto ptrType = th.getPtrType();
        constexpr auto name = "__tslang_copy";
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            // errno_t memcpy_s(void *dest, size_t destSize, const void *src, size_t count)
            // void *__memcpy_chk(void *dest, const void *src, size_t count, size_t destSize)
            auto checkedFuncOp = compileOptions.isWindows
                ? getOrInsertFunction("memcpy_s", th.getFunctionType(rewriter.getI32Type(), {ptrType, llvmIndexType, ptrType, llvmIndexType}))
                : getOrInsertFunction("__memcpy_chk", th.getFunctionType(ptrType, {ptrType, ptrType, llvmIndexType, llvmIndexType}));
            // neither keeps the address of the two blocks: said on the declaration, so that a block only copied from
            // or into is still seen to stay in its function (#2563)
            for (auto pointerArg : compileOptions.isWindows ? std::array<unsigned, 2>{0, 2} : std::array<unsigned, 2>{0, 1})
            {
                checkedFuncOp.setArgAttr(pointerArg, LLVM::LLVMDialect::getNoCaptureAttrName(), mlir::UnitAttr::get(rewriter.getContext()));
            }

            OpBuilder::InsertionGuard insertGuard(rewriter);
            auto noLoc = rewriter.getUnknownLoc();
            rewriter.setInsertionPointToStart(parentModule.getBody());
            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(
                compileOptions, rewriter, noLoc, name,
                th.getFunctionType(th.getVoidType(), {ptrType, llvmIndexType, ptrType, llvmIndexType}), LLVM::Linkage::Internal);
            helper.setPassthroughAttr(rewriter.getStrArrayAttr({"inlinehint", "nounwind"}));
            auto *entryBlock = helper.addEntryBlock(rewriter);
            auto *fitsBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *endsBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto to = entryBlock->getArgument(0);
            auto room = entryBlock->getArgument(1);
            auto from = entryBlock->getArgument(2);
            auto bytes = entryBlock->getArgument(3);

            rewriter.setInsertionPointToStart(entryBlock);
            auto fits = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::ule, bytes, room);
            rewriter.create<LLVM::CondBrOp>(noLoc, fits, fitsBlock, endsBlock);

            rewriter.setInsertionPointToStart(fitsBlock);
            rewriter.create<LLVM::MemcpyOp>(noLoc, to, from, bytes, /*isVolatile=*/false);
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{});

            rewriter.setInsertionPointToStart(endsBlock);
            rewriter.create<LLVM::CallOp>(noLoc, checkedFuncOp,
                                          compileOptions.isWindows ? ValueRange{to, room, from, bytes} : ValueRange{to, from, bytes, room});
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{});
        }

        rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), name),
                                      ValueRange{dest, destSize, src, count});
    }

    mlir::Value MemoryAlloc(mlir::Type storageType, MemoryAllocSet zero = MemoryAllocSet::None)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto loc = op->getLoc();

        auto sizeOfTypeValueMLIR = rewriter.create<mlir_ts::SizeOfOp>(loc, th.getIndexType(), storageType);
        auto sizeOfTypeValue = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, sizeOfTypeValueMLIR);
        return MemoryAlloc(sizeOfTypeValue, zero);
    }

    mlir::Value MemoryRealloc(mlir::Value ptrValue, mlir::Value sizeOfAlloc)
    {
        return _MemoryRealloc<int>(ptrValue, sizeOfAlloc);
    }

    LogicalResult MemoryFree(mlir::Value ptrValue)
    {
        return _MemoryFree<int>(ptrValue);
    }

    // === Strings (docs/superpowers/specs/2026-12-23-stored-length-strings-design.md) ===
    //
    // The first half of a string's block header is its text's length (Defines.h, HEAP_BLOCK_IMMORTAL). The
    // block is like any other otherwise, so whatever makes, counts, shares or frees blocks takes a string's.

    // `bytes` for the characters and the terminator. The length must be stored (setStringLength)
    // before the string is seen by anything else.
    // After them the block has room for the text's hash (StringHash.h), which setStringLength says is not found yet.
    mlir::Value StringAlloc(mlir::Value bytes, MemoryAllocSet mode = MemoryAllocSet::Atomic)
    {
        return _MemoryAlloc<int>(stringRoomFor(op->getLoc(), bytes), mode);
    }

    // a string's block made longer or shorter in place: `bytes` for the characters and the terminator, as StringAlloc
    mlir::Value StringRealloc(mlir::Value text, mlir::Value bytes)
    {
        return _MemoryRealloc<int>(text, stringRoomFor(op->getLoc(), bytes));
    }

    // ts_stringhash::roomFor: (bytes + 7) & ~3
    mlir::Value stringRoomFor(mlir::Location loc, mlir::Value bytes)
    {
        auto type = bytes.getType();
        auto constantOf = [&](int64_t value) -> mlir::Value {
            return rewriter.create<LLVM::ConstantOp>(loc, type, rewriter.getIntegerAttr(type, value));
        };
        mlir::Value padded = rewriter.create<LLVM::AddOp>(loc, type, ValueRange{bytes, constantOf(3 + ts_stringhash::HashBytes)});
        return rewriter.create<LLVM::AndOp>(loc, type, ValueRange{padded, constantOf(-4)});
    }

    // where a string's hash is: text + ((length + 4) & ~3)
    mlir::Value getStringHashPtr(mlir::Location loc, mlir::Value text, mlir::Value length)
    {
        TypeHelper th(rewriter);
        auto type = length.getType();
        auto constantOf = [&](int64_t value) -> mlir::Value {
            return rewriter.create<LLVM::ConstantOp>(loc, type, rewriter.getIntegerAttr(type, value));
        };
        // (length & ~3) + 4, as steps forwards only: an offset that may be anything could be the count's or the
        // length's in front of the text, and what was just stored there would be read again
        TypeConverterHelper tch(typeConverter);
        auto llvmIndexType = tch.convertType(th.getIndexType());
        mlir::Value words = rewriter.create<LLVM::AndOp>(loc, type, ValueRange{length, constantOf(-4)});
        if (type != llvmIndexType && mlir::cast<mlir::IntegerType>(type).getWidth() < mlir::cast<mlir::IntegerType>(llvmIndexType).getWidth())
        {
            words = rewriter.create<LLVM::ZExtOp>(loc, llvmIndexType, words);
        }

        auto forwards = LLVM::GEPNoWrapFlags::inbounds | LLVM::GEPNoWrapFlags::nuw;
        mlir::Value past = rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), text, ArrayRef<LLVM::GEPArg>{4}, forwards);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), past, ValueRange{words}, forwards);
    }

    mlir::Value getStringLengthPtr(mlir::Location loc, mlir::Value text)
    {
        TypeHelper th(rewriter);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), text,
                                            ArrayRef<LLVM::GEPArg>{-CompileOptions::heapBlockHeaderBytes});
    }

    // the length of a string that is not null
    mlir::Value getStringLength(mlir::Location loc, mlir::Value text)
    {
        if (compileOptions.checkStringLength)
        {
            checkStringLength(loc, text);
        }

        return loadStringLength(loc, text);
    }

    // 32 bits in the block, an index everywhere else
    mlir::Value loadStringLength(mlir::Location loc, mlir::Value text)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto length = rewriter.create<LLVM::LoadOp>(loc, th.getI32Type(), getStringLengthPtr(loc, text));
        tagAccess(length.getOperation(), AliasClass::StringLength, compileOptions);
        auto llvmIndexType = tch.convertType(th.getIndexType());
        return llvmIndexType == length.getType() ? (mlir::Value)length
                                                 : (mlir::Value)rewriter.create<LLVM::ZExtOp>(loc, llvmIndexType, length);
    }

    // Are two strings, neither of them null, the same text? `i1 __tslang_string_equals(ptr, ptr)`, internal to the module and
    // inlined: the same string, or as many characters, and those alike, where strcmp was a call for each `case` of a
    // switch (#2443). Of two lengths the longer string ends at the shorter one's: it was made longer and not filled
    // (StringResizeOp), and is its text up to the NUL. Beside a literal being the same string is not asked
    // (`__tslang_text_equals`), which would only make the code longer; beside a short one see TextIs.
    mlir::Value StringsEqual(mlir::Location loc, mlir::Value left, mlir::Value right)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto isShort = [](const std::optional<std::string> &literal) {
            return literal && !literal->empty() && literal->size() <= SHORT_TEXT_LENGTH;
        };
        auto leftLiteral = literalTextOf(left);
        auto rightLiteral = literalTextOf(right);
        if (isShort(rightLiteral))
        {
            return TextIs(loc, left, *rightLiteral);
        }

        if (isShort(leftLiteral))
        {
            return TextIs(loc, right, *leftLiteral);
        }

        auto besideLiteral = leftLiteral || rightLiteral;
        StringRef name = besideLiteral ? "__tslang_text_equals" : "__tslang_string_equals";
        auto boolType = th.getLLVMBoolType();
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            auto ptrType = th.getPtrType();
            OpBuilder::InsertionGuard insertGuard(rewriter);
            auto noLoc = rewriter.getUnknownLoc();
            rewriter.setInsertionPointToStart(parentModule.getBody());
            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(
                compileOptions, rewriter, noLoc, name, th.getFunctionType(boolType, {ptrType, ptrType}), LLVM::Linkage::Internal);
            helper.setPassthroughAttr(rewriter.getStrArrayAttr({"inlinehint", "nounwind"}));
            auto *entryBlock = helper.addEntryBlock(rewriter);
            auto *lengthsBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *textsBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *resultBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end(), boolType, noLoc);

            rewriter.setInsertionPointToStart(entryBlock);
            auto a = entryBlock->getArgument(0);
            auto b = entryBlock->getArgument(1);
            if (besideLiteral)
            {
                rewriter.create<LLVM::BrOp>(noLoc, ValueRange{}, lengthsBlock);
            }
            else
            {
                mlir::Value same = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, a, b);
                rewriter.create<LLVM::CondBrOp>(noLoc, same, resultBlock, ValueRange{same}, lengthsBlock, ValueRange{});
            }

            rewriter.setInsertionPointToStart(lengthsBlock);
            // (the longer one's character at the shorter one's length: that string's own NUL where the lengths are alike)
            auto leftLength = loadStringLength(noLoc, a);
            auto rightLength = loadStringLength(noLoc, b);
            auto isLeftLonger = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::ugt, leftLength, rightLength);
            mlir::Value longer = rewriter.create<LLVM::SelectOp>(noLoc, isLeftLonger, a, b);
            mlir::Value length = rewriter.create<LLVM::SelectOp>(noLoc, isLeftLonger, rightLength, leftLength);
            auto last = rewriter.create<LLVM::GEPOp>(noLoc, ptrType, th.getI8Type(), longer, ValueRange{length});
            auto end = rewriter.create<LLVM::LoadOp>(noLoc, th.getI8Type(), last);
            auto nul = rewriter.create<LLVM::ConstantOp>(noLoc, th.getI8Type(), rewriter.getI8IntegerAttr(0));
            mlir::Value alike = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, end, nul);
            rewriter.create<LLVM::CondBrOp>(noLoc, alike, textsBlock, ValueRange{}, resultBlock, ValueRange{alike});

            rewriter.setInsertionPointToStart(textsBlock);
            mlir::Value equal;
            if (compileOptions.isWasm)
            {
                // WebAssembly's host gives the program its C functions: no other one asked of it
                auto compared =
                    callOrInsertFunction(noLoc, "strcmp", th.getFunctionType(th.getI32Type(), {ptrType, ptrType}), ValueRange{a, b});
                auto zero = rewriter.create<LLVM::ConstantOp>(noLoc, th.getI32Type(), rewriter.getI32IntegerAttr(0));
                equal = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, compared.getResult(), zero);
            }
            else
            {
                equal = TextsOfLengthEqual(noLoc, a, b, length);
            }

            rewriter.create<LLVM::BrOp>(noLoc, ValueRange{equal}, resultBlock);

            rewriter.setInsertionPointToStart(resultBlock);
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{resultBlock->getArgument(0)});
        }

        return rewriter
            .create<LLVM::CallOp>(loc, TypeRange{boolType}, FlatSymbolRefAttr::get(rewriter.getContext(), name), ValueRange{left, right})
            .getResult();
    }

    // Are the first `length` characters of two texts, a NUL after them in both, the same? A text of up to 63 characters
    // by two words, of which the last may go over the first again: a call of memcmp takes longer than that, and longer
    // than the strcmp it replaced, for a key of a Map (#2465)
    mlir::Value TextsOfLengthEqual(mlir::Location noLoc, mlir::Value left, mlir::Value right, mlir::Value length)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto name = "__tslang_texts_equal";
        auto boolType = th.getLLVMBoolType();
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            auto ptrType = th.getPtrType();
            auto lengthType = length.getType();
            OpBuilder::InsertionGuard insertGuard(rewriter);
            rewriter.setInsertionPointToStart(parentModule.getBody());
            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(compileOptions, rewriter, noLoc, name,
                th.getFunctionType(boolType, {ptrType, ptrType, lengthType}), LLVM::Linkage::Internal);
            helper.setPassthroughAttr(rewriter.getStrArrayAttr({"nounwind"}));
            auto *entryBlock = helper.addEntryBlock(rewriter);
            auto a = entryBlock->getArgument(0);
            auto b = entryBlock->getArgument(1);
            auto count = entryBlock->getArgument(2);
            auto constant = [&](int64_t value) -> mlir::Value {
                return rewriter.create<LLVM::ConstantOp>(noLoc, lengthType, rewriter.getIntegerAttr(lengthType, value));
            };
            // the bits in which the words at `offset` differ
            auto differenceAt = [&](mlir::Type wordType, mlir::Value offset) -> mlir::Value {
                auto wordOf = [&](mlir::Value text) -> mlir::Value {
                    auto address = rewriter.create<LLVM::GEPOp>(noLoc, ptrType, th.getI8Type(), text, ValueRange{offset});
                    return rewriter.create<LLVM::LoadOp>(noLoc, wordType, address, /*alignment=*/1);
                };
                return rewriter.create<LLVM::XOrOp>(noLoc, wordOf(a), wordOf(b));
            };
            // `size` characters to twice as many, the NUL one of them; others go to the next block. The short ones
            // first, as most keys are; then 16 to 63 characters by words of 16 and 32 bytes (two vector registers at
            // most each): memcmp's call for a key of 30 characters was a third of a Map's lookup (#2564)
            for (auto size : {8, 4, 16, 32})
            {
                auto *wordsBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
                auto *nextBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
                rewriter.setInsertionPointToEnd(size == 8 ? entryBlock : wordsBlock->getPrevNode());
                auto over = rewriter.create<LLVM::SubOp>(noLoc, count, constant(size - 1));
                auto fits = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::ule, over, constant(size));
                rewriter.create<LLVM::CondBrOp>(noLoc, fits, wordsBlock, nextBlock);

                rewriter.setInsertionPointToStart(wordsBlock);
                auto wordType = rewriter.getIntegerType(size * 8);
                mlir::Value difference = rewriter.create<LLVM::OrOp>(noLoc, differenceAt(wordType, constant(0)), differenceAt(wordType, over));
                auto zero = rewriter.create<LLVM::ConstantOp>(noLoc, wordType, rewriter.getIntegerAttr(wordType, 0));
                mlir::Value equal = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, difference, zero);
                rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{equal});
                rewriter.setInsertionPointToStart(nextBlock);
            }

            auto llvmIndexType = tch.convertType(th.getIndexType());
            mlir::Value size = lengthType == llvmIndexType ? mlir::Value(count) : rewriter.create<LLVM::ZExtOp>(noLoc, llvmIndexType, count);
            auto compared = callOrInsertFunction(noLoc, "memcmp", th.getFunctionType(th.getI32Type(), {ptrType, ptrType, llvmIndexType}),
                                                 ValueRange{a, b, size});
            auto zero = rewriter.create<LLVM::ConstantOp>(noLoc, th.getI32Type(), rewriter.getI32IntegerAttr(0));
            mlir::Value equal = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, compared.getResult(), zero);
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{equal});
        }

        return rewriter
            .create<LLVM::CallOp>(noLoc, TypeRange{boolType}, FlatSymbolRefAttr::get(rewriter.getContext(), name), ValueRange{left, right, length})
            .getResult();
    }

    // Is `text`, not null, the literal of 1 to 15 characters? It is as long at least, and its characters with the NUL
    // after them are the literal's, by the word, two at most (the last may go over the first again). Not the same length:
    // a string made longer (`s.length = 64`) and not filled is the text up to its NUL. In a function of its own, always
    // inlined: less code than a call of memcmp, so that the small function with the test - of what an `any` holds, of a
    // union's `kind` - stays small enough to be inlined too (#2443, #2451).
    static constexpr size_t SHORT_TEXT_LENGTH = 15;

    mlir::Value TextIs(mlir::Location loc, mlir::Value text, StringRef literal)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto boolType = th.getLLVMBoolType();
        auto ptrType = th.getPtrType();
        auto name = "__tslang_text_is." + llvm::toHex(literal, /*LowerCase=*/true);
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            auto noLoc = rewriter.getUnknownLoc();
            rewriter.setInsertionPointToStart(parentModule.getBody());
            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(
                compileOptions, rewriter, noLoc, name, th.getFunctionType(boolType, {ptrType}), LLVM::Linkage::Internal);
            helper.setPassthroughAttr(rewriter.getStrArrayAttr({"alwaysinline", "nounwind"}));
            auto *entryBlock = helper.addEntryBlock(rewriter);
            auto *textBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *resultBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end(), boolType, noLoc);

            rewriter.setInsertionPointToStart(entryBlock);
            auto argument = entryBlock->getArgument(0);
            if (literal.size() == 2)
            {
                // Two characters, the `kind` of many a union: one byte after another up to the NUL, each read only when
                // those before it are the literal's, so the stored length is not asked. LLVM makes one switch over the
                // first byte of the cases of a `switch` (#2467: the length and two words for each case took 13-17% longer
                // than the strcmp it replaced, which LLVM had made this of)
                auto bytes = literal.str();
                bytes.push_back('\0');
                auto falseValue = rewriter.create<LLVM::ConstantOp>(noLoc, boolType, rewriter.getIntegerAttr(boolType, 0));
                auto *block = entryBlock;
                for (size_t index = 0; index < bytes.size(); index++)
                {
                    rewriter.setInsertionPointToEnd(block);
                    mlir::Value address = argument;
                    if (index > 0)
                    {
                        address = rewriter.create<LLVM::GEPOp>(noLoc, ptrType, th.getI8Type(), argument,
                                                               ArrayRef<LLVM::GEPArg>{(int32_t)index});
                    }

                    auto byte = rewriter.create<LLVM::LoadOp>(noLoc, th.getI8Type(), address, /*alignment=*/1);
                    auto expected = rewriter.create<LLVM::ConstantOp>(
                        noLoc, th.getI8Type(), rewriter.getIntegerAttr(th.getI8Type(), mlir::APInt(8, (uint8_t)bytes[index])));
                    mlir::Value same = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, byte, expected);
                    if (index + 1 == bytes.size())
                    {
                        rewriter.create<LLVM::BrOp>(noLoc, ValueRange{same}, resultBlock);
                        break;
                    }

                    // (textBlock is the second byte's; the third gets one of its own)
                    auto *next = index == 0 ? textBlock : rewriter.createBlock(resultBlock);
                    rewriter.setInsertionPointToEnd(block);
                    rewriter.create<LLVM::CondBrOp>(noLoc, same, next, ValueRange{}, resultBlock, ValueRange{falseValue});
                    block = next;
                }
            }
            else
            {
            auto length = loadStringLength(noLoc, argument);
            auto expectedLength =
                rewriter.create<LLVM::ConstantOp>(noLoc, length.getType(), rewriter.getIntegerAttr(length.getType(), literal.size()));
            mlir::Value isAsLong = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::uge, length, expectedLength);
            rewriter.create<LLVM::CondBrOp>(noLoc, isAsLong, textBlock, ValueRange{}, resultBlock, ValueRange{isAsLong});

            rewriter.setInsertionPointToStart(textBlock);
            auto bytes = literal.str();
            bytes.push_back('\0');
            // (one character and its NUL by the byte, as `s[i]` writes them: read as one word, `s[i] == "d"` kept the
            // string it makes in memory)
            auto wordSize = bytes.size() == 2 ? 1 : std::min<size_t>(llvm::bit_floor(bytes.size()), 8);
            auto wordType = rewriter.getIntegerType(wordSize * 8);
            // the bits in which the word at `offset` is another one
            auto difference = [&](size_t offset) -> mlir::Value {
                uint64_t expected = 0;
                for (size_t index = 0; index < wordSize; index++)
                {
                    expected |= (uint64_t)(uint8_t)bytes[offset + index] << (index * 8);
                }

                mlir::Value address = argument;
                if (offset > 0)
                {
                    address = rewriter.create<LLVM::GEPOp>(noLoc, ptrType, th.getI8Type(), argument,
                                                           ArrayRef<LLVM::GEPArg>{(int32_t)offset});
                }

                auto word = rewriter.create<LLVM::LoadOp>(noLoc, wordType, address, /*alignment=*/1);
                auto expectedWord = rewriter.create<LLVM::ConstantOp>(
                    noLoc, wordType, rewriter.getIntegerAttr(wordType, mlir::APInt(wordSize * 8, expected)));
                return rewriter.create<LLVM::XOrOp>(noLoc, word, expectedWord);
            };

            auto different = difference(0);
            if (bytes.size() > wordSize)
            {
                different = rewriter.create<LLVM::OrOp>(noLoc, different, difference(bytes.size() - wordSize));
            }

            auto zero = rewriter.create<LLVM::ConstantOp>(noLoc, wordType, rewriter.getIntegerAttr(wordType, 0));
            mlir::Value isEqual = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, different, zero);
            rewriter.create<LLVM::BrOp>(noLoc, ValueRange{isEqual}, resultBlock);
            }

            rewriter.setInsertionPointToStart(resultBlock);
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{resultBlock->getArgument(0)});
        }

        return rewriter.create<LLVM::CallOp>(loc, TypeRange{boolType}, FlatSymbolRefAttr::get(rewriter.getContext(), name), ValueRange{text})
            .getResult();
    }

    // the text of a string's address that is a literal's (getOrCreateGlobalString)
    std::optional<std::string> literalTextOf(mlir::Value text)
    {
        auto offset = text.getDefiningOp<LLVM::GEPOp>();
        auto address = offset ? offset.getBase().getDefiningOp<LLVM::AddressOfOp>() : LLVM::AddressOfOp();
        auto global = address ? lookupGlobal(op->getParentOfType<ModuleOp>(), address.getGlobalName()) : LLVM::GlobalOp();
        auto block = global && global.getConstant() ? dyn_cast_or_null<mlir::StringAttr>(global.getValueOrNull()) : mlir::StringAttr();
        if (!block || block.getValue().size() <= CompileOptions::heapBlockHeaderBytes)
        {
            return std::nullopt;
        }

        auto indices = offset.getRawConstantIndices();
        if (!offset.getDynamicIndices().empty() || indices.size() != 2 || indices[0] != 0 ||
            indices[1] != CompileOptions::heapBlockHeaderBytes)
        {
            return std::nullopt;
        }

        return block.getValue().drop_front(CompileOptions::heapBlockHeaderBytes).take_until([](char c) { return c == '\0'; }).str();
    }

    // --check-string-length: a call of `void __tslang_check_string_length(ptr)`, internal to the module, which stops the
    // program when the stored length is not the text's
    void checkStringLength(mlir::Location loc, mlir::Value text)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        constexpr auto name = "__tslang_check_string_length";
        auto parentModule = op->getParentOfType<ModuleOp>();
        if (!LLVMGlobalsIndex::lookupOwnSymbolAs<LLVM::LLVMFuncOp>(compileOptions, parentModule, name))
        {
            OpBuilder::InsertionGuard insertGuard(rewriter);
            auto noLoc = rewriter.getUnknownLoc();
            rewriter.setInsertionPointToStart(parentModule.getBody());
            auto helper = LLVMGlobalsIndex::createSymbol<LLVM::LLVMFuncOp>(
                compileOptions, rewriter, noLoc, name, th.getFunctionType(th.getVoidType(), {th.getPtrType()}), LLVM::Linkage::Internal);
            auto *entryBlock = helper.addEntryBlock(rewriter);
            auto *wrongBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
            auto *rightBlock = rewriter.createBlock(&helper.getBody(), helper.getBody().end());

            rewriter.setInsertionPointToStart(entryBlock);
            auto argument = entryBlock->getArgument(0);
            auto stored = loadStringLength(noLoc, argument);
            auto right = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, stored, measureText(noLoc, argument));
            rewriter.create<LLVM::CondBrOp>(noLoc, right, rightBlock, wrongBlock);

            rewriter.setInsertionPointToStart(wrongBlock);
            rewriter.create<LLVM::Trap>(noLoc);
            rewriter.create<LLVM::UnreachableOp>(noLoc);

            // ...and when a hash is kept after the text (StringHash.h) that is not the text's: one stored wrongly, or
            // what was in the memory of a string made without room for it
            rewriter.setInsertionPointToStart(rightBlock);
            // (the steps of ts_stringhash::of)
            auto i32Type = th.getI32Type();
            auto i64Type = rewriter.getI64Type();
            auto number = [&](uint64_t value) -> mlir::Value {
                return rewriter.create<LLVM::ConstantOp>(noLoc, i64Type, rewriter.getI64IntegerAttr(static_cast<int64_t>(value)));
            };
            auto addOf = [&](mlir::Value left, mlir::Value right) -> mlir::Value {
                return rewriter.create<LLVM::AddOp>(noLoc, i64Type, ValueRange{left, right});
            };
            auto orOf = [&](mlir::Value left, mlir::Value right) -> mlir::Value {
                return rewriter.create<LLVM::OrOp>(noLoc, i64Type, ValueRange{left, right});
            };
            auto andOf = [&](mlir::Value left, mlir::Value right) -> mlir::Value {
                return rewriter.create<LLVM::AndOp>(noLoc, i64Type, ValueRange{left, right});
            };
            auto xorOf = [&](mlir::Value left, mlir::Value right) -> mlir::Value {
                return rewriter.create<LLVM::XOrOp>(noLoc, i64Type, ValueRange{left, right});
            };
            auto mulOf = [&](mlir::Value left, mlir::Value right) -> mlir::Value {
                return rewriter.create<LLVM::MulOp>(noLoc, i64Type, ValueRange{left, right});
            };
            auto up = [&](mlir::Value left, uint64_t bits) -> mlir::Value {
                return rewriter.create<LLVM::ShlOp>(noLoc, i64Type, ValueRange{left, number(bits)});
            };
            auto down = [&](mlir::Value left, uint64_t bits) -> mlir::Value {
                return rewriter.create<LLVM::LShrOp>(noLoc, i64Type, ValueRange{left, number(bits)});
            };
            auto less = [&](mlir::Value left, mlir::Value right) -> mlir::Value {
                return rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::ult, left, right);
            };
            auto read = [&](mlir::Value offset, unsigned bits) -> mlir::Value {
                auto type = rewriter.getIntegerType(bits);
                mlir::Value from = rewriter.create<LLVM::GEPOp>(noLoc, th.getPtrType(), th.getI8Type(), argument, ValueRange{offset});
                mlir::Value value = rewriter.create<LLVM::LoadOp>(noLoc, type, from, /*alignment=*/1);
                return bits == 64 ? value : (mlir::Value)rewriter.create<LLVM::ZExtOp>(noLoc, i64Type, value);
            };
            const uint64_t factor = 0x9E3779B97F4A7C15ull;
            auto step = [&](mlir::Value hash, mlir::Value word) -> mlir::Value {
                auto mixed = mulOf(xorOf(hash, word), number(factor));
                return xorOf(mixed, down(mixed, 32));
            };
            auto addBlock = [&](unsigned arguments) {
                auto *block = rewriter.createBlock(&helper.getBody(), helper.getBody().end());
                for (unsigned index = 0; index < arguments; index++) block->addArgument(i64Type, noLoc);
                return block;
            };
            auto *okBlock = addBlock(0);
            auto *hashed = addBlock(0);
            auto *words = addBlock(2);
            auto *word = addBlock(0);
            auto *rest = addBlock(0);
            auto *some = addBlock(0);
            auto *four = addBlock(0);
            auto *few = addBlock(0);
            auto *last = addBlock(1);
            auto *compare = addBlock(1);

            rewriter.setInsertionPointToEnd(rightBlock);
            mlir::Value length32 = rewriter.create<LLVM::LoadOp>(noLoc, i32Type, getStringLengthPtr(noLoc, argument));
            mlir::Value kept = rewriter.create<LLVM::LoadOp>(noLoc, i32Type, getStringHashPtr(noLoc, argument, length32), /*alignment=*/4);
            mlir::Value zero32 = rewriter.create<LLVM::ConstantOp>(noLoc, i32Type, rewriter.getI32IntegerAttr(0));
            auto none = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, kept, zero32);
            rewriter.create<LLVM::CondBrOp>(noLoc, none, okBlock, hashed);

            rewriter.setInsertionPointToEnd(okBlock);
            rewriter.create<LLVM::ReturnOp>(noLoc, ValueRange{});

            rewriter.setInsertionPointToEnd(hashed);
            mlir::Value size = rewriter.create<LLVM::ZExtOp>(noLoc, i64Type, length32);
            mlir::Value wholeWords = andOf(size, number(~7ull));
            mlir::Value left = andOf(size, number(7));
            rewriter.create<LLVM::BrOp>(noLoc, ValueRange{number(0), xorOf(number(0xCBF29CE484222325ull), mulOf(size, number(factor)))}, words);

            rewriter.setInsertionPointToEnd(words);
            mlir::Value at = words->getArgument(0);
            mlir::Value sofar = words->getArgument(1);
            rewriter.create<LLVM::CondBrOp>(noLoc, less(at, wholeWords), word, rest);

            rewriter.setInsertionPointToEnd(word);
            rewriter.create<LLVM::BrOp>(noLoc, ValueRange{addOf(at, number(8)), step(sofar, read(at, 64))}, words);

            rewriter.setInsertionPointToEnd(rest);
            rewriter.create<LLVM::CondBrOp>(noLoc, less(number(0), left), some, ValueRange{}, compare, ValueRange{sofar});

            rewriter.setInsertionPointToEnd(some);
            rewriter.create<LLVM::CondBrOp>(noLoc, less(left, number(4)), few, four);

            rewriter.setInsertionPointToEnd(four);
            rewriter.create<LLVM::BrOp>(noLoc, ValueRange{orOf(read(at, 32), up(read(addOf(size, number(~3ull)), 32), 32))}, last);

            rewriter.setInsertionPointToEnd(few);
            rewriter.create<LLVM::BrOp>(noLoc,
                                        ValueRange{orOf(orOf(up(read(at, 8), 16), up(read(addOf(at, down(left, 1)), 8), 8)),
                                                        read(addOf(size, number(~0ull)), 8))},
                                        last);

            rewriter.setInsertionPointToEnd(last);
            rewriter.create<LLVM::BrOp>(noLoc, ValueRange{step(sofar, last->getArgument(0))}, compare);

            rewriter.setInsertionPointToEnd(compare);
            mlir::Value hash = rewriter.create<LLVM::TruncOp>(noLoc, i32Type, compare->getArgument(0));
            auto isZero = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, hash, zero32);
            mlir::Value one32 = rewriter.create<LLVM::ConstantOp>(noLoc, i32Type, rewriter.getI32IntegerAttr(1));
            hash = rewriter.create<LLVM::SelectOp>(noLoc, isZero, one32, hash);
            auto same = rewriter.create<LLVM::ICmpOp>(noLoc, LLVM::ICmpPredicate::eq, hash, kept);
            rewriter.create<LLVM::CondBrOp>(noLoc, same, okBlock, wrongBlock);
        }

        rewriter.create<LLVM::CallOp>(loc, TypeRange{}, FlatSymbolRefAttr::get(rewriter.getContext(), name), ValueRange{text});
    }

    void setStringLength(mlir::Location loc, mlir::Value text, mlir::Value length)
    {
        TypeHelper th(rewriter);
        mlir::Value stored = length.getType() == th.getI32Type()
                                 ? length
                                 : (mlir::Value)rewriter.create<LLVM::TruncOp>(loc, th.getI32Type(), length);
        auto store = rewriter.create<LLVM::StoreOp>(loc, stored, getStringLengthPtr(loc, text));
        tagAccess(store.getOperation(), AliasClass::StringLength, compileOptions);

        // a text of this length has no hash yet (StringHash.h)
        auto noHash = rewriter.create<LLVM::StoreOp>(
            loc, rewriter.create<LLVM::ConstantOp>(loc, th.getI32Type(), rewriter.getI32IntegerAttr(0)),
            getStringHashPtr(loc, text, stored), /*alignment=*/4);
        // (so the length just stored is still known after it)
        tagAccess(noHash.getOperation(), AliasClass::StringHash, compileOptions);
    }

    // the length of C's text, or of a string's that was just written by a C function
    mlir::Value measureText(mlir::Location loc, mlir::Value text)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);
        auto strlenFuncOp =
            getOrInsertFunction("strlen", th.getFunctionType(tch.convertType(th.getIndexType()), {th.getPtrType()}));
        return rewriter.create<LLVM::CallOp>(loc, strlenFuncOp, ValueRange{text}).getResult();
    }

    mlir::Value Alloca(mlir::Type elementType, int count, bool inalloca = false)
    {
        auto location = op->getLoc();

        mlir::OpBuilder::InsertionGuard insertGuard(rewriter);

        // put all allocs at 'func' top
        auto parentFuncOp = op->getParentOfType<LLVM::LLVMFuncOp>();
        if (parentFuncOp)
        {
            // if inside function (not in global op)
            rewriter.setInsertionPoint(&parentFuncOp.getBody().front().front());
        }

        CodeLogicHelper clh(op, rewriter);
        TypeHelper th(rewriter);
        auto allocated = rewriter.create<LLVM::AllocaOp>(location, th.getPtrType(), elementType, clh.createI32ConstantOf(count), inalloca);
        return allocated;
    }

    // A promoted object (docs/superpowers/specs/2026-10-18-stack-promotion-design.md section 6):
    // a block in the function's frame laid out exactly as a heap block - the header word, then the
    // payload - so everything that reads a header reads one. The header is HEAP_BLOCK_IMMORTAL, so
    // no retain, release or destroy ever counts or frees it. The slot is in the entry block; it is
    // initialised here, at the allocation, so a loop gets a fresh object every iteration, as `new`
    // gives it. Returns the payload pointer, as MemoryAlloc does.
    mlir::Value StackBlockAlloc(mlir::Type llvmStorageType)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();
        auto llvmIndexType = tch.convertType(th.getIndexType());

        // packed: the payload starts right after the header word, where a heap block's does
        auto wordType = getHeapBlockWordType();
        auto blockType = LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {wordType, llvmStorageType},
                                                          /*isPacked=*/true);
        auto blockPtr = Alloca(blockType, 1);
        // what malloc guarantees a heap block, so the payload's alignment is the same as on the heap
        cast<LLVM::AllocaOp>(blockPtr.getDefiningOp()).setAlignment(2 * CompileOptions::heapBlockHeaderBytes);

        rewriter.create<LLVM::StoreOp>(
            loc, rewriter.create<LLVM::ConstantOp>(loc, wordType, rewriter.getIntegerAttr(wordType, HEAP_BLOCK_IMMORTAL)),
            blockPtr);
        auto payloadPtr = getPayloadPtrFromBlockPtr(loc, blockPtr, llvmIndexType);
        rewriter.create<LLVM::StoreOp>(loc, rewriter.create<LLVM::ZeroOp>(loc, llvmStorageType), payloadPtr);
        return payloadPtr;
    }

    mlir::Value Alloca(mlir::Type elementType, mlir::Value count, bool inalloca = false)
    {
        auto location = op->getLoc();
        CodeLogicHelper clh(op, rewriter);
        TypeHelper th(rewriter);
        auto allocated = rewriter.create<LLVM::AllocaOp>(location, th.getPtrType(), elementType, count, inalloca);
        return allocated;
    }

    // === Heap block header (memory-model groundwork) ===
    //
    // Every heap block allocated through _MemoryAlloc reserves a header of eight bytes, a string's
    // length and the count (Defines.h, HEAP_BLOCK_IMMORTAL), and the pointer handed back to the rest
    // of the compiler addresses the payload just past it. Under GC the count is never read. Keeping
    // the layout identical in both memory models is what makes a GC-built module and an
    // RC-built module safe to link together; see docs/reference-counting-evaluation.md,
    // sections 4 and 9.1.
    //
    // This covers every heap block that the compiler still emits, class instances included.
    // The one path it would not have covered - GC_malloc_explicitly_typed, whose Boehm type
    // descriptor indexes bits relative to the object base and so could not tolerate the base
    // moving - sits behind ENABLE_TYPED_GC and was retired in §9.2, before the header existed.
    unsigned getHeapBlockHeaderSize()
    {
        return CompileOptions::heapBlockHeaderBytes;
    }

    // the integer that fills the whole header in a static block's layout: all ones for
    // HEAP_BLOCK_IMMORTAL (the length half is a string's alone, and strings are not made with it)
    mlir::Type getHeapBlockWordType()
    {
        return rewriter.getIntegerType(getHeapBlockHeaderSize() * 8);
    }

    mlir::Value createHeapBlockHeaderSizeConstant(mlir::Location loc, mlir::Type llvmIndexType, bool negated = false)
    {
        auto bytes = static_cast<int64_t>(getHeapBlockHeaderSize());
        return rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType,
                                                 rewriter.getIntegerAttr(llvmIndexType, negated ? -bytes : bytes));
    }

    // the header word of the block `payloadPtr` addresses, an i32: the count, right in front of the payload
    mlir::Value getCountPtr(mlir::Location loc, mlir::Value payloadPtr)
    {
        TypeHelper th(rewriter);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), payloadPtr,
                                            ArrayRef<LLVM::GEPArg>{-CompileOptions::heapBlockCountBytes});
    }

    void storeCount(mlir::Location loc, mlir::Value payloadPtr, int32_t count)
    {
        TypeHelper th(rewriter);
        rewriter.create<LLVM::StoreOp>(
            loc, rewriter.create<LLVM::ConstantOp>(loc, th.getI32Type(), rewriter.getI32IntegerAttr(count)),
            getCountPtr(loc, payloadPtr));
    }

    // payload = block + headerSize
    mlir::Value getPayloadPtrFromBlockPtr(mlir::Location loc, mlir::Value blockPtr, mlir::Type llvmIndexType)
    {
        TypeHelper th(rewriter);
        auto offset = createHeapBlockHeaderSizeConstant(loc, llvmIndexType);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), blockPtr, ValueRange{offset});
    }

    // block = payload - headerSize
    mlir::Value getBlockPtrFromPayloadPtr(mlir::Location loc, mlir::Value payloadPtr, mlir::Type llvmIndexType)
    {
        TypeHelper th(rewriter);
        auto offset = createHeapBlockHeaderSizeConstant(loc, llvmIndexType, /*negated=*/true);
        return rewriter.create<LLVM::GEPOp>(loc, th.getPtrType(), th.getI8Type(), payloadPtr, ValueRange{offset});
    }

    template <typename T> mlir::Value _MemoryAlloc(mlir::Value sizeOfAlloc, MemoryAllocSet memAllocMode)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto loc = op->getLoc();

        // A zeroed block is asked for as `calloc`, not as `malloc` followed by a zero-fill, and
        // that is not cosmetic. LLVM recognises the pair and rewrites it into `calloc` itself -
        // DeadStoreElimination's tryFoldIntoCalloc - and it builds the replacement call without
        // carrying the original's operand bundles over. A pair sitting inside a Win64 catch
        // funclet therefore loses its `funclet` bundle, WinEHPrepare stops seeing those
        // instructions as part of the funclet, and the handler is emitted as a bare prologue
        // with no body and no catchret: it faults the moment it runs. `new` inside a `catch`
        // was enough to hit it. Asking for calloc outright leaves nothing for that fold to
        // rewrite. Only `gc` was ever safe here, and by accident - GCPass deletes the zero-fill,
        // so the pattern never survived to LLVM. See §9.28.
        //
        // The wasm allocator fork has no `ts_calloc`, and no Win64 funclets either, so it keeps
        // the two-step form.
        auto zeroing = memAllocMode == MemoryAllocSet::Zero;
        auto useCalloc = zeroing && !compileOptions.isWasm;

        auto i8PtrTy = th.getPtrType();
        auto mallocFuncOp = useCalloc
            ? getOrInsertFunction("calloc", th.getFunctionType(i8PtrTy, {llvmIndexType, llvmIndexType}))
            : getOrInsertFunction(compileOptions.isWasm ? "ts_malloc" : "malloc",
                                  th.getFunctionType(i8PtrTy, {llvmIndexType}));

        auto effectiveSize = sizeOfAlloc;

        if (effectiveSize.getType() != th.getIndexType() && effectiveSize.getType() != llvmIndexType)
        {
            effectiveSize = castLogic<int>(effectiveSize, th.getIndexType(), op, rewriter, tch, compileOptions);
        }

        if (effectiveSize.getType() == th.getIndexType())
        {
            effectiveSize = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, effectiveSize);
        }

        // reserve the block header in front of the payload
        auto headerSizeValue = createHeapBlockHeaderSizeConstant(loc, llvmIndexType);
        mlir::Value paddedSize = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{effectiveSize, headerSizeValue});
        // --sanitize=address: one byte more, so that an empty payload (an empty array's data) is not addressed one
        // past its block's end - LeakSanitizer takes no such pointer as reaching the block, and an empty array a
        // global still held at exit was reported as a leak of its block (USER RULING 2026-11-30)
        if (compileOptions.sanitizeAddress)
        {
            auto one = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 1));
            paddedSize = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{paddedSize, one});
        }

        mlir::Value blockPtr;
        if (useCalloc)
        {
            auto oneValue =
                rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 1));
            blockPtr = rewriter.create<LLVM::CallOp>(loc, mallocFuncOp, ValueRange{oneValue, paddedSize}).getResult();
        }
        else
        {
            auto callResults = rewriter.create<LLVM::CallOp>(loc, mallocFuncOp, ValueRange{paddedSize});
            if (memAllocMode == MemoryAllocSet::Atomic)
            {
                callResults->setAttr("mode", rewriter.getStringAttr("atomic"));
            }

            blockPtr = callResults.getResult();

            if (zeroing)
            {
                // wasm only, per useCalloc above. Zero the whole block, header included, rather
                // than just the payload, so the destination stays the allocation call itself -
                // which is what GCPass's redundant-zero-fill check matches on.
                //
                // The intrinsic rather than a call to `memset`: `ts_malloc` is not a name LLVM
                // recognises, so the calloc fold described above cannot reach this pair, but the
                // intrinsic is the form LLVM converts a memset call into at -O1 anyway and the
                // one this code always meant to emit.
                auto const0 = rewriter.create<LLVM::ConstantOp>(loc, th.getI8Type(), rewriter.getI8IntegerAttr(0));
                rewriter.create<LLVM::MemsetOp>(loc, blockPtr, const0, paddedSize, /*isVolatile=*/false);
            }
        }

        auto payloadPtr = getPayloadPtrFromBlockPtr(loc, blockPtr, llvmIndexType);
        if (compileOptions.tracksOwnership())
        {
            // The block starts *unowned*. Whoever first takes it - a local's declaration, a
            // field or element store, a literal capturing it, a push - is what brings the count
            // to one, and that owner's release is what takes it back to zero and frees it.
            //
            // It was born at one until §9.24: the reference an allocation came with was never
            // consumed, so every count sat one above the truth and nothing was ever freed. That
            // was deliberate while the insertion points were being built one at a time, because
            // it made a missing retain an inert leak rather than a premature free. All of them
            // are in place now (§9.19 through §9.23), so the slack comes out here.
            //
            // Being born at zero also gives the remaining mistakes a benign shape at the
            // boundary: a release of a block nobody ever took underflows to all-ones, which is
            // HEAP_BLOCK_IMMORTAL, so the block leaks instead of being freed out from under a
            // live reference.
            //
            // Under `-mm=own` there is no count, and the same 0 only says "mortal": the free path
            // reads the word to skip immortal blocks, and a native `malloc` block's header is
            // otherwise whatever the allocator left there (the zeroing above is wasm only).
            //
            // Written after the zeroing above, which covers the header along with the payload.
            // Only under `-mm=rc` and `-mm=own` -- under `gc` nothing reads the word, and a store
            // per allocation on the hot path is not worth paying for dead code.
            storeCount(loc, payloadPtr, 0);
        }

        return payloadPtr;
    }

    template <typename T> mlir::Value _MemoryRealloc(mlir::Value ptrValue, mlir::Value sizeOfAlloc)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();

        auto i8PtrTy = th.getPtrType();
        assert (ptrValue.getType() == i8PtrTy);

        auto llvmIndexType = tch.convertType(th.getIndexType());

        auto mallocFuncOp = getOrInsertFunction(
            compileOptions.isWasm ? "ts_realloc" : "realloc", 
            th.getFunctionType(i8PtrTy, {i8PtrTy, llvmIndexType}));

        auto effectiveSize = sizeOfAlloc;
        if (effectiveSize.getType() != th.getIndexType() && effectiveSize.getType() != llvmIndexType)
        {
            effectiveSize = castLogic<int>(effectiveSize, th.getIndexType(), op, rewriter, tch, compileOptions);
        }

        if (effectiveSize.getType() == th.getIndexType())
        {
            effectiveSize = rewriter.create<mlir_ts::DialectCastOp>(loc, llvmIndexType, effectiveSize);
        }

        // the incoming pointer addresses the payload; realloc must see the block base, and the
        // block must stay large enough for the header it carries
        auto headerSizeValue = createHeapBlockHeaderSizeConstant(loc, llvmIndexType);
        mlir::Value paddedSize = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{effectiveSize, headerSizeValue});
        // --sanitize=address: one byte more, so that an empty payload (an empty array's data) is not addressed one
        // past its block's end - LeakSanitizer takes no such pointer as reaching the block, and an empty array a
        // global still held at exit was reported as a leak of its block (USER RULING 2026-11-30)
        if (compileOptions.sanitizeAddress)
        {
            auto one = rewriter.create<LLVM::ConstantOp>(loc, llvmIndexType, rewriter.getIntegerAttr(llvmIndexType, 1));
            paddedSize = rewriter.create<LLVM::AddOp>(loc, llvmIndexType, ValueRange{paddedSize, one});
        }
        // A null payload has no block: an empty array's data (a header with data = null) is
        // reallocated by its first push, and realloc(NULL, n) - GC_realloc's too - is malloc(n)
        auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, i8PtrTy);
        auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, ptrValue, nullPtr);
        mlir::Value blockPtrValue = rewriter.create<LLVM::SelectOp>(
            loc, isNull, nullPtr, getBlockPtrFromPayloadPtr(loc, ptrValue, llvmIndexType));

        auto callResults = rewriter.create<LLVM::CallOp>(loc, mallocFuncOp, ValueRange{blockPtrValue, paddedSize});
        auto newPayloadPtr = getPayloadPtrFromBlockPtr(loc, callResults.getResult(), llvmIndexType);
        if (compileOptions.tracksOwnership())
        {
            // a block that was just made - only an empty array's data reaches here with null - gets
            // the header's reference under rc (ArrayLayout::make), and otherwise the word an
            // allocation is born with (_MemoryAlloc)
            // The whole 8-byte header at once, the count in its upper half (every target is little-endian): the next
            // realloc copies the header with one load, and a store of the count alone could not be forwarded to it -
            // each growth waited about 4 ns (#2438)
            static_assert(CompileOptions::heapBlockHeaderBytes == 8 && CompileOptions::heapBlockCountBytes == 4);
            auto headerPtr = rewriter.create<LLVM::GEPOp>(loc, i8PtrTy, th.getI8Type(), newPayloadPtr,
                                                          ArrayRef<LLVM::GEPArg>{-CompileOptions::heapBlockHeaderBytes});
            auto header = rewriter.create<LLVM::LoadOp>(loc, th.getI64Type(), headerPtr, /*alignment=*/4);
            auto bornHeader = rewriter.create<LLVM::ConstantOp>(
                loc, th.getI64Type(), rewriter.getI64IntegerAttr(compileOptions.isRefCounted() ? int64_t(1) << 32 : 0));
            rewriter.create<LLVM::StoreOp>(
                loc, rewriter.create<LLVM::SelectOp>(loc, isNull, bornHeader, header), headerPtr, /*alignment=*/4);
        }

        return newPayloadPtr;
    }

    template <typename T> mlir::LogicalResult _MemoryFree(mlir::Value ptrValue)
    {
        TypeHelper th(rewriter);
        TypeConverterHelper tch(typeConverter);

        auto loc = op->getLoc();

        auto i8PtrTy = th.getPtrType();

        auto freeFuncOp = getOrInsertFunction(
            compileOptions.isWasm ? "ts_free" : "free", 
            th.getFunctionType(th.getVoidType(), {i8PtrTy}));

        auto casted = rewriter.create<LLVM::BitcastOp>(loc, i8PtrTy, ptrValue);

        // the incoming pointer addresses the payload; free must see the block base. A null
        // payload - an empty array's data - has no block, and free(NULL) does nothing
        auto llvmIndexType = tch.convertType(th.getIndexType());
        auto nullPtr = rewriter.create<LLVM::ZeroOp>(loc, i8PtrTy);
        auto isNull = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, casted, nullPtr);
        mlir::Value blockPtrValue = rewriter.create<LLVM::SelectOp>(
            loc, isNull, nullPtr, getBlockPtrFromPayloadPtr(loc, casted, llvmIndexType));

        rewriter.create<LLVM::CallOp>(loc, freeFuncOp, ValueRange{blockPtrValue});

        return mlir::success();
    }
};

} // namespace typescript

#endif // MLIR_TYPESCRIPT_LOWERTOLLVMLOGIC_LLVMCODEHELPERWRAP_H_
