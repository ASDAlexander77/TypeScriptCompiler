#ifndef MLIR_TYPESCRIPT_MLIRGENSTORE_H_
#define MLIR_TYPESCRIPT_MLIRGENSTORE_H_

#include "TypeScript/DOM.h"
#include "TypeScript/Defines.h"
#include "TypeScript/MLIRLogic/MLIRHelper.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <deque>
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "mlir"

using namespace ::typescript;
using namespace ts;
namespace mlir_ts = mlir::typescript;

struct NamespaceInfo;
using NamespaceInfo_TypePtr = std::shared_ptr<NamespaceInfo>;

struct GenericFunctionInfo
{
  public:
    using TypePtr = std::shared_ptr<GenericFunctionInfo>;

    mlir::StringRef name;

    NamespaceInfo_TypePtr elementNamespace;

    llvm::SmallVector<TypeParameterDOM::TypePtr> typeParams;

    FunctionLikeDeclarationBase functionDeclaration;

    FunctionPrototypeDOM::TypePtr funcOp;

    mlir_ts::FunctionType funcType;

    llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;

    mlir::Type thisType;
    mlir_ts::ClassType thisClassType;

    SourceFile sourceFile;
    // the text its code is in: not sourceFile for one declared from the text a module's object keeps
    SourceFile writtenIn;
    StringRef fileName;

    // the instances being generated, by full name: a call of one of them from its own body (or from an
    // instance it calls) is recursion and takes its type; any other instance can still be made then
    llvm::StringSet<> processing;
    // instances called from their own bodies before their types were known (a return type found from the body)
    llvm::StringSet<> calledBeforeTyped;
    bool processed = false;

    // declared inside a function, whose locals its body may read; otherwise an instantiation sees no
    // local of the function it is instantiated from (MLIRGenImpl::isolateGeneratedBodies)
    bool declaredInFunction = false;

    GenericFunctionInfo() = default;
};

enum class VariableType
{
    Const,
    Let,
    Var,
    ConstRef,
    External
};

enum class VariableScope
{
    Local,
    Global
};

enum class Select: int
{
    NotSet = -1, 
    Any = 0, 	        //The linker may choose any COMDAT.
    ExactMatch = 1,     //The data referenced by the COMDAT must be the same.
    Largest = 2, 	    //The linker will choose the largest COMDAT.
    NoDeduplicate = 3,  //No deduplication is performed.
    SameSize = 4, 	    //The data referenced by the COMDAT must be the same size.
};

struct VariableClass
{
    VariableClass() : type{VariableType::Const}, isExport{false}, isImport{false}, isDynamicImport{false}, isPublic{false}, isUsing{false}, isAppendingLinkage{false}, comdat{Select::NotSet}, isUsed{false}, atomic{false}, ordering{0}, syncscope{StringRef()}, isVolatile{false}, nonTemporal{false}, invariant{false}, isBoxed{false}
    {
    }

    VariableClass(VariableType type_) : type{type_}, isExport{false}, isImport{false}, isDynamicImport{false}, isPublic{false}, isUsing{false}, isAppendingLinkage{false}, comdat{Select::NotSet}, isUsed{false}, atomic{false}, ordering{0}, syncscope{StringRef()}, isVolatile{false}, nonTemporal{false}, invariant{false}, isBoxed{false}
    {
    }

    VariableType type;
    bool isExport;
    bool isImport;
    bool isDynamicImport;
    bool isPublic;
    bool isUsing;
    bool isAppendingLinkage;
    Select comdat;
    bool isUsed;
    bool atomic; // atomic
    int ordering; // atomic ordering
    StringRef syncscope; // atomic syncscope
    bool isVolatile;
    bool nonTemporal;
    bool invariant;
    // @dllimport declaration-only marker: the exported symbol's storage is a
    // single boxed pointer to the real data, not the data inline - see
    // DeclarationPrinter.cpp's printVariableDeclaration and
    // MLIRGenVariables.cpp's isDynamicImport load branch.
    bool isBoxed;
    // @dllname: exported symbol name, empty when the variable keeps its own name
    StringRef dllName;
    // a module `const` the root's code stores once (WRITTEN_ONCE_GLOBAL_ATTR_NAME)
    bool writtenOnce = false;
    // the function of a library loaded at run time, found by its name: the plain function it is there
    bool importedFunction = false;
    // the source says `const`, whatever kind of variable it is made (a const whose field a function writes is a `let`)
    bool declaredConst = false;
    // a name of a `let` or `const` pattern, made a `var` for the function that fills it: its block's all the same
    bool blockScoped = false;

    bool isOfBlock() const
    {
        return type != VariableType::Var || blockScoped;
    }
    // an exported module `const`, stored as a `let` (a global other modules read): never assigned, so it keeps the
    // string literal type it is given (`export const KA = "a"` is `"a"`, as in TypeScript)
    bool exportedConst = false;

    inline VariableClass& operator=(VariableType type_) { type = type_; return *this; }

    inline bool operator==(VariableType type_) const { return type == type_; }
};

struct StaticFieldInfo
{
    mlir::Attribute id;
    mlir::Type type;
    mlir::StringRef globalVariableName;
    int virtualIndex;
    mlir_ts::AccessLevel accessLevel;
};

// what we know about a registered function; deliberately not the FuncOp itself -
// discovery-pass ops are erased with the discovery module, so cached op handles dangle.
// Resolve a live op through theModule.lookupSymbol when one is actually needed.
struct FunctionEntry
{
    std::string name;
    mlir_ts::FunctionType funcType;
    // @dllname: exported symbol name, empty when the function keeps name
    std::string dllName;

    explicit operator bool() const
    {
        return static_cast<bool>(funcType);
    }
};

struct MethodInfo
{
    // TODO: convert to attribute as fields
    std::string name;
    mlir_ts::FunctionType funcType;
    // symbol name of the function implementing the method (see FunctionEntry note)
    std::string funcName;
    bool isStatic;
    bool isVirtual;
    bool isAbstract;
    int virtualIndex;
    int orderWeight;
    mlir_ts::AccessLevel accessLevel;
    // @dllname: exported symbol name, empty when the method keeps funcName
    std::string dllName;
    // A @cpp method returning a C++ record: the type it is declared with (funcType is the
    // one its slot is called with, the hidden result pointer added, see
    // mlirGenClassCppVTableHiddenReturn); null for any other method.
    mlir_ts::FunctionType declaredFuncType;
    // @cppnontrivial: the C++ record a @cpp method returns has a destructor or a copy
    // constructor, which decides how the Itanium ABI returns it
    bool cppNonTrivialReturn = false;
    // @slot(N): the vtable slot of a @cpp method, -1 without @slot (a non-virtual method, or
    // one overriding a base class's slot by name)
    int cppSlot = -1;
    // @destructor: the C++ virtual destructor of a @cpp class, which can't be called
    bool isCppDestructor = false;
    // @final: no subclass may override it, so a call of it runs this very method (TSLANG 48)
    bool isFinal = false;
    // a slot of a @cpp class's vtable that no method names (ClassInfo::getVirtualTable)
    bool isCppSlotGap = false;
    // `@keeps`, `@borrows`, `@lends` (OWN_DECLARED_KEEPS_ATTR_NAME): argument indices, `this` 0, for
    // the declaration an importer re-parses; `@lends` names one, or several for a borrowing record
    // (own spec 32), as a mask of argument indices
    std::vector<int32_t> ownKeeps;
    std::vector<int32_t> ownBorrows;
    uint64_t ownLendsMask = 0;
    // `@record` (OWN_DECLARED_RECORD_ATTR_NAME): what `@lends` names, the result is a record of
    bool ownRecord = false;
    // the result is `this`, the object itself (OWN_DECLARED_RETURNS_THIS_ATTR_NAME, own spec 78)
    bool ownReturnsThis = false;
    // `@immortalizes` (OWN_DECLARED_IMMORTALIZES_ATTR_NAME), as a mask like `@lends`'s, of 32 bits
    uint32_t ownImmortalizesMask = 0;
};

struct GenericMethodInfo
{
    std::string name;
    // TODO: review usage of funcType (it is inside FunctionPrototypeDOM already)
    mlir_ts::FunctionType funcType;
    FunctionPrototypeDOM::TypePtr funcProto;
    bool isStatic;
    mlir_ts::AccessLevel accessLevel;
};

struct VirtualMethodOrInterfaceVTableInfo
{
    VirtualMethodOrInterfaceVTableInfo(MethodInfo methodInfo_, bool isInterfaceVTable_) : methodInfo(methodInfo_), isStaticField(false), isInterfaceVTable(isInterfaceVTable_)
    {
    }

    VirtualMethodOrInterfaceVTableInfo(StaticFieldInfo staticFieldInfo_, bool isInterfaceVTable_) : staticFieldInfo(staticFieldInfo_), isStaticField(true), isInterfaceVTable(isInterfaceVTable_)
    {
    }

    MethodInfo methodInfo;
    StaticFieldInfo staticFieldInfo;
    bool isStaticField;
    bool isInterfaceVTable;
    // the slot of the class's member table (CLASS_VTABLE_MEMBERS_SLOT): an opaque pointer, as an
    // interface's vtable is (isInterfaceVTable is set too), named MEMBERS_NAME
    bool isMembersTable = false;
    // A method's slot: the type of the method that made it, which every call through it is made with
    // (a call through the class that declared it). An override of another arity has a slot of its own,
    // and this one then holds a thunk of this type calling it (adaptTo): called with the arguments the
    // slot's type says, the override would read them where it does not expect them, and wasm's
    // call_indirect traps on the signature.
    mlir_ts::FunctionType slotType;
    // the override's own type when the slot holds a thunk calling it (methodInfo.funcName); null otherwise
    mlir_ts::FunctionType adaptTo;
    // ...and its name, where its result is not the slot's: the thunk calls it by name, and casts what it gives (#3090)
    std::string convertedName;
};

struct AccessorInfo
{
    std::string name;
    FunctionEntry get;
    FunctionEntry set;
    bool isStatic;
    bool isVirtual;
    bool isAbstract;
    mlir_ts::AccessLevel getAccessLevel;
    mlir_ts::AccessLevel setAccessLevel;
};

struct IndexInfo
{
    mlir_ts::FunctionType indexSignature;
    FunctionEntry get;
    FunctionEntry set;
    mlir_ts::AccessLevel getAccessLevel;
    mlir_ts::AccessLevel setAccessLevel;
};

struct InterfaceFieldInfo
{
    mlir::Attribute id;
    mlir::Type type;
    bool isConditional;
    int interfacePosIndex;
    int virtualIndex;
    // `interface X extends P { a: number }` of an inherited `a: string | number`: what a read of it is. `type` is the inherited
    // one, as the object holds it: the object is given as a P too (#1595)
    mlir::Type narrowedType = {};
};

struct InterfaceMethodInfo
{
    std::string name;
    mlir_ts::FunctionType funcType;
    bool isConditional;
    int interfacePosIndex;
    int virtualIndex;
    // a generic method (`map<T>(x: T): T`): its slot takes and returns `any` for each type parameter
    // (funcType), and a call instantiates this signature for its type arguments to unbox the result
    SignatureDeclarationBase genericSignature;
};

struct InterfaceAccessorInfo
{
    mlir::Type type;
    std::string name;
    std::string getMethod;
    std::string setMethod;
};

struct InterfaceIndexInfo
{
    mlir_ts::FunctionType indexSignature;
    std::string getMethod;
    std::string setMethod;
};

struct VirtualMethodOrFieldInfo
{
    VirtualMethodOrFieldInfo(MethodInfo methodInfo) : methodInfo(methodInfo), isField(false), isMissing(false)
    {
    }

    VirtualMethodOrFieldInfo(mlir_ts::FieldInfo fieldInfo) : fieldInfo(fieldInfo), isField(true), isMissing(false)
    {
    }

    VirtualMethodOrFieldInfo(MethodInfo methodInfo, bool isMissing)
        : methodInfo(methodInfo), fieldInfo(), isField(false), isMissing(isMissing)
    {
    }

    VirtualMethodOrFieldInfo(mlir_ts::FieldInfo fieldInfo, bool isMissing)
        : methodInfo(), fieldInfo(fieldInfo), isField(true), isMissing(isMissing)
    {
    }

    MethodInfo methodInfo;
    mlir_ts::FieldInfo fieldInfo;
    bool isField;
    bool isMissing;
};

struct InterfaceInfo
{
  public:
    using TypePtr = std::shared_ptr<InterfaceInfo>;
    using InterfaceInfoWithOffset = std::pair<int, InterfaceInfo::TypePtr>;

    mlir::StringRef name;

    mlir::StringRef fullName;

    NamespaceInfo_TypePtr elementNamespace;

    mlir_ts::InterfaceType interfaceType;

    mlir_ts::InterfaceType originInterfaceType;

    // the type arguments of a specialization of a generic interface, in the order of its type parameters
    // (`new MemRepo()` given to a `Repo<X>` takes X from them, #1839)
    llvm::SmallVector<mlir::Type> typeArgs;
    
    llvm::SmallVector<InterfaceInfoWithOffset> extends;

    // this interface is `other` or extends it: `other` extending this one would be a cycle
    bool isOrExtends(const InterfaceInfo *other) const
    {
        if (this == other)
        {
            return true;
        }

        for (auto &extend : extends)
        {
            if (extend.second && extend.second->isOrExtends(other))
            {
                return true;
            }
        }

        return false;
    }

    llvm::SmallVector<InterfaceFieldInfo> fields;

    llvm::SmallVector<InterfaceMethodInfo> methods;

    llvm::SmallVector<InterfaceAccessorInfo> accessors;

    llvm::SmallVector<InterfaceIndexInfo> indexes;

    llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;

    bool hasNew;

    // `@value`: its values are copied, not shared (see ClassInfo::isValue)
    bool isValue;

    // every member resolved: the fields a @value interface's type is made of are all known (see
    // MLIRGenImpl::getValueTypeOfInterfaceIfLaidOut)
    bool membersResolved;

    // `@final`: only classes of this module implement it, so every vtable its values can have is
    // known when the module is compiled (see FINAL_INTERFACE_ATTR_NAME)
    bool isFinal;

    InterfaceInfo() : hasNew(false), isValue(false), membersResolved(false), isFinal(false)
    {
    }

    // own methods plus every inherited method from `extends`, in the same
    // extends-first-then-own order as getTupleTypeFields/getVirtualTable -
    // paired with the combined vtable slot each one actually occupies IN THIS
    // (possibly multi-level/diamond `extends`) interface, since
    // method.virtualIndex is only correct standalone (see findField's doc
    // comment above); a method inherited through `extends`
    // needs vtableOffset (the declaring interface's slot-block position) added to
    // it. Needed by mlirGenCreateInterfaceVTableForObject's per-object patch loop,
    // which indexes directly into ONE combined vtable for the cast's root
    // interface - using method.virtualIndex alone there mis-patches every
    // inherited method beyond the first `extends` target (harmless no-op for a
    // single `extends` chain, where each level's own slots start where the
    // previous level's ended and vtableOffset is cumulative from index 0 - but
    // wrong for a diamond, where a second/third `extends` target's methods all
    // stack at vtableOffset 0 relative to themselves).
    void getAllMethodsWithVTableOffset(llvm::SmallVector<std::pair<InterfaceMethodInfo *, int>> &allMethods, int baseOffset = 0)
    {
        auto offset = baseOffset;
        for (auto &extent : extends)
        {
            std::get<1>(extent)->getAllMethodsWithVTableOffset(allMethods, offset);
            offset += std::get<1>(extent)->getVTableSize();
        }

        // own methods' virtualIndex (assignCanonicalVirtualIndexes()) is already
        // absolute WITHIN THIS interface's own combined vtable (it starts counting
        // after this interface's own extends block) - so at THIS level baseOffset
        // is 0 and no further adjustment is needed. It's only when THIS interface
        // is itself reached as an `extends` target (the recursive call above,
        // baseOffset != 0) that its methods - own AND inherited alike, all already
        // pushed into `allMethods` by this point - need the caller's baseOffset,
        // which the recursive call already applied for inherited ones; own ones
        // get it here via baseOffset.
        for (auto &method : methods)
        {
            allMethods.push_back({&method, baseOffset});
        }
    }

    mlir::LogicalResult getTupleTypeFields(llvm::SmallVector<mlir_ts::FieldInfo> &tupleFields, mlir::MLIRContext *context)
    {
        for (auto &extent : extends)
        {
            if (mlir::failed(std::get<1>(extent)->getTupleTypeFields(tupleFields, context)))
            {
                return mlir::failure();
            }
        }

        for (auto &method : methods)
        {
            tupleFields.push_back(
            {
                MLIRHelper::TupleFieldName(method.name, context), 
                method.funcType, 
                method.isConditional, 
                mlir_ts::AccessLevel::Public
            });
        }

        for (auto &field : fields)
        {
            // a field this interface declares again (`type: "bar"` of an inherited `type: "foo" | "bar"`) is
            // the one an object given to it holds, as findField finds it: it takes the inherited one's place
            auto inherited = std::find_if(tupleFields.begin(), tupleFields.end(),
                                          [&](mlir_ts::FieldInfo &tupleField) { return tupleField.id == field.id; });
            if (inherited != tupleFields.end())
            {
                *inherited = {field.id, field.type, field.isConditional, mlir_ts::AccessLevel::Public};
                continue;
            }

            tupleFields.push_back({field.id, field.type, field.isConditional, mlir_ts::AccessLevel::Public});
        }

        return mlir::success();
    }

    // builds the vtable CONTENTS (constant function-pointer symbols, GEP-on-null field
    // offsets, or an explicit -1 sentinel for an optional member the specific cast target
    // doesn't provide) for ONE implementer of this interface. Does NOT assign virtualIndex -
    // slot numbering is a pure function of the interface's own declaration
    // (assignCanonicalVirtualIndexes() is the sole writer) and must stay identical across
    // every implementer, including ones this method is never called for (e.g. a module that
    // only reads an already-typed interface value it imported never calls this at all - see
    // docs/interface-vtable-simplification-design.md §4). Earlier versions of this method
    // wrote virtualIndex here as a side effect of resolving ONE implementer, which corrupted
    // the shared InterfaceInfo for every OTHER implementer's already-compiled or
    // yet-to-compile field/method access sites whenever presence of an optional member
    // differed between casts (§5) - do not reintroduce that.
    mlir::LogicalResult getVirtualTable(
        llvm::SmallVector<VirtualMethodOrFieldInfo, 1> &vtable,
        std::function<std::pair<mlir_ts::FieldInfo, mlir::LogicalResult>(mlir::Attribute, mlir::Type, bool)> resolveField,
        std::function<std::pair<MethodInfo &, mlir::LogicalResult>(std::string, mlir_ts::FunctionType, bool, int)> resolveMethod,
        bool methodsAsFields = false)
    {
        for (auto &extent : extends)
        {
            if (mlir::failed(std::get<1>(extent)->getVirtualTable(vtable, resolveField, resolveMethod, methodsAsFields)))
            {
                return mlir::failure();
            }
        }

        // do vtable for current
        for (auto &method : methods)
        {
            if (methodsAsFields)
            {
                auto methodNameAttr = mlir::StringAttr::get(method.funcType.getContext(), method.name);
                auto [fieldInfo, result] = resolveField(methodNameAttr, method.funcType, method.isConditional);
                if (mlir::failed(result))
                {
                    return mlir::failure();
                }

                if (!fieldInfo.id)
                {
                    if (method.isConditional)
                    {
                        MethodInfo missingMethod;
                        missingMethod.name = method.name;
                        missingMethod.funcType = method.funcType;
                        vtable.push_back({missingMethod, true});
                    }
                    else
                    {
                        return mlir::failure();
                    }
                }
                else
                {
                    vtable.push_back({fieldInfo});
                }
            }
            else
            {
                auto [classMethodInfo, result] = resolveMethod(method.name, method.funcType, method.isConditional, method.interfacePosIndex);
                if (mlir::failed(result))
                {
                    return mlir::failure();
                }

                if (classMethodInfo.name.empty())
                {
                    if (method.isConditional)
                    {
                        MethodInfo missingMethod;
                        missingMethod.name = method.name;
                        missingMethod.funcType = method.funcType;
                        vtable.push_back({missingMethod, true});
                    }
                    else
                    {
                        return mlir::failure();
                    }
                }
                else
                {
                    vtable.push_back({classMethodInfo});
                }
            }
        }

        for (auto &field : fields)
        {
            auto [fieldInfo, result] = resolveField(field.id, field.type, field.isConditional);
            if (mlir::failed(result))
            {
                return mlir::failure();
            }

            if (!fieldInfo.id)
            {
                if (field.isConditional)
                {
                    mlir_ts::FieldInfo missingField{field.id, field.type, false, mlir_ts::AccessLevel::Public};
                    vtable.push_back({missingField, true});
                }
                else
                {
                    return mlir::failure();
                }
            }
            else
            {
                vtable.push_back({fieldInfo});
            }
        }

        return mlir::success();
    }

    int getMethodIndex(mlir::StringRef name)
    {
        auto dist = std::distance(
            methods.begin(), std::find_if(methods.begin(), methods.end(),
                                          [&](InterfaceMethodInfo methodInfo) { return name == methodInfo.name; }));
        return (signed)dist >= (signed)methods.size() ? -1 : dist;
    }

    int getFieldIndex(mlir::Attribute id)
    {
        auto dist = std::distance(fields.begin(),
                                  std::find_if(fields.begin(), fields.end(),
                                               [&](InterfaceFieldInfo fieldInfo) { return id == fieldInfo.id; }));
        return (signed)dist >= (signed)fields.size() ? -1 : dist;
    }

    int getAccessorIndex(mlir::StringRef name)
    {
        auto dist = std::distance(
            accessors.begin(), std::find_if(accessors.begin(), accessors.end(),
                                          [&](InterfaceAccessorInfo accessorInfo) { return name == accessorInfo.name; }));
        return (signed)dist >= (signed)accessors.size() ? -1 : dist;
    }

    // vtableOffset accumulates the position, within the vtable of the interface this call
    // started on (the "root" - what the access site's InterfaceType actually is), where the
    // DECLARING interface's own slots begin. A field/method's own virtualIndex
    // (assignCanonicalVirtualIndexes()) is only correct standalone - t2 extends F1, F2
    // means F2's fields sit at vtableOffset = F1's slot count within t2's combined vtable,
    // not at F2's own standalone index 0. The access site must add the two together
    // (see InterfaceFieldAccess/InterfaceMethodAccess). Earlier code baked this offset
    // directly into the shared InterfaceFieldInfo/InterfaceMethodInfo via a getVirtualTable()
    // side effect keyed to whichever cast ran most recently - correct only by accident for
    // whichever root interface was cast last; see docs/interface-vtable-simplification-design.md.
    InterfaceFieldInfo *findField(mlir::Attribute id, int &vtableOffset)
    {
        vtableOffset = 0;

        auto index = getFieldIndex(id);
        if (index >= 0)
        {
            return &this->fields[index];
        }

        for (auto &extent : extends)
        {
            if (auto *field = std::get<1>(extent)->findField(id, vtableOffset))
            {
                vtableOffset += std::get<0>(extent);
                return field;
            }
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! can't resolve field: " << id << " in interface type: " << interfaceType
                                << "\n";);

        return nullptr;
    }

    InterfaceFieldInfo *findField(mlir::Attribute id)
    {
        int vtableOffset;
        return findField(id, vtableOffset);
    }

    InterfaceMethodInfo *findMethod(mlir::StringRef name, int &vtableOffset)
    {
        vtableOffset = 0;

        auto index = getMethodIndex(name);
        if (index >= 0)
        {
            return &methods[index];
        }

        for (auto &extent : extends)
        {
            if (auto *method = std::get<1>(extent)->findMethod(name, vtableOffset))
            {
                vtableOffset += std::get<0>(extent);
                return method;
            }
        }

        return nullptr;
    }

    InterfaceMethodInfo *findMethod(mlir::StringRef name)
    {
        int vtableOffset;
        return findMethod(name, vtableOffset);
    }

    InterfaceAccessorInfo *findAccessor(mlir::StringRef name)
    {
        auto index = getAccessorIndex(name);
        if (index >= 0)
        {
            return &accessors[index];
        }

        for (auto &extent : extends)
        {
            if (auto *accessor = std::get<1>(extent)->findAccessor(name))
            {
                return accessor;
            }
        }

        return nullptr;
    }

    InterfaceIndexInfo *findIndexer()
    {
        if (indexes.size() > 0)
        {
            return &indexes[0];
        }

        for (auto &extent : extends)
        {
            if (auto *indexer = std::get<1>(extent)->findIndexer())
            {
                return indexer;
            }
        }

        return nullptr;
    }    

    int getNextVTableMemberIndex()
    {
        return getVTableSize();
    }

    int getVTableSize()
    {
        auto offset = 0;
        for (auto &extent : extends)
        {
            offset += std::get<1>(extent)->getVTableSize();
        }

        // as I remember methods are first in interfaces
        return offset + methods.size() + fields.size();
    }

    // vtable slot numbers must be a pure function of the interface's own declaration
    // (extends, then own methods in order, then own fields in order) - NOT of whichever
    // object happens to be cast to it first. getVirtualTable() re-derives the same
    // methods-then-fields order per-cast (needed to mark per-object optional members
    // missing), but a module that only reads an already-typed interface value - without
    // ever casting an object to it itself (e.g. importing an already-boxed global from
    // another compilation unit) - never runs getVirtualTable() at all. Without this
    // eagerly-computed, cast-independent pass, such a module falls back on the
    // interleaved declaration-order index assigned at member-registration time
    // (mlirGenInterfaceAddFieldMember / addInterfaceMethod), which disagrees with the
    // methods-first layout whenever a field is declared before a method in source order -
    // reading through the wrong vtable slot (e.g. a method's function pointer
    // reinterpreted as a field offset) and crashing.
    void assignCanonicalVirtualIndexes()
    {
        auto offset = 0;
        for (auto &extent : extends)
        {
            offset += std::get<1>(extent)->getVTableSize();
        }

        for (auto &method : methods)
        {
            method.virtualIndex = offset++;
        }

        for (auto &field : fields)
        {
            field.virtualIndex = offset++;
        }
    }

    void recalcOffsets()
    {
        auto offset = 0;
        for (auto &extent : extends)
        {
            std::get<0>(extent) = offset;
            offset += std::get<1>(extent)->getVTableSize();
        }
    }
};

struct GenericInterfaceInfo
{
  public:
    using TypePtr = std::shared_ptr<GenericInterfaceInfo>;

    mlir::StringRef name;

    mlir::StringRef fullName;

    NamespaceInfo_TypePtr elementNamespace;

    llvm::SmallVector<TypeParameterDOM::TypePtr> typeParams;

    mlir_ts::InterfaceType interfaceType;

    InterfaceDeclaration interfaceDeclaration;

    SourceFile sourceFile;
    StringRef fileName;

    GenericInterfaceInfo()
    {
    }
};

struct ImplementInfo
{
    InterfaceInfo::TypePtr interface;
    int virtualIndex;
    bool processed;
};

enum class ProcessingStages : int {
    NotSet = 0,
    ErrorInStorageClass = 1,
    ErrorInMembers = 2,
    ErrorInBaseInterfaces = 3,
    ErrorInHeritageClauseImplements = 4,
    ErrorInVTable = 5,
    Processing = 6,
    ProcessingStorageClass = 7,
    ProcessedStorageClass = 8,
    ProcessingBody = 9,
    ProcessedBody = 10,
    Processed = 11,
};

struct EnumInfo
{
  public:
    using TypePtr = std::shared_ptr<EnumInfo>;

    mlir::StringRef name;

    mlir::StringRef fullName;

    NamespaceInfo_TypePtr elementNamespace;

    mlir_ts::EnumType enumType;

    EnumInfo() = default;
};

struct ClassInfo
{
  public:
    using TypePtr = std::shared_ptr<ClassInfo>;

    mlir::StringRef name;

    mlir::StringRef fullName;

    NamespaceInfo_TypePtr elementNamespace;

    mlir_ts::ClassType classType;

    mlir_ts::ClassType originClassType;

    llvm::SmallVector<ClassInfo::TypePtr> baseClasses;

    llvm::SmallVector<ImplementInfo> implements;

    llvm::SmallVector<StaticFieldInfo> staticFields;

    llvm::SmallVector<MethodInfo> methods;

    llvm::SmallVector<GenericMethodInfo> staticGenericMethods;

    // its generic methods instantiated with `any` for each type parameter, filling the slots of the
    // interfaces it implements (a deque: a vtable's callback hands out references to them)
    std::deque<MethodInfo> erasedGenericMethods;

    llvm::SmallVector<AccessorInfo> accessors;

    llvm::SmallVector<IndexInfo> indexes;

    NodeArray<ClassElement> extraMembers;
    NodeArray<ClassElement> extraMembersPost;

    // a generic class's instance whose generation failed in the module's pass (its body names what is declared further on):
    // the members made by then, and the module they are in. The next try goes on from there, as a class of the program does
    // by the marks of its own members - an instance has the generic's, shared by all (#2837)
    llvm::SmallPtrSet<void *, 8> membersMadeBeforeError;
    mlir::Operation *failedInModule = nullptr;

    // `readonly kind = "a"`, `kind = "a" as const`: the literals a union of classes is told apart by (#2750)
    llvm::StringMap<mlir_ts::LiteralType> literalFields;

    // fields whose initializer has no type yet in a discovery pass (`fn = this.m`: the methods are
    // declared after the fields), typed again once the members are (mlirGenClassRetypeFields)
    llvm::SmallVector<PropertyDeclaration> fieldsTypedAfterMembers;
    // their types as a discovery pass found them, by field name: the full pass lays the fields out
    // before it declares the members, so it can't type them itself
    llvm::StringMap<mlir::Type> fieldTypesFromMembers;
    // a base's field this class declares again with a type of its own (`v: number` over Base's
    // `v: number | string`): one slot, the base's; read through this class it is of this type
    llvm::StringMap<mlir::Type> redeclaredFieldTypes;
    // the @weak fields this class declares (own spec 93), by name: the type the program reads and
    // writes (`Node | null`); under -mm=own the slot holds a !ts.weak_ref of the class
    llvm::StringMap<mlir::Type> weakFieldTypes;
    // the instance fields this class declares (a parameter property and a redeclaration of a base class's
    // field too), by name: true for a `readonly` one, written only by the constructor of the class that
    // declares it and its field initializers (checkReadonlyFieldAssignment); under -mm=own a borrow of one
    // lasts as long as its object (OWN_READONLY_FIELDS_ATTR_NAME). The nearest declaration up the base
    // classes is the one that counts (declaredFieldReadonly).
    llvm::StringMap<bool> declaredFields;
    // the instance fields whose type was inferred from an integer literal (`safe = 2`, `n = SIZE`): an
    // s32, so a fraction stored in one is dropped - warned of as for a `let` (GitHub #1144 item 1)
    // (each with its declaration, MLIRGenImpl::wholeNumberKey)
    llvm::StringMap<std::string> fieldsFromIntegerLiterals;

    // Is `name` readonly where it is declared nearest to this class: is there a declaration, and does it
    // say `readonly`? Nothing when no class up the chain declares it.
    std::optional<bool> declaredFieldReadonly(llvm::StringRef name, ClassInfo **declaring = nullptr)
    {
        for (auto *classInfo = this; classInfo;
             classInfo = classInfo->baseClasses.empty() ? nullptr : classInfo->baseClasses.front().get())
        {
            if (auto found = classInfo->declaredFields.find(name); found != classInfo->declaredFields.end())
            {
                if (declaring)
                {
                    *declaring = classInfo;
                }

                return found->second;
            }
        }

        return std::nullopt;
    }
    // a field was declared wrongly (a @weak that cannot be): reported, laid out as if it were right, and the
    // class fails once its layout is set (mlirGenClassStorageType)
    bool fieldDeclarationError = false;

    // the fields its constructors' parameter properties make (`constructor(public name: string)`): its first keys, as
    // JavaScript has them - they are assigned before the field initializers run (keyOrderFields)
    llvm::StringSet<> parameterProperties;

    llvm::StringMap<std::pair<TypeParameterDOM::TypePtr, mlir::Type>> typeParamsWithArgs;

    bool isDeclaration;
    bool hasNew;
    bool hasConstructor;
    mlir_ts::AccessLevel constructorAccessLevel;
    bool hasInitializers;
    bool hasStaticConstructor;
    bool hasStaticInitializers;
    // (a generic class's: another of its types has the static constructor that makes the fields they share)
    bool staticsMadeByAnother = false;
    bool hasVirtualTable;
    bool isStatic;
    bool isAbstract;
    bool isExport;
    bool isImport;
    bool isPublic;
    bool isDynamicImport;
    bool hasRTTI;
    // declared by the default library's declarations, its code in the library the program is linked with
    bool fromDefaultLib = false;
    // declared in a block of the module's code (`for (let i...) { class C { f = i; } }`): its members are discovered
    // where they are generated, as a function of such a block is (InternalFlags::InModuleBlock)
    bool inModuleBlock = false;
    // the locals of the function around it that its members read (#2364): each instance holds them in a box, its field
    // `.captured`, as an object literal's methods have theirs. The class's own value is an instance standing for it
    // (as a class expression's is), made where the class is declared with the box in it; `new` gives the new instance
    // the same box
    llvm::StringMap<ts::VariableDeclarationDOM::TypePtr> capturedVars;
    // the class whose member it is declared in: its members may use that one's private members
    mlir_ts::ClassType enclosingClassType;
    // it or a base class of it does
    bool holdsCaptures() const
    {
        return !capturedVars.empty()
            || llvm::any_of(baseClasses, [](const ClassInfo::TypePtr &base) { return base && base->holdsCaptures(); });
    }
    // made by a class expression (`const P = class { ... }`): its value is an instance standing for the class, which
    // is given as the class where a constructor is asked for (#1861)
    bool isExpression = false;
    // `@cpp`: a binding to C++ objects (MSVC/Itanium single inheritance) made elsewhere. The
    // instance is the C++ object, its first word the C++ vtable, and the class's methods are that
    // vtable's slots from 0 in declaration order, a base class's first: no `.instanceOf`, `.new`,
    // interface or static-field slots, no RTTI, and no vtable or constructor of its own.
    bool isCppVTable;
    // `@final`: nothing extends it, so a method of a value of this type is called directly. The
    // vtable stays: interfaces, `instanceof` and calls through a base type use it.
    bool isFinal;
    // `@value`: its values are copied, not shared - no identity, no vtable, no base class, no
    // interface, no type parameters. Set for a `declare` declaration too.
    bool isValue;
    // a @cpp class with methods that have bodies: C++ methods implemented here, so C++ can
    // call them through its objects. It has a vtable (the C++ one's layout: the slots and nothing
    // else, a slot left to a declared C++ method null), may have a constructor and field
    // initializers, and `.new`; still no RTTI. tslang allocates its objects.
    bool isCppVTableImplementation = false;
    // `@dictionary`: the value of a string index signature. Outside its own methods `d.name`
    // and `d["name"]` read and write its entries, not its members.
    bool isDictionary = false;
    // `@atomic`: its objects may be used by several threads at once. Under -mm=rc a new object is
    // marked shared, with everything it holds, once its constructor has run, and a value stored
    // into one of its fields is marked before the store (ts.MarkShared), so every block reachable
    // from it counts atomically. A class extending one is @atomic too (isAtomicClass). Its fields'
    // own consistency is still the program's to keep.
    bool isAtomic = false;

    // this class is `other` or derives from it: `other` extending this one would be a cycle
    bool isOrDerivesFrom(const ClassInfo *other) const
    {
        if (this == other)
        {
            return true;
        }

        for (auto &baseClass : baseClasses)
        {
            if (baseClass && baseClass->isOrDerivesFrom(other))
            {
                return true;
            }
        }

        return false;
    }

    // this class or a base class is @atomic
    bool isAtomicClass() const
    {
        if (isAtomic)
        {
            return true;
        }

        for (auto &baseClass : baseClasses)
        {
            if (baseClass && baseClass->isAtomicClass())
            {
                return true;
            }
        }

        return false;
    }
    // two @cpp methods in one slot, or an override's @slot not its base's: found by
    // getVirtualTable, which can't report it, and reported by its caller
    std::string cppSlotConflict;
    // a @cpp class's vtable: its number of slots, a base class's included, when every one is known
    // (its virtual methods are @virtual, or it says @vtablesize(N)), else -1; and the slot of its
    // virtual destructor, its own or a base class's, -1 without one (mlirGenClassCppVirtualSlots)
    int cppVTableSize = -1;
    int cppDestructorSlot = -1;
    ProcessingStages processingAtEvaluation;
    ProcessingStages processing;
    // the module `processing` was reached in: a discovery module is thrown away with what it holds
    mlir::Operation *processingModule = nullptr;
    // and the declaration it was reached from
    ClassLikeDeclaration processingDeclaration;
    // ...and the file that declaration is in (addInheritedStaticsReadingThis)
    std::string processingFile;

    ClassInfo()
        : isDeclaration(false), hasNew(false), hasConstructor(false), constructorAccessLevel(mlir_ts::AccessLevel::Public), hasInitializers(false), hasStaticConstructor(false),
          hasStaticInitializers(false), hasVirtualTable(false), isAbstract(false), isExport(false), isImport(false), 
          isPublic(false), isDynamicImport(false), hasRTTI(false), isCppVTable(false), isFinal(false), isValue(false),
          processingAtEvaluation(ProcessingStages::NotSet), processing(ProcessingStages::NotSet)
    {
    }

    auto getHasConstructor() -> bool
    {
        if (hasConstructor)
        {
            return true;
        }

        for (auto &base : baseClasses)
        {
            if (base->getHasConstructor())
            {
                return true;
            }
        }

        return false;
    }

    auto getConstructorAccessLevel() -> mlir_ts::AccessLevel
    {
        if (hasConstructor)
        {
            return constructorAccessLevel;
        }

        for (auto &base : baseClasses)
        {
            if (base->hasConstructor)
            {
                return base->getConstructorAccessLevel();
            }
        }

        return mlir_ts::AccessLevel::Public;
    }    

    auto getHasVirtualTable() -> bool
    {
        if (hasVirtualTable)
        {
            return true;
        }

        for (auto &base : baseClasses)
        {
            if (base && base->getHasVirtualTable())
            {
                return true;
            }
        }

        return false;
    }

    auto getHasVirtualTableVariable() -> bool
    {
        if (isStatic)
        {
            return false;
        }

        for (auto &base : baseClasses)
        {
            if (base && base->getHasVirtualTable())
            {
                return false;
            }
        }

        if (hasVirtualTable)
        {
            return true;
        }

        return false;
    }

    void getVirtualTable(llvm::SmallVector<VirtualMethodOrInterfaceVTableInfo, 1> &vtable)
    {
        // name -> slot indices built alongside the vtable: override resolution is O(1)
        // per method instead of a linear scan of the accumulated table, and keeping
        // method and interface slots in separate maps prevents a method whose name
        // matches an interface full name from clobbering the interface slot (the old
        // find_if searched both kinds through methodInfo.name).
        llvm::StringMap<size_t> methodSlots;
        llvm::StringMap<size_t> interfaceSlots;
        llvm::StringMap<llvm::SmallVector<size_t, 1>> methodSlotsOfArity;
        getVirtualTable(vtable, methodSlots, interfaceSlots, methodSlotsOfArity);
    }

    // the same parameters and results as far as a call through a slot goes: `this` aside (a class of
    // its own in each), as many of each
    static bool sameSlotArity(mlir_ts::FunctionType slotType, mlir_ts::FunctionType funcType)
    {
        return slotType.getNumInputs() == funcType.getNumInputs() && slotType.getNumResults() == funcType.getNumResults()
               && slotType.isVarArg() == funcType.isVarArg();
    }

    // ...and the override's result is what a call through the slot reads: `text() { return "q"; }` for the base's
    // `text(): string | undefined` is not (#3090). Every object of a class is a pointer to it, every function a function.
    static bool sameSlotResult(mlir_ts::FunctionType slotType, mlir_ts::FunctionType funcType)
    {
        return slotType.getNumResults() == 0 || funcType.getNumResults() == 0
            || mlir::isa_and_nonnull<mlir_ts::VoidType>(slotType.getResult(0)) || mlir::isa_and_nonnull<mlir_ts::VoidType>(funcType.getResult(0))
            || sameStorage(slotType.getResult(0), funcType.getResult(0));
    }

    // ...and the override's parameters are what such a call passes: `half(x = 4)` for the base's `half(x: number)` are not (#3095)
    static bool sameSlotInputs(mlir_ts::FunctionType slotType, mlir_ts::FunctionType funcType, bool isStatic)
    {
        for (unsigned index = isStatic ? 0 : 1; index < slotType.getNumInputs() && index < funcType.getNumInputs(); index++)
        {
            if (!sameStorage(slotType.getInput(index), funcType.getInput(index)))
            {
                return false;
            }
        }

        return true;
    }

    // a value of one type is stored as one of the other
    static bool sameStorage(mlir::Type first, mlir::Type second)
    {
        auto plain = [](mlir::Type type) {
            if (auto literalType = mlir::dyn_cast_or_null<mlir_ts::LiteralType>(type))
            {
                type = literalType.getElementType();
            }

            auto enumType = mlir::dyn_cast_or_null<mlir_ts::EnumType>(type);
            return enumType ? enumType.getElementType() : type;
        };
        first = plain(first);
        second = plain(second);
        auto bothAre = [&](auto isKind) { return isKind(first) && isKind(second); };
        return !first || !second || first == second
            || bothAre([](mlir::Type type) { return mlir::isa<mlir_ts::ClassType>(type); })
            || bothAre([](mlir::Type type) {
                   return mlir::isa<mlir_ts::FunctionType, mlir_ts::HybridFunctionType, mlir_ts::BoundFunctionType>(type); });
    }

    void getVirtualTable(llvm::SmallVector<VirtualMethodOrInterfaceVTableInfo, 1> &vtable,
                         llvm::StringMap<size_t> &methodSlots, llvm::StringMap<size_t> &interfaceSlots,
                         llvm::StringMap<llvm::SmallVector<size_t, 1>> &methodSlotsOfArity)
    {
        // in static class I don't want to have virtual table
        if (isStatic)
        {
            return;
        }

        for (auto &base : baseClasses)
        {
            base->getVirtualTable(vtable, methodSlots, interfaceSlots, methodSlotsOfArity);
        }

        // `.instanceOf` is slot 0 of every class vtable: an object reached with no static type (an
        // `any` being unboxed, `x instanceof C` on an opaque value) is asked through that slot
        // (mlirGenInstanceOfOpaque). A root class puts it there ahead of its interfaces, and a
        // derived class overrides it in place. Before this, a root class that implemented an
        // interface kept the interface's vtable in slot 0, and `<B>anyValue` called it.
        if (baseClasses.empty() && !isCppVTable)
        {
            auto instanceOf = std::find_if(methods.begin(), methods.end(),
                                           [](auto &method) { return method.name == INSTANCEOF_NAME; });
            if (instanceOf != methods.end() && instanceOf->isVirtual && !methodSlots.contains(instanceOf->name))
            {
                methodSlots[instanceOf->name] = vtable.size();
                vtable.push_back({*instanceOf, false});

                // ...and the member table (CLASS_VTABLE_MEMBERS_SLOT), which each subclass fills with its own
                MethodInfo membersSlot{};
                membersSlot.name = MEMBERS_NAME;
                membersSlot.virtualIndex = vtable.size();
                VirtualMethodOrInterfaceVTableInfo membersRecord{membersSlot, true};
                membersRecord.isMembersTable = true;
                vtable.push_back(membersRecord);
            }
        }

        // do vtable for current class (a @cpp class implements nothing, see isCppVTable)
        for (auto &implement : implements)
        {
            if (interfaceSlots.contains(implement.interface->fullName))
            {
                // found interface
                continue;
            }

            MethodInfo methodInfo;
            methodInfo.name = implement.interface->fullName.str();
            implement.virtualIndex = vtable.size();
            interfaceSlots[implement.interface->fullName] = vtable.size();
            vtable.push_back({methodInfo, true});
        }

        // methods
        // stable_sort: slot order is ABI for separately compiled modules, so members
        // with equal orderWeight (e.g. compiler-generated ones) must keep their
        // declaration order instead of getting an implementation-defined one
        std::stable_sort(methods.begin(), methods.end(), [] (auto &method1, auto &method2) {
            return method1.orderWeight < method2.orderWeight;
        });

        // A static method's slot is found by a key of its own: a class may have an instance method of
        // the same name (`compare(other)` and `static compare(a, b)`), and each overrides only its kind.
        auto slotKey = [](MethodInfo &method) {
            return method.isStatic ? std::string(".static ") + method.name : method.name;
        };
        auto hasInstanceTwin = [&](MethodInfo &method) {
            return method.isStatic && llvm::any_of(methods, [&](MethodInfo &other) { return !other.isStatic && other.name == method.name; });
        };

        for (auto &method : methods)
        {
#ifndef ADD_STATIC_MEMBERS_TO_VTABLE
            if (method.isStatic)
            {
                continue;
            }
#else
            if (method.isStatic && isCppVTable)
            {
                continue;
            }
#endif

            auto key = slotKey(method);
            auto it = methodSlots.find(key);
            if (it != methodSlots.end() && !isCppVTable && method.funcType && methodSlotsOfArity.contains(key))
            {
                // an override: every slot of the name calls it, each through its own type. One of the
                // same arity takes it as it is; one of another (`get()` overridden by `get(scale?)`,
                // `foo(x, y, ...z)` by `foo()`) a thunk; and with none of its arity it has a slot of
                // its own, which calls made through its class use.
                auto &slots = methodSlotsOfArity[key];
                auto ownSlot = -1;
                for (auto index : slots)
                {
                    auto &record = vtable[index];
                    auto slotType = record.slotType ? record.slotType : record.methodInfo.funcType;
                    record.methodInfo.funcName = method.funcName;
                    record.methodInfo.isAbstract = method.isAbstract;
                    auto sameArity = !slotType || sameSlotArity(slotType, method.funcType);
                    auto sameResult = !slotType || sameSlotResult(slotType, method.funcType);
                    auto sameInputs = !slotType || !sameArity || sameSlotInputs(slotType, method.funcType, method.isStatic);
                    // (a static has no `this` to call it by: virtualSlotAdapterThunk converts for it)
                    record.convertedName = method.isStatic || (sameResult && sameInputs) ? std::string() : method.name;
                    if (sameArity && sameResult && sameInputs)
                    {
                        record.methodInfo.funcType = method.funcType;
                        record.adaptTo = mlir_ts::FunctionType();
                        ownSlot = index;
                    }
                    else
                    {
                        // the thunk: the override's `this`, the slot's parameters and the override's results.
                        // A static has no `this`: its first parameter is an argument like the rest, and a
                        // slot of none (`static create()` under `static create(size)`, #1340) has no input 0.
                        llvm::SmallVector<mlir::Type> inputs;
                        if (method.isStatic)
                        {
                            inputs.append(slotType.getInputs().begin(), slotType.getInputs().end());
                        }
                        else
                        {
                            inputs.push_back(method.funcType.getNumInputs() > 0 ? method.funcType.getInput(0) : slotType.getInput(0));
                            inputs.append(slotType.getInputs().begin() + 1, slotType.getInputs().end());
                        }
                        record.methodInfo.funcType = mlir_ts::FunctionType::get(
                            method.funcType.getContext(), inputs, sameResult ? method.funcType.getResults() : slotType.getResults(), slotType.isVarArg());
                        record.adaptTo = method.funcType;
                    }
                }

                method.isVirtual = true;
                if (ownSlot >= 0)
                {
                    method.virtualIndex = ownSlot;
                    it->second = ownSlot;
                }
                else
                {
                    method.virtualIndex = vtable.size();
                    it->second = vtable.size();
                    slots.push_back(vtable.size());
                    VirtualMethodOrInterfaceVTableInfo record{method, false};
                    // a field of its own name in the vtable's tuple, beside the slot of the other arity
                    record.methodInfo.name = method.name + ".args" + std::to_string(method.funcType.getNumInputs());
                    if (llvm::any_of(vtable, [&](auto &other) { return !other.isStaticField && other.methodInfo.name == record.methodInfo.name; }))
                    {
                        record.methodInfo.name += ".result" + std::to_string(vtable.size());
                    }

                    record.slotType = method.funcType;
                    vtable.push_back(record);
                }
            }
            else if (it != methodSlots.end())
            {
                // found method - override the inherited slot (name and type together:
                // the overriding function's type must win over the inherited one)
                auto index = it->second;
                if (isCppVTable && method.cppSlot >= 0 && (size_t)method.cppSlot != index && cppSlotConflict.empty())
                {
                    cppSlotConflict = "'" + mlir::StringRef(method.name).split(CPP_OVERLOAD_SEPARATOR).first.str() + "' overrides slot "
                        + std::to_string(index) + " of a base class, not slot "
                        + std::to_string(method.cppSlot);
                }

                vtable[index].methodInfo.funcName = method.funcName;
                vtable[index].methodInfo.funcType = method.funcType;
                method.virtualIndex = index;
                method.isVirtual = true;
                vtable[index].methodInfo.isAbstract = method.isAbstract;
            }
            else if (method.isVirtual && isCppVTable && method.cppSlot >= 0)
            {
                // @slot(N): slot N, whatever the declaration order; the slots no method names
                // are gaps, which a class implementing C++ methods leaves null
                auto index = (size_t)method.cppSlot;

                // a C++ overload of a base class's method takes other parameters: with the same ones
                // it is that method, overridden in the wrong slot
                auto declaredName = mlir::StringRef(method.name).split(CPP_OVERLOAD_SEPARATOR).first;
                auto params = method.funcType.getInputs().drop_front(method.funcType.getNumInputs() > 0 ? 1 : 0);
                for (auto [slot, entry] : llvm::enumerate(vtable))
                {
                    auto &inherited = entry.methodInfo;
                    if (!entry.isInterfaceVTable && !entry.isStaticField && !inherited.isCppSlotGap && slot != index
                        && inherited.funcType && inherited.funcType.getNumInputs() > 0
                        && mlir::StringRef(inherited.name).split(CPP_OVERLOAD_SEPARATOR).first == declaredName
                        && inherited.funcType.getInputs().drop_front() == params && cppSlotConflict.empty())
                    {
                        cppSlotConflict = "'" + declaredName.str() + "' overrides slot " + std::to_string(slot)
                            + " of a base class, not slot " + std::to_string(index);
                    }
                }
                while (vtable.size() <= index)
                {
                    MethodInfo gap;
                    gap.name = ".slot" + std::to_string(vtable.size());
                    gap.funcType = mlir_ts::FunctionType::get(classType.getContext(), {}, {}, false);
                    gap.isStatic = false;
                    gap.isVirtual = true;
                    gap.isAbstract = false;
                    gap.virtualIndex = vtable.size();
                    gap.orderWeight = 0;
                    gap.accessLevel = mlir_ts::AccessLevel::Public;
                    gap.isCppSlotGap = true;
                    vtable.push_back({gap, false});
                }

                if (!vtable[index].methodInfo.isCppSlotGap)
                {
                    if (cppSlotConflict.empty())
                    {
                        cppSlotConflict = "'" + mlir::StringRef(method.name).split(CPP_OVERLOAD_SEPARATOR).first.str() + "' and '"
                            + mlir::StringRef(vtable[index].methodInfo.name).split(CPP_OVERLOAD_SEPARATOR).first.str() + "' are both in slot "
                            + std::to_string(index);
                    }

                    continue;
                }

                method.virtualIndex = index;
                methodSlots[key] = index;
                vtable[index] = {method, false};
            }
            else if (method.isVirtual)
            {
                method.virtualIndex = vtable.size();
                methodSlots[key] = vtable.size();
                if (!isCppVTable && method.funcType)
                {
                    methodSlotsOfArity[key].push_back(vtable.size());
                }

                VirtualMethodOrInterfaceVTableInfo record{method, false};
                record.slotType = method.funcType;
                // a field of its own name in the vtable's tuple, beside the instance method's
                if (hasInstanceTwin(method))
                {
                    record.methodInfo.name = key;
                }

                vtable.push_back(record);
            }
        }

#ifdef ADD_STATIC_MEMBERS_TO_VTABLE
        // static fields (a C++ vtable has none)
        for (auto &staticField : isCppVTable ? llvm::MutableArrayRef<StaticFieldInfo>() : llvm::MutableArrayRef<StaticFieldInfo>(staticFields))
        {
            // a static field declared again, of the same type, takes over the base's slot, as a static
            // method does: through a value of the base's class (`k: typeof A`) it is the field of the
            // class `k` holds. The compiler's own (`.rtti`, `.size`) keep a slot each.
            auto name = mlir::dyn_cast<mlir::StringAttr>(staticField.id);
            if (name && !name.getValue().starts_with("."))
            {
                auto key = ("static " + name.getValue()).str();
                auto it = methodSlots.find(key);
                if (it != methodSlots.end() && vtable[it->second].staticFieldInfo.type == staticField.type)
                {
                    staticField.virtualIndex = it->second;
                    vtable[it->second] = {staticField, false};
                    continue;
                }

                methodSlots[key] = vtable.size();
            }

            staticField.virtualIndex = vtable.size();
            vtable.push_back({staticField, false});
        }
#endif
    }

    auto getBasesWithRoot(SmallVector<StringRef> &classNames) -> bool
    {
        classNames.push_back(fullName);

        for (auto &base : baseClasses)
        {
            base->getBasesWithRoot(classNames);
        }

        return true;
    }

    auto hasBase(mlir_ts::ClassType classType) -> bool
    {
        for (auto &base : baseClasses)
        {
            if (base->classType == classType || base->hasBase(classType))
            {
                return true;
            }
        }

        return false;
    }

    /// Iterate over the held elements.
    using iterator = ArrayRef<::mlir::typescript::FieldInfo>::iterator;

    int getStaticFieldIndex(mlir::Attribute id)
    {
        auto dist =
            std::distance(staticFields.begin(), std::find_if(staticFields.begin(), staticFields.end(),
                                                             [&](auto fldInf) { return id == fldInf.id; }));
        return (signed)dist >= (signed)staticFields.size() ? -1 : dist;
    }

    // A class may have a static and an instance method of one name (`compare(other)` and
    // `static compare(a, b)`), as TypeScript allows: the one asked for, the other when it is the only one.
    // An instance one unless `preferStatic` (a member reached through the class itself).
    int getMethodIndex(mlir::StringRef name, bool preferStatic = false)
    {
        auto other = -1;
        for (auto index = 0; index < (int)methods.size(); index++)
        {
            if (methods[index].name != name)
            {
                continue;
            }

            if (methods[index].isStatic == preferStatic)
            {
                return index;
            }

            if (other < 0)
            {
                other = index;
            }
        }

        return other;
    }

    // the method of this name that is static, or not, and no other
    int getMethodIndexExact(mlir::StringRef name, bool isStatic)
    {
        auto index = getMethodIndex(name, isStatic);
        return index >= 0 && methods[index].isStatic == isStatic ? index : -1;
    }

    int getGenericMethodIndex(mlir::StringRef name)
    {
        auto dist = std::distance(
            staticGenericMethods.begin(), std::find_if(staticGenericMethods.begin(), staticGenericMethods.end(), [&](auto staticGenericMethodInfo) {
                return name == staticGenericMethodInfo.name;
            }));
        return (signed)dist >= (signed)staticGenericMethods.size() ? -1 : dist;
    }    

    unsigned fieldsCount()
    {
        auto storageClass = cast<mlir_ts::ClassStorageType>(classType.getStorageType());
        return storageClass.size();
    }

    mlir_ts::FieldInfo fieldInfoByIndex(int index)
    {
        if (index >= 0)
        {
            auto storageClass = cast<mlir_ts::ClassStorageType>(classType.getStorageType());
            return storageClass.getFieldInfo(index);
        }

        return mlir_ts::FieldInfo();
    }

    // the declared type of a @weak field named `name`, this class's or a base's (own spec 93); null
    // when the field is no @weak one
    mlir::Type weakFieldType(llvm::StringRef name)
    {
        if (auto found = weakFieldTypes.find(name); found != weakFieldTypes.end())
        {
            return found->second;
        }

        for (auto &baseClass : baseClasses)
        {
            if (auto type = baseClass->weakFieldType(name))
            {
                return type;
            }
        }

        return mlir::Type();
    }

    bool isWeakField(llvm::StringRef name)
    {
        return !!weakFieldType(name);
    }

    mlir_ts::FieldInfo findField(mlir::Attribute id, bool &foundField)
    {
        foundField = false;
        auto storageClass = cast<mlir_ts::ClassStorageType>(classType.getStorageType());
        auto index = storageClass.getIndex(id);
        if (index >= 0)
        {
            foundField = true;
            return storageClass.getFieldInfo(index);
        }

        for (auto &baseClass : baseClasses)
        {
            auto field = baseClass->findField(id, foundField);
            if (foundField)
            {
                return field;
            }
        }

        LLVM_DEBUG(llvm::dbgs() << "\n!! can't resolve field: " << id << " in class type: " << storageClass << "\n";);

        return mlir_ts::FieldInfo();
    }

    MethodInfo *findMethod(mlir::StringRef name)
    {
        auto index = getMethodIndex(name);
        if (index >= 0)
        {
            return &methods[index];
        }

        for (auto &baseClass : baseClasses)
        {
            auto *method = baseClass->findMethod(name);
            if (method)
            {
                return method;
            }
        }

        return nullptr;
    }

    // as getMethodIndex: a static and an instance accessor may share a name
    int getAccessorIndex(mlir::StringRef name, bool preferStatic = false)
    {
        auto other = -1;
        for (auto index = 0; index < (int)accessors.size(); index++)
        {
            if (accessors[index].name != name)
            {
                continue;
            }

            if (accessors[index].isStatic == preferStatic)
            {
                return index;
            }

            if (other < 0)
            {
                other = index;
            }
        }

        return other;
    }

    int getAccessorIndexExact(mlir::StringRef name, bool isStatic)
    {
        auto index = getAccessorIndex(name, isStatic);
        return index >= 0 && accessors[index].isStatic == isStatic ? index : -1;
    }

    int getImplementIndex(mlir::StringRef name)
    {
        auto dist = std::distance(implements.begin(),
                                  std::find_if(implements.begin(), implements.end(), [&](ImplementInfo implementInfo) {
                                      return name == implementInfo.interface->fullName;
                                  }));
        return (signed)dist >= (signed)implements.size() ? -1 : dist;
    }
};

struct GenericClassInfo
{
  public:
    using TypePtr = std::shared_ptr<GenericClassInfo>;

    mlir::StringRef name;

    mlir::StringRef fullName;

    NamespaceInfo_TypePtr elementNamespace;

    llvm::SmallVector<TypeParameterDOM::TypePtr> typeParams;

    mlir_ts::ClassType classType;

    ClassLikeDeclaration classDeclaration;

    SourceFile sourceFile;
    // the text its code is in: not sourceFile for one declared from the text a module's object keeps
    SourceFile writtenIn;
    StringRef fileName;

    // see GenericFunctionInfo::declaredInFunction
    bool declaredInFunction = false;

    GenericClassInfo()
    {
    }
};

struct NamespaceInfo
{
  public:
    using TypePtr = std::shared_ptr<NamespaceInfo>;

    mlir::StringRef name;

    mlir::StringRef fullName;

    mlir_ts::NamespaceType namespaceType;

    llvm::StringMap<mlir_ts::FunctionType> functionTypeMap;

    // arrows and function expressions generated as returning nothing whose returns drop the value,
    // see FunctionPrototypeDOM::discardsReturnValue: a later prototype of one keeps it
    llvm::StringMap<bool> functionsDiscardingReturnValue;

    llvm::StringMap<FunctionEntry> functionMap;

    llvm::StringMap<GenericFunctionInfo::TypePtr> genericFunctionMap;

    llvm::StringMap<VariableDeclarationDOM::TypePtr> globalsMap;

    llvm::StringMap<llvm::StringMap<ts::VariableDeclarationDOM::TypePtr>> captureVarsMap;

    llvm::StringMap<llvm::StringMap<mlir::LocationAttr>> captureUsesMap;

    llvm::StringMap<llvm::SmallVector<mlir::typescript::FieldInfo>> localVarsInThisContextMap;

    llvm::StringMap<std::pair<mlir::Type, TypeNode>> typeAliasMap;

    llvm::StringMap<std::pair<llvm::SmallVector<TypeParameterDOM::TypePtr>, TypeNode>> genericTypeAliasMap;

    llvm::StringMap<mlir::StringRef> importEqualsMap;

    // `import b = a.weekend` of anything else (an enum, a function, a variable): b is that reference,
    // generated again where b is used, in this namespace
    llvm::StringMap<Node> importEqualsValueMap;

    // `import { a as b }`: b -> a, a name the imported module declares
    llvm::StringMap<mlir::StringRef> importAliasMap;

    llvm::StringMap<std::pair<mlir::Type, mlir::DictionaryAttr>> enumsMap;

    llvm::StringMap<ClassInfo::TypePtr> classesMap;

    llvm::StringMap<GenericClassInfo::TypePtr> genericClassesMap;

    llvm::StringMap<InterfaceInfo::TypePtr> interfacesMap;

    llvm::StringMap<GenericInterfaceInfo::TypePtr> genericInterfacesMap;

    llvm::StringMap<NamespaceInfo::TypePtr> namespacesMap;

    bool isFunctionNamespace;

    // `import * as M`: M has nothing in it, its names are the module's, which are at the top level
    bool isModuleImport = false;

    // a file with an `import` or an `export`: what it declares is in a namespace of its own (#1577)
    bool isModule = false;

    // `import { a as b } from "./m"`: b is m's a. The modules are several for a library built of several files.
    struct ImportBinding
    {
        llvm::SmallVector<NamespaceInfo::TypePtr> modules;
        std::string member;
    };
    llvm::StringMap<ImportBinding> importBindings;

    // the modules whose every export is a name here too, after this namespace's own names and its bindings:
    // `export * from "./m"`, a bare `import "./m"` (USER RULING on #1577), and the one behind an `import * as M`
    llvm::SmallVector<NamespaceInfo::TypePtr> openModules;

    NamespaceInfo::TypePtr parentNamespace;
};

#undef DEBUG_TYPE

#endif // MLIR_TYPESCRIPT_MLIRGENSTORE_H_
