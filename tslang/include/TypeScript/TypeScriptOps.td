#ifndef TYPESCRIPT_OPS
#define TYPESCRIPT_OPS

include "TypeScriptDialect.td"
include "TypeScriptTypes.td"
include "TypeScriptInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMEnums.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/CastInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"

// info:
// Commutative -  it actually represents. MLIR's Commutative trait tells canonicalizers/CSE "operand order doesn't matter, 
//  feel free to reorder to canonicalize/match commuted forms" — that's true for +, *, &, |, ^, but definitely false 
//  for -, /, %, **, and the shifts.

//===----------------------------------------------------------------------===//
// TypeScript op definitions
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

def ConstantOp : TypeScript_Op<"Constant",
    [ConstantLike, Pure]> {
  let summary = "constant";
  let description = [{
    The `constant` operation produces an SSA value equal to some constant
    specified by an attribute.
  }];

  let arguments = (ins AnyAttr:$value);
  let results = (outs AnyType:$constValue);

  let builders = [
    OpBuilder<(ins "TypedAttr":$value), [{
      build($_builder, $_state, value.getType(), value);
    }]>
  ];

  let hasFolder = 1;
}

def SymbolRefOp : TypeScript_Op<"SymbolRef", 
    [Pure]> {
  let summary = "symbol reference as constant";

  let arguments = (ins FlatSymbolRefAttr:$identifier);
  let results = (outs AnyType:$value);

  let hasCanonicalizer = 1;

  
}

def ThisSymbolRefOp : TypeScript_Op<"ThisSymbolRef", 
    [Pure]> {
  let summary = "symbol reference as to this member";

  let arguments = (ins TypeScript_AnyRefLike:$thisVal, FlatSymbolRefAttr:$identifier);
  let results = (outs TypeScript_AnyRefOrCallableOrNone:$value);

  let hasCanonicalizer = 1;

  
}

def VTableOffsetRefOp : TypeScript_Op<"VTableOffsetRef", 
    [Pure]> {
  let summary = "gets reference in vtable";

  let arguments = (ins TypeScript_AnyRefLike:$vtable, I32Attr:$index);
  let results = (outs TypeScript_AnyRefLike:$value);

  
}

def VirtualSymbolRefOp : TypeScript_Op<"VirtualSymbolRef", 
    [Pure]> {
  let summary = "symbol reference as to virtual static member";

  let arguments = (ins TypeScript_AnyRefLike:$vtable, I32Attr:$index, FlatSymbolRefAttr:$identifier);
  let results = (outs TypeScript_AnyRefOrCallable:$value);

  let hasCanonicalizer = 1;

  
}

def ThisVirtualSymbolRefOp : TypeScript_Op<"ThisVirtualSymbolRef", 
    [Pure]> {
  let summary = "symbol reference as to virtual this member";

  let arguments = (ins TypeScript_AnyRefLike:$thisVal, TypeScript_AnyRefLike:$vtable, I32Attr:$index, FlatSymbolRefAttr:$identifier);
  let results = (outs TypeScript_AnyRefOrCallable:$value);

  let hasCanonicalizer = 1;

  
}

def AccessorOp : TypeScript_Op<"Accessor", 
    []> {
  let summary = "symbol reference as to static accessor";

  let arguments = (ins OptionalAttr<FlatSymbolRefAttr>:$getAccessor, OptionalAttr<FlatSymbolRefAttr>:$setAccessor, Optional<AnyType>:$setValue);
  let results = (outs Optional<AnyType>:$value);

  let hasCanonicalizer = 1; 
}

def ThisAccessorOp : TypeScript_Op<"ThisAccessor", 
    []> {
  let summary = "accessor of class";

  let arguments = (ins AnyType:$thisVal, OptionalAttr<FlatSymbolRefAttr>:$getAccessor, OptionalAttr<FlatSymbolRefAttr>:$setAccessor, Optional<AnyType>:$setValue);
  let results = (outs Optional<AnyType>:$value);

  let hasCanonicalizer = 1;
}

def ThisIndirectAccessorOp : TypeScript_Op<"ThisIndirectAccessor", 
    []> {
  let summary = "accessor of object";

  let arguments = (ins AnyType:$thisVal, TypeScript_Function:$getAccessor, TypeScript_Function:$setAccessor, Optional<AnyType>:$setValue);
  let results = (outs Optional<AnyType>:$value);

  let hasCanonicalizer = 1;
}

def ThisIndexAccessorOp : TypeScript_Op<"ThisIndexAccessor", 
    []> {
  let summary = "index accessor of class";

  let arguments = (ins AnyType:$thisVal, AnyType:$index, OptionalAttr<FlatSymbolRefAttr>:$getAccessor, OptionalAttr<FlatSymbolRefAttr>:$setAccessor, Optional<AnyType>:$setValue);
  let results = (outs Optional<AnyType>:$value);

  let hasCanonicalizer = 1;
}

def ThisIndirectIndexAccessorOp : TypeScript_Op<"ThisIndirectIndexAccessor", 
    []> {
  let summary = "index accessor of object";

  let arguments = (ins AnyType:$thisVal, AnyType:$index, TypeScript_Function:$getAccessor, TypeScript_Function:$setAccessor, Optional<AnyType>:$setValue);
  let results = (outs Optional<AnyType>:$value);

  let hasCanonicalizer = 1;
}

def BoundIndirectAccessorOp : TypeScript_Op<"BoundIndirectAccessor", 
    []> {
  let summary = "accessor of interface";

  let arguments = (ins TypeScript_BoundFunction:$getAccessor, TypeScript_BoundFunction:$setAccessor, Optional<AnyType>:$setValue);
  let results = (outs Optional<AnyType>:$value);

  let hasCanonicalizer = 1;
}

def BoundIndirectIndexAccessorOp : TypeScript_Op<"BoundIndirectIndexAccessor", 
    []> {
  let summary = "index accessor of interface";

  let arguments = (ins AnyType:$index, TypeScript_BoundFunction:$getAccessor, TypeScript_BoundFunction:$setAccessor, Optional<AnyType>:$setValue);
  let results = (outs Optional<AnyType>:$value);

  let hasCanonicalizer = 1;
}

// reads memory: the vtable slot, and for a `v?: T` field stored as optional<T> its flag (see
// INTERFACE_OPTIONAL_STORAGE_TAG), so two accesses with a write between them are not one
def InterfaceSymbolRefOp : TypeScript_Op<"InterfaceSymbolRef", 
    [MemoryEffects<[MemRead]>]> {
  let summary = "symbol reference as to interface member";

  let arguments = (ins TypeScript_Interface:$interfaceVal, I32Attr:$index, AnyAttr:$identifier, OptionalAttr<BoolAttr>:$optional);
  let results = (outs TypeScript_AnyRefOrCallable:$funcOrFieldReference);

  let hasCanonicalizer = 1; 
}

def TypeRefOp : TypeScript_Op<"TypeRef", 
    [Pure]> {
  let summary = "symbol reference to type";

  let results = (outs AnyType:$value);

  let hasCanonicalizer = 1;
}

def NamespaceRefOp : TypeScript_Op<"NamespaceRef", 
    [Pure]> {
  let summary = "symbol reference to namespace";

  let arguments = (ins FlatSymbolRefAttr:$identifier);
  let results = (outs AnyType:$value);

  let hasCanonicalizer = 1;
}

def ClassRefOp : TypeScript_Op<"ClassRef", 
    [Pure]> {
  let summary = "symbol reference to class";

  let arguments = (ins FlatSymbolRefAttr:$identifier);
  let results = (outs TypeScript_Class:$value);

  let hasCanonicalizer = 1;
}

def InterfaceRefOp : TypeScript_Op<"InterfaceRef", 
    [Pure]> {
  let summary = "symbol reference to interface";

  let arguments = (ins FlatSymbolRefAttr:$identifier);
  let results = (outs TypeScript_Interface:$value);

  let hasCanonicalizer = 1;
}

def TypeScript_FuncOp : TypeScript_Op<"Func", [
  AffineScope, AutomaticAllocationScope, CallableOpInterface, FunctionOpInterface,
  IsolatedFromAbove, Symbol, RegionKindInterface
]> {
  let description = [{
    Example:

    ```mlir
    // External function definitions.
    ts.func @abort()
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name,
                       TypeAttrOf<TypeScript_Function>:$function_type,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       OptionalAttr<BoolAttr>:$personality,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs
  );
  let regions = (region AnyRegion:$body);

  let builders = [OpBuilder<(ins
    "StringRef":$name, "FunctionType":$type,
    CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs,
    CArg<"ArrayRef<DictionaryAttr>", "{}">:$argAttrs)
  >];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    Block *addEntryBlock();

    static FuncOp create(Location location, StringRef name, FunctionType type,
                         ArrayRef<NamedAttribute> attrs = {});
    static FuncOp create(Location location, StringRef name, FunctionType type,
                         ArrayRef<NamedAttribute> attrs,
                         ArrayRef<DictionaryAttr> argAttrs);

    bool isVarArg() {
        return getFunctionType().isVarArg();
    }

    /// Create a deep copy of this function and all of its blocks, remapping any
    /// operands that use values outside of the function using the map that is
    /// provided (leaving them alone if no entry is present). If the mapper
    /// contains entries for function arguments, these arguments are not
    /// included in the new function. Replaces references to cloned sub-values
    /// with the corresponding value that is copied, and adds those mappings to
    /// the mapper.
    FuncOp clone(IRMapping &mapper);
    FuncOp clone();

    /// Clone the internal blocks and attributes from this function into dest.
    /// Any cloned blocks are appended to the back of dest. This function
    /// asserts that the attributes of the current function and dest are
    /// compatible.
    void cloneInto(FuncOp dest, IRMapping &mapper);

    //===------------------------------------------------------------------===//
    // CallableOpInterface
    //===------------------------------------------------------------------===//

    /// Returns the region on the current operation that is callable. This may
    /// return null in the case of an external callable object, e.g. an external
    /// function.
    Region *getCallableRegion() { return isExternal() ? nullptr : &getBody(); }

    /// Returns the results types that the callable region produces when
    /// executed.
    ArrayRef<Type> getCallableResults() { return getFunctionType().getResults(); }

    /// Returns the argument attributes for all callable region arguments or
    /// null if there are none.
    ArrayAttr getCallableArgAttrs() {
        return getArgAttrs().value_or(nullptr);
    }

    /// Returns the result attributes for all callable region results or
    /// null if there are none.
    ArrayAttr getCallableResAttrs() {
        return getResAttrs().value_or(nullptr);
    }

    //===------------------------------------------------------------------===//
    // RegionKindInterface Methods
    //===------------------------------------------------------------------===//
    static ::mlir::RegionKind getRegionKind(unsigned index) {
      return ::mlir::RegionKind::SSACFG;
    }

    //===------------------------------------------------------------------===//
    // SymbolOpInterface Methods
    //===------------------------------------------------------------------===//

    bool isDeclaration() { return isExternal(); }

    //===------------------------------------------------------------------===//
    // FunctionOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Returns the argument types of this function.
    ArrayRef<Type> getArgumentTypes() { return getFunctionType().getInputs(); }

    /// Returns the result types of this function.
    ArrayRef<Type> getResultTypes() { return getFunctionType().getResults(); }
  }];

  let assemblyFormat =
      [{ $sym_name $function_type $body attr-dict }];
}

def TypeScript_NullOp : TypeScript_Op<"Null", [Pure]> {
  let summary = "Make an intermediate object whose value is null.";

  let description = [{
    ```
    null-op ::= `ts.null` `:` any-type
    ```

    #### Example:

    ```mlir
    %0 = ts.null : ts.any
    ```
  }];

  let arguments = (ins);

  let results = (outs
    TypeScript_Null:$result
  );

  let hasCanonicalizer = 1;

  
}

def TypeScript_UndefOp : TypeScript_Op<"Undef", [Pure]> {
  let summary = "Make an intermediate object whose value is undefined.";

  let description = [{
    Result Type is the type of object to make.

    ```
    undef-op ::= `ts.undef` `:` any-type
    ```

    #### Example:

    ```mlir
    %0 = ts.undef : f32
    ```
  }];

  let arguments = (ins);

  let results = (outs
    AnyType:$result
  );

  let hasCanonicalizer = 1;

  
}

def TypeScript_PrintOp : TypeScript_Op<"Print"> {
  let summary = "print operation";
  let description = [{
    The "print" builtin operation prints a given input string, and produces no results.
  }];

  let arguments = (ins Variadic<TypeScript_String>:$inputs);
}

def TypeScript_ConvertFOp : TypeScript_Op<"ConvertF"> {
  let summary = "format convert operation";
  let description = [{
    The "convertf" builtin operation to convert values into string with format.
  }];

  let arguments = (ins Index:$bufferSize, TypeScript_String:$format, Variadic<AnyType>:$inputs);
  let results = (outs TypeScript_String:$result);
}

def TypeScript_AssertOp : TypeScript_Op<"Assert"> {
  let summary = "Assert operation";
  let description = [{
    Assert operation

    Example:

    ```mlir
    assert %b, "Expected ... to be true"
    ```
  }];

  // `message`, when present, is a message known only at run time (`assert(ok, what + " failed")`)
  // and is shown instead of `msg`
  let arguments = (ins TypeScript_Boolean:$arg, Optional<TypeScript_String>:$message, StrAttr:$msg);

  let hasCanonicalizer = 1;
}

def TypeScript_ParseIntOp : TypeScript_Op<"parseInt"> {
  let summary = "Parse int operation";
  let description = [{
    Parse int operation

    Example:

    ```mlir
    %0 = parseInt %b, %base
    ```
  }];

  let arguments = (ins TypeScript_String:$arg, Optional<I32>:$base);
  // an integer of any width, or a type lowered to one (`<bigint>"7"`): the lowering saturates at its range
  let results = (outs AnyType:$res);
}

def TypeScript_ParseFloatOp : TypeScript_Op<"parseFloat"> {
  let summary = "Parse float operation";
  let description = [{
    Parse float operation

    Example:

    ```mlir
    %0 = parseFloat %b
    ```
  }];

  let arguments = (ins TypeScript_String:$arg);
  // a number, or a float of another width (`<f32>"2.5"`): the lowering converts strtod's double to it
  let results = (outs AnyType:$res);
}

def TypeScript_IsNaNOp : TypeScript_Op<"isNaN"> {
  let summary = "isNaN float operation";
  let description = [{
    isNaN float operation

    Example:

    ```mlir
    %0 = isNaN %b
    ```
  }];

  let arguments = (ins TypeScript_Number:$arg);
  let results = (outs TypeScript_Boolean:$res);
}

def TypeScript_TypeOfOp : TypeScript_Op<"TypeOf", [Pure]> {
  let summary = "name of type";
  let description = [{
    name of type
  }];

  let arguments = (ins AnyType:$value);
  let results = (outs TypeScript_String:$typeOf);
}

def TypeScript_TypeOfAnyOp : TypeScript_Op<"TypeOfAny", [Pure]> {
  let summary = "name of type from any";
  let description = [{
    name of type from any
  }];

  let arguments = (ins AnyType:$value);
  let results = (outs TypeScript_String:$typeOf);
}

def TypeScript_IsTupleOfLayoutOp : TypeScript_Op<"IsTupleOfLayout", [Pure]> {
  let summary = "whether an any holds a tuple of a type's layout";
  let description = [{
    True when the box $value holds a tuple whose fields have the names and types of $layoutType's:
    the TYPE_DESCR_LAYOUT of the box's tag is $layoutType's. A cast from `any` to an object type
    reads the box as that type's layout, which another tuple's is not (`{ n: 5 }` holds an s32).
  }];

  let arguments = (ins TypeScript_Any:$value, TypeAttr:$layoutType);
  let results = (outs TypeScript_Boolean:$res);
}

def TypeScript_AnyKeysAdapterOp : TypeScript_Op<"AnyKeysAdapter", [Pure]> {
  let summary = "the adapter that reads a key of the value an any holds";
  let description = [{
    The TYPE_DESCR_KEYS of the tag of the box $value: `(box: any, op: number, key: any, value: any) => any`,
    made for the type of the value (a tuple, class, interface or array) when it was boxed
    (MLIRGenImpl::ensureAnyKeysAdapter), or null when none was made for it.
  }];

  let arguments = (ins TypeScript_Any:$value);
  let results = (outs TypeScript_Opaque:$res);
}

def TypeScript_CheckMembersOp : TypeScript_Op<"CheckMembers"> {
  let summary = "checks a library class's layout against an importer's when the library loads";
  let description = [{
    Calls the runtime's `tslang_check_members`: every field of the $expected member table (the importer's
    view of the class, MEMBERS_EXPECTED_NAME) must be in $actual (the library's, found by symbol) at the same
    offset with the same type, and the instance size the library has ($actualSize, its `<class>.size`) must
    be $expectedSize. A mismatch prints what changed, naming $library and $className, and stops the
    program. A class with no table there (not exported, @value, @cpp) has only its size checked.
  }];

  let arguments = (ins TypeScript_Opaque:$expected, TypeScript_Opaque:$actual, TypeScript_String:$library,
                       TypeScript_String:$className, Index:$expectedSize, TypeScript_Opaque:$actualSize);
}

def TypeScript_ActualClassKeysOp : TypeScript_Op<"ActualClassKeys", [Pure]> {
  let summary = "the keys adapter of the actual class of an object";
  let description = [{
    The keys adapter of the class $object is an instance of (its vtable's CLASS_VTABLE_MEMBERS_SLOT, the
    table's `keys`), or null when that is the function this op is in (the class's own adapter asking) or
    the actual class has none. A class's keys adapter (MLIRGenImpl::makeAnyKeysAdapter) asks it first, so a
    subclass's object is read by its own keys.
  }];

  let arguments = (ins AnyType:$object);
  let results = (outs TypeScript_Opaque:$res);
}

def TypeScript_ActualClassTextOp : TypeScript_Op<"ActualClassText", [Pure]> {
  let summary = "a text of the actual class of an object";
  let description = [{
    What the class $object is an instance of is called: the text at $field of its member table's header
    (MEMBERS_HEADER_RTTI, its whole name, as `.rtti` has it; MEMBERS_HEADER_NAME, its own name), a constant of the
    module that defines the class. `x.constructor === B` and `x.constructor.name`.
  }];

  let arguments = (ins AnyType:$object, I32Attr:$field);
  let results = (outs TypeScript_String:$res);
}

def TypeScript_ActualClassValueOp : TypeScript_Op<"ActualClassValue", [Pure]> {
  let summary = "the actual class of an object, as a class value";
  let description = [{
    What the class $object is an instance of is, as a value of its type (a ClassValueType): the class value at
    MEMBERS_HEADER_CLASS_VALUE of its member table's header. `this.constructor` (#1974): a static read through it is
    the actual class's.
  }];

  let arguments = (ins AnyType:$object);
  let results = (outs AnyType:$res);
}

def TypeScript_ActualClassNumberOp : TypeScript_Op<"ActualClassNumber", [Pure]> {
  let summary = "the function that gives the number of an object of its actual class";
  let description = [{
    The function at MEMBERS_HEADER_NUMBER of the member table's header of the class $object is an instance of, `(o) =>
    number`, or null when the class has neither a [Symbol.toPrimitive] nor a valueOf that gives a number. The object's
    own class says it, wherever it was made: a list of the classes a module knows differs from one module to another,
    and the functions made for a cast are merged by the linker (#2617).
  }];

  let arguments = (ins AnyType:$object);
  let results = (outs TypeScript_Opaque:$res);
}

def TypeScript_InterfaceObjectBoxOp : TypeScript_Op<"InterfaceObjectBox"> {
  let summary = "the object an interface value holds, boxed as the type it was made of";
  let description = [{
    A box over the object of $interfaceVal with the type tag of what implements the interface (its vtable's
    INTERFACE_VTABLE_TYPE_SLOT), or undefined's when the vtable has none. It is on the stack and counts nothing: for
    the call it is given to, while $interfaceVal holds the object. An interface's keys adapter
    (MLIRGenImpl::makeAnyKeysAdapter) asks the object's own through it.
  }];

  let arguments = (ins TypeScript_Interface:$interfaceVal);
  let results = (outs TypeScript_Any:$res);
}

def TypeScript_AnyCallAdapterOp : TypeScript_Op<"AnyCallAdapter", [Pure]> {
  let summary = "the adapter that calls the function an any holds";
  let description = [{
    The TYPE_DESCR_CALL of the tag of the box $value, which holds a function (its `typeof` is
    "function"): `(box: any, args: any[]) => any`, made for the function's type when it was boxed
    (MLIRGenImpl::ensureAnyCallAdapter), or null when none was made for it.
  }];

  let arguments = (ins TypeScript_Any:$value);
  let results = (outs TypeScript_Opaque:$res);
}

def TypeScript_IsTypeTagOfOp : TypeScript_Op<"IsTypeTagOf", [Pure]> {
  let summary = "whether a type tag names an interface";
  let description = [{
    True when $tag (a union's type tag, ts.GetTypeInfoFromUnionOp) names $type: the TYPE_DESCR_LAYOUT
    of its descriptor is $type's. Every interface's tag reads "interface"; its descriptor says which
    (`"swim" in a`, `a instanceof Fish` for `a: Fish | Bird`). With $sameKind, when the type it names is of $type's kind
    (TYPE_KIND): a number of any width is one of `number`'s (`typeof x === "number"`).
  }];

  let arguments = (ins TypeScript_String:$tag, TypeAttr:$type, UnitAttr:$sameKind);
  let results = (outs TypeScript_Boolean:$res);
}

def TypeScript_TypeDescriptorOp : TypeScript_Op<"TypeDescriptor", [Pure]> {
  let summary = "type name from the static descriptor of a type";
  let description = [{
    Yields the type name of $descriptorType, as `typeof` reports it. The name is a pointer
    into a static per-type descriptor record, so consumers that only want the name treat
    this exactly like any other string, while consumers that want the record reach it at
    `name - sizeof(descriptor)` - see TYPE_DESCR_* in Defines.h.

    This is what produces the runtime type tag stored in an "any" box and in a tagged
    union, so every such tag points into a descriptor.
  }];

  let arguments = (ins TypeAttr:$descriptorType);
  let results = (outs TypeScript_String:$name);
}

def TypeScript_RetainOp : TypeScript_Op<"Retain"> {
  let summary = "take one reference to a value";
  let description = [{
    Records that a further owner now holds $reference, so that its heap blocks outlive the
    original owner. The mirror of `ts.Release`, and the two are only ever emitted in pairs.

    Under a memory model that is not reference counting this op is erased: a collector needs
    no help tracking who holds what, so ownership can be expressed once, in MLIRGen, without
    the insertion having to ask which model is in force.

    Retaining a *reference* stops at the block it names. Only values held inline - tuples,
    optionals, tagged unions - propagate the retain to what they contain, because copying one
    really does duplicate every reference it holds.
  }];

  let arguments = (ins AnyType:$reference);
}

def TypeScript_ReleaseOp : TypeScript_Op<"Release"> {
  let summary = "drop one reference to a value";
  let description = [{
    Gives up one owner's claim on $reference. When it was the last, the value is destroyed -
    what it owns is released in turn - and its block freed.

    Erased under a memory model that is not reference counting, like `ts.Retain`.
  }];

  let arguments = (ins AnyType:$reference);
}

def TypeScript_MarkSharedOp : TypeScript_Op<"MarkShared"> {
  let summary = "mark a value, and every block it reaches, shared between threads";
  let description = [{
    `Shared.share(v)`: sets the shared bit (Defines.h, beside HEAP_BLOCK_IMMORTAL) in the header
    of every counted block $value reaches - the blocks its release would give back - so that
    their count changes are atomic from here on and other threads may take and drop references
    to them. A block already shared stops the walk, which is also what ends it on a cycle, and an
    immortal one is left alone. Takes no reference and keeps none.

    What is stored into a shared object afterwards is not marked by this: it has to be shared
    first (or be stored into a field of an `@atomic` class, which marks what it is given - but
    not an element pushed into an array such a field holds).

    Erased under a memory model that keeps no counts.
  }];

  let arguments = (ins AnyType:$value);
}

def TypeScript_RetainSlotOp : TypeScript_Op<"RetainSlot"> {
  let summary = "take one reference to the value held in a slot";
  let description = [{
    `ts.Retain` for a value that is already in memory: $slot addresses the storage rather than
    naming the value. That is the form MLIRGen has at a variable declaration and at scope exit,
    and it is also the form the per-type routines take, so nothing has to be spilled to an
    alloca on the way.

    Erased under a memory model that is not reference counting - and erased whole, taking the
    load with it, which is why ownership insertion can use it in a collected build without
    leaving dead reads behind.
  }];

  let arguments = (ins TypeScript_Ref:$slot);
}

def TypeScript_ReleaseSlotOp : TypeScript_Op<"ReleaseSlot"> {
  let summary = "drop one reference to the value held in a slot";
  let description = [{
    The mirror of `ts.RetainSlot`, and `ts.Release` addressed by storage. When the released
    reference was the last, the value is destroyed and its block freed.

    Erased under a memory model that is not reference counting.
  }];

  let arguments = (ins TypeScript_Ref:$slot);
}

def TypeScript_RetainCellOp : TypeScript_Op<"RetainCell"> {
  let summary = "take one reference to a captured variable's storage";
  let description = [{
    A variable a closure captures by reference does not live in the frame: its storage is a
    heap block of its own - a *cell* - so that the frame and every closure over it read and
    write the same value. $slot addresses that cell, and this records one more owner of the
    cell itself, not of the value inside it.

    That is what separates this from `ts.RetainSlot`, which addresses storage in order to
    reach the value in it. A cell has two kinds of owner: the frame that declared the
    variable, and each capture box that captured it.

    Erased under a memory model that is not reference counting.
  }];

  let arguments = (ins TypeScript_Ref:$slot);
}

def TypeScript_ReleaseCellOp : TypeScript_Op<"ReleaseCell"> {
  let summary = "drop one reference to a captured variable's storage";
  let description = [{
    The mirror of `ts.RetainCell`. When the dropped reference was the cell's last, the value
    in the cell is released and the cell freed - in that order, because releasing the value
    reads the cell.

    A scope exit releasing a captured local emits this rather than `ts.ReleaseSlot`: the
    frame is giving up the *cell*, and the value inside it outlives the frame whenever a
    closure does. Assigning to the variable still releases the old value with
    `ts.ReleaseSlot`, which is the other question and unaffected.

    Erased under a memory model that is not reference counting.
  }];

  let arguments = (ins TypeScript_Ref:$slot);
}

def TypeScript_ReleaseContentsOp : TypeScript_Op<"ReleaseContents"> {
  let summary = "give back what a stack object owns, keeping the object";
  let description = [{
    A promoted object (docs/superpowers/specs/2026-10-18-stack-promotion-design.md) lives in its
    function's frame, so nothing frees it, and its immortal header keeps every release from
    destroying it. This gives back what its fields own - under rc and own, where something does;
    nothing under gc and none - and leaves the object in place. With `reset`, it also zeroes the
    object, making it a fresh one: that is what stands where the allocation was, once the
    allocation itself is moved to the entry block.
  }];

  let arguments = (ins AnyType:$instance, UnitAttr:$reset);
}

def TypeScript_MakeImmortalOp : TypeScript_Op<"MakeImmortal", [AllTypesMatch<["value", "result"]>]> {
  let summary = "the same value, its block marked immortal";
  let description = [{
    -mm=own (docs/superpowers/specs/2026-10-25-own-immortal-keepers-design.md): a value an
    append-only global keeps for good. Its block - an object's, a string's, an array's header, a
    bound function's `this` - is marked HEAP_BLOCK_IMMORTAL, unless it is null or immortal already,
    so every release skips it. The result is that value, immortal: owned by no one. With `assumed`
    nothing is marked: the value is a parameter its callers made immortal.

    Only OwnershipSignaturePass makes it; under the other models it is never there.
  }];

  let arguments = (ins AnyType:$value, UnitAttr:$assumed);
  let results = (outs AnyType:$result);
}

def TypeScript_MarkImmortalCellOp : TypeScript_Op<"MarkImmortalCell"> {
  let summary = "mark a captured variable's cell immortal";
  let description = [{
    The cell of a variable a closure captures, when that closure is kept for good and borrows the
    cell from the frame that declared it (-mm=own, MakeImmortal): the frame's release of the cell
    then skips it.
  }];

  let arguments = (ins TypeScript_Ref:$slot);
}

def TypeScript_TakeOutOfFieldOp : TypeScript_Op<"TakeOutOfField"> {
  let summary = "hand a field's value over before its object is released";
  let description = [{
    -mm=own: `this.head = this.head.next`. The place that holds `object` is about to be given the
    value `field` (a field of `object`) holds, and its release of `object` comes right after this.
    A mortal `object` is freed by that release, so its field is emptied here and the release frees
    nothing of the value. An immortal `object` (one an append-only global keeps, MakeImmortal)
    is not freed: it keeps its field, and the value, which two places hold from then on, is made
    immortal too. An `object` with extra owners (--own-fallback=count) is not freed either: the
    release takes one of them, `object` keeps its field, and the value gains an extra owner.
    `object` may be an array and `field` its element, `b[i] = { v, next: b[i] }`: the array is not
    released, the element is given another value next, and it is emptied whatever owns the array.

    With `__own_field_keeps_value` the field keeps the value whatever owns `object`: whoever read it gets
    an extra owner of it (`const h = this.h; if (b) this.h = null; return h`).

    Only OwnershipInferencePass and OwnershipSignaturePass make it; under the other models it is never there.
  }];

  let arguments = (ins AnyType:$object, TypeScript_Ref:$field);
}

def TypeScript_SizeOfOp : TypeScript_Op<"SizeOf", [Pure]> {
  let summary = "size of type";
  let description = [{
    size of type
  }];

  let arguments = (ins TypeAttr:$type);
  let results = (outs Index:$size);
}

def TypeScript_NewOp : TypeScript_Op<"New"> {
  let summary = "allocate in memory";
  let description = [{
    allocate in memory
  }];

  let arguments = (ins OptionalAttr<BoolAttr>:$stackAlloc);
  let results = (outs Res<TypeScript_AnyClassOrValueRef, "", [MemAlloc]>:$instance);

  
}

def TypeScript_NewInterfaceOp : TypeScript_Op<"NewInterface"> {
  let summary = "create new interface";
  let description = [{
    create new interface
  }];

  let arguments = (ins TypeScript_AnyRefLike:$thisVal, TypeScript_AnyRefLike:$interfaceVTable);
  let results = (outs TypeScript_Interface:$instance);

  
}

def ExtractInterfaceThisOp : TypeScript_Op<"ExtractInterfaceThis", 
    [Pure]> {
  let summary = "extract interface this  ref.";

  let arguments = (ins TypeScript_Interface:$interfaceVal);
  let results = (outs TypeScript_Opaque:$thisVal);

  
}

def ExtractInterfaceVTableOp : TypeScript_Op<"ExtractInterfaceVTable", 
    [Pure]> {
  let summary = "extract interface vtable";

  let arguments = (ins TypeScript_Interface:$interfaceVal);
  let results = (outs TypeScript_Opaque:$vtableVal);

  
}

def TypeScript_CreateTupleOp : TypeScript_Op<"CreateTuple"> {
  let summary = "create tuple";
  let description = [{
    create tuple
  }];

  let arguments = (ins Variadic<AnyType>:$items);
  let results = (outs TypeScript_Tuple:$instance);

  
}

def TypeScript_DeconstructTupleOp : TypeScript_Op<"DeconstructTuple"> {
  let summary = "deconstruct tuple";
  let description = [{
    deconstruct tuple
  }];

  let arguments = (ins TypeScript_TupleLike:$instance);
  let results = (outs Variadic<AnyType>:$results);

  
}

def TypeScript_CreateArrayOp : TypeScript_Op<"CreateArray", [
    AllTypesMatch<["items"]>    
]> {
  let summary = "create array";
  let description = [{
    create array
  }];

  let arguments = (ins Variadic<AnyType>:$items);
  let results = (outs Res<TypeScript_Array, "", [MemAlloc]>:$instance);

  
}

def TypeScript_NewEmptyArrayOp : TypeScript_Op<"NewEmptyArray"> {
  let summary = "create empty array";
  let description = [{
    create empty array
  }];

  let arguments = (ins );
  let results = (outs Res<TypeScript_Array, "", [MemAlloc]>:$instance);

  
}

def TypeScript_NewArrayOp : TypeScript_Op<"NewArray"> {
  let summary = "allocate in memory few instances";
  let description = [{
    allocate in memory few instances
  }];

  let arguments = (ins Index:$count);
  let results = (outs Res<TypeScript_Array, "", [MemAlloc]>:$instance);

  
}

def TypeScript_DeleteOp : TypeScript_Op<"Delete"> {
  let summary = "delete allocated in memory";
  let description = [{
    delete allocated in memory
  }];

  let arguments = (ins Arg<TypeScript_AnyRefLike, "", [MemFree]>:$reference);
  let results = (outs );

  
}

def TypeScript_CallOp : TypeScript_Op<"Call", [CallOpInterface, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "call operation";
  let description = [{
    The `call` operation represents a direct call to a function that is within
    the same symbol scope as the call.

    Example:

    ```mlir
    %2 = call @my_add(%0, %1) : (f32, f32) -> f32
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$callOperands,
                   OptionalAttr<DictArrayAttr>:$arg_attrs,
                   OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>:$results);

  let builders = [
    OpBuilder<(ins "FuncOp":$callee, CArg<"ValueRange", "{}">:$callOperands), [{
      $_state.addOperands(callOperands);
      $_state.addAttribute("callee", SymbolRefAttr::get(callee));
      $_state.addTypes(callee.getFunctionType().getResults());
    }]>,
    OpBuilder<(ins "SymbolRefAttr":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$callOperands), [{
      $_state.addOperands(callOperands);
      $_state.addAttribute("callee", callee);
      $_state.addTypes(results);
    }]>,
    OpBuilder<(ins "StringAttr":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$callOperands), [{
      build($_builder, $_state, SymbolRefAttr::get(callee), results, callOperands);
    }]>,
    OpBuilder<(ins "StringRef":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$callOperands), [{
      build($_builder, $_state, SymbolRefAttr::get($_builder.getContext(), callee), results,
            callOperands);
    }]>];

  let extraClassDeclaration = [{
    /// Get the argument operands to the called function.
    operand_range getArgOperands()
    {
      return {arg_operand_begin(), arg_operand_end()};
    }

    MutableOperandRange getArgOperandsMutable() {
      return getCallOperandsMutable();
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    CallInterfaceCallable getCallableForCallee() { return (*this)->getAttrOfType<SymbolRefAttr>("callee"); }

    void setCalleeFromCallable(CallInterfaceCallable callee) { (*this)->setAttr("callee", callee.get<SymbolRefAttr>()); }
  }];
}

def TypeScript_CallIndirectOp : TypeScript_Op<"CallIndirect", [
      CallOpInterface,
      DeclareOpInterfaceMethods<SymbolUserOpInterface>,
      TypesMatchWith<"callee result types match result types",
                     "callee", "results",
                     "(isa<HybridFunctionType>($_self) ? cast<HybridFunctionType>($_self).getResults() : cast<FunctionType>($_self).getResults())">
    ]> {
  let summary = "indirect call operation";
  let description = [{
    The `call_indirect` operation represents an indirect call to a value of
    function type. Functions are first class types in MLIR, and may be passed as
    arguments and merged together with block arguments. The operands and result
    types of the call must match the specified function type.
  }];

  let arguments = (ins TypeScript_Callable:$callee, Variadic<AnyType>:$callOperands,
                   OptionalAttr<DictArrayAttr>:$arg_attrs,
                   OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>:$results);

  let builders = [
    OpBuilder<(ins "Value":$callee, CArg<"ValueRange", "{}">:$callOperands), [{
      $_state.operands.push_back(callee);
      $_state.addOperands(callOperands);
      if (auto funcType = dyn_cast<FunctionType>(callee.getType()))
      {
        $_state.addTypes(funcType.getResults());
      }
      else if (auto hybridFuncType = dyn_cast<mlir::typescript::HybridFunctionType>(callee.getType()))
      {
        $_state.addTypes(hybridFuncType.getResults());
      }
      else
      {
          // every current caller of this builder already guarantees callee is one
          // of the two cases above (or passes an explicit TypeRange via the other
          // builder instead); leave results empty rather than crash if that ever
          // stops being true.
      }
    }]>,
    OpBuilder<(ins "TypeRange":$results, "Value":$callee,
      CArg<"ValueRange", "{}">:$callOperands), [{
      build($_builder, $_state, results, callee, callOperands, /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>];

  let extraClassDeclaration = [{
    /// Get the argument operands to the called function.
    operand_range getArgOperands() {
      return {arg_operand_begin(), arg_operand_end()};
    }

    MutableOperandRange getArgOperandsMutable() {
      return getCallOperandsMutable();
    }

    operand_iterator arg_operand_begin() { return ++operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    CallInterfaceCallable getCallableForCallee() { return getCallee(); }

    void setCalleeFromCallable(CallInterfaceCallable callee) {
      setOperand(0, callee.get<Value>());
    }
  }];

  let hasCanonicalizer = 1;


}

def TypeScript_InvokeOp : TypeScript_Op<"Invoke", [
                      AttrSizedOperandSegments,
                      DeclareOpInterfaceMethods<BranchOpInterface>,
                      Terminator
                      ]> {
  let arguments = (ins OptionalAttr<FlatSymbolRefAttr>:$callee,
                   Variadic<AnyType>:$callOperands,
                   Variadic<AnyType>:$normalDestOperands,
                   Variadic<AnyType>:$unwindDestOperands);
  let results = (outs Variadic<AnyType>:$results);
  let successors = (successor AnySuccessor:$normalDest,
                              AnySuccessor:$unwindDest);

  let builders = [
    OpBuilder<(ins "TypeRange":$tys, "FlatSymbolRefAttr":$callee,
      "ValueRange":$ops, "Block*":$normal, "ValueRange":$normalOps,
      "Block*":$unwind, "ValueRange":$unwindOps),
    [{
      $_state.addAttribute("callee", callee);
      build($_builder, $_state, tys, ops, normal, normalOps, unwind, unwindOps);
    }]>,
    OpBuilder<(ins "TypeRange":$tys, "ValueRange":$ops, "Block*":$normal,
      "ValueRange":$normalOps, "Block*":$unwind, "ValueRange":$unwindOps),
    [{
      build($_builder, $_state, tys, /*callee=*/FlatSymbolRefAttr(), ops, normalOps,
            unwindOps, normal, unwind);
    }]>];
  let hasVerifier = 1;
}

// Ends the block of a load or a store through an interface's field inside a `try` (mayCallInterfaceAccessor):
// the slot may name a cell, whose getter or setter the access calls once lowered to LLVM, where it is an invoke
// unwinding to `unwindDest`. Until then this edge keeps the landing block, which may have no other predecessor,
// and shows the analyses that the access may leave for it. Lowered to a branch to `normalDest`.
def TypeScript_AccessorUnwindEdgeOp : TypeScript_Op<"AccessorUnwindEdge", [
                      DeclareOpInterfaceMethods<BranchOpInterface>,
                      Terminator
                      ]> {
  let successors = (successor AnySuccessor:$normalDest,
                              AnySuccessor:$unwindDest);
}

def TypeScript_InvokeHybridOp : TypeScript_Op<"InvokeHybrid", [
                      AttrSizedOperandSegments,
                      DeclareOpInterfaceMethods<BranchOpInterface>,
                      Terminator]> {
  let arguments = (ins TypeScript_HybridFunction:$callee,
                   Variadic<AnyType>:$callOperands,
                   Variadic<AnyType>:$normalDestOperands,
                   Variadic<AnyType>:$unwindDestOperands);
  let results = (outs Variadic<AnyType>:$results);
  let successors = (successor AnySuccessor:$normalDest,
                              AnySuccessor:$unwindDest);
}

def TypeScript_SymbolCallInternalOp : TypeScript_Op<"SymbolCallInternal",
    [CallOpInterface, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "symbol call internal operation";
  let description = [{
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$callOperands,
                   OptionalAttr<DictArrayAttr>:$arg_attrs,
                   OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>:$results);

  let builders = [
    OpBuilder<(ins "FuncOp":$callee, CArg<"ValueRange", "{}">:$callOperands), [{
      $_state.addOperands(callOperands);
      $_state.addAttribute("callee", SymbolRefAttr::get(callee));
      $_state.addTypes(callee.getFunctionType().getResults());
    }]>,
    OpBuilder<(ins "SymbolRefAttr":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$callOperands), [{
      $_state.addOperands(callOperands);
      $_state.addAttribute("callee", callee);
      $_state.addTypes(results);
    }]>,
    OpBuilder<(ins "StringRef":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$callOperands), [{
      build($_builder, $_state, SymbolRefAttr::get($_builder.getContext(), callee), results,
            callOperands);
    }]>,
    OpBuilder<(ins "TypeRange":$results, "FlatSymbolRefAttr":$callee,
      CArg<"ValueRange", "{}">:$callOperands), [{
      build($_builder, $_state, results, callee, callOperands, /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>];

  let extraClassDeclaration = [{
    /// Get the argument operands to the called function.
    operand_range getArgOperands()
    {
      return {arg_operand_begin(), arg_operand_end()};
    }

    MutableOperandRange getArgOperandsMutable() {
      return getCallOperandsMutable();
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    CallInterfaceCallable getCallableForCallee() { return (*this)->getAttrOfType<SymbolRefAttr>("callee"); }

    void setCalleeFromCallable(CallInterfaceCallable callee) { (*this)->setAttr("callee", callee.get<SymbolRefAttr>()); }
  }];
}

def TypeScript_CallInternalOp : TypeScript_Op<"CallInternal",
    [CallOpInterface]> {
  let summary = "call internal operation";
  let description = [{
  }];

  let arguments = (ins Variadic<AnyType>:$callOperands,
                   OptionalAttr<DictArrayAttr>:$arg_attrs,
                   OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>:$results);

  let builders = [
    OpBuilder<(ins "Value":$callee, CArg<"ValueRange", "{}">:$callOperands), [{
      $_state.operands.push_back(callee);
      $_state.addOperands(callOperands);
      $_state.addTypes(cast<FunctionType>(callee.getType()).getResults());
    }]>];

  let extraClassDeclaration = [{
    /// Get the argument operands to the called function.
    operand_range getArgOperands()
    {
      return {arg_operand_begin(), arg_operand_end()};
    }

    MutableOperandRange getArgOperandsMutable() {
      return getCallOperandsMutable();
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    CallInterfaceCallable getCallableForCallee() { return getOperand(0); }

    void setCalleeFromCallable(CallInterfaceCallable callee) {
      setOperand(0, callee.get<Value>());
    }
  }];
}

def TypeScript_CallHybridInternalOp : TypeScript_Op<"CallHybridInternal",
    [CallOpInterface, MemRefsNormalizable,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>,
     TypesMatchWith<"callee input types match argument types",
                    "callee", "callOperands",
                    "cast<mlir::typescript::HybridFunctionType>($_self).getInputs()">,
     TypesMatchWith<"callee result types match result types",
                    "callee", "results",
                    "cast<mlir::typescript::HybridFunctionType>($_self).getResults()">
    ]> {
  let summary = "call (hybrid) internal operation";
  let description = [{
  }];

  let arguments = (ins TypeScript_HybridFunction:$callee, Variadic<AnyType>:$callOperands,
                   OptionalAttr<DictArrayAttr>:$arg_attrs,
                   OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>:$results);

  let builders = [
    OpBuilder<(ins "TypeRange":$results, "Value":$callee,
      CArg<"ValueRange", "{}">:$callOperands), [{
      build($_builder, $_state, results, callee, callOperands, /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>];

  let extraClassDeclaration = [{
    /// Get the argument operands to the called function.
    operand_range getArgOperands()
    {
      return {arg_operand_begin(), arg_operand_end()};
    }

    MutableOperandRange getArgOperandsMutable() {
      return getCallOperandsMutable();
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    CallInterfaceCallable getCallableForCallee() { return getCallee(); }

    void setCalleeFromCallable(CallInterfaceCallable callee) {
      setOperand(0, callee.get<Value>());
    }
  }];
}

def TypeScript_CaptureOp : TypeScript_Op<"Capture", []> {
  let summary = "capture variables";

  let arguments = (ins Arg<Variadic<AnyType>, "", [MemRead]>:$captured);
  let results = (outs Res<AnyType, "", [MemAlloc, MemWrite]>);
}

def TypeScript_ParamOp : TypeScript_Op<"Param", []> {
  let summary = [{
    Allocate an parameter object in memory.
  }];

  let description = [{

    ```mlir
    %0 = ts.param : f32
    ```
  }];

  let arguments = (ins
    AnyType:$argValue, OptionalAttr<BoolAttr>:$captured, OptionalAttr<IndexAttr>:$diArgNumber
  );

  let results = (outs
    Res<TypeScript_AnyRefLike, "", [MemAlloc]>:$reference
  );
}

def TypeScript_ParamOptionalOp : TypeScript_Op<"ParamOpt", [SingleBlockImplicitTerminator<"typescript::ParamDefaultValueOp">]> {
  let summary = [{
    Allocate an parameter object in memory.
  }];

  let description = [{

    ```mlir
    %0 = ts.param_opt : !ts.optional<f32>
    ```
  }];

  let arguments = (ins
    TypeScript_AnyOptional:$argValue, OptionalAttr<BoolAttr>:$captured, OptionalAttr<IndexAttr>:$diArgNumber
  );

  let results = (outs
    Res<TypeScript_AnyRefLike, "", [MemAlloc]>:$reference
  );

  let regions = (region AnyRegion:$defaultValueRegion);

  let extraClassDeclaration = [{
    OpBuilder getDefaultValueBuilder(OpBuilder::Listener *listener = nullptr) {
      Block* body = getBody(0);
      return OpBuilder::atBlockEnd(body, listener);
    }
  }];

}

def TypeScript_ParamDefaultValueOp : TypeScript_Op<"DefaultValue", [Pure, ReturnLike, Terminator,
                               ParentOneOf<["ParamOptionalOp"]>]> {
  let arguments = (ins Variadic<AnyType>:$results);

  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>]; 
}

def TypeScript_VariableOp : TypeScript_Op<"Variable", []> {
  let summary = [{
    Allocate an object in stack or heap memory.
  }];

  let description = [{

    ```mlir
    %0 = ts.constant ...

    %1 = ts.variable : f32
    %2 = ts.variable init(%0): f32
    ```
  }];

  let arguments = (ins
    Optional<AnyType>:$initializer, OptionalAttr<BoolAttr>:$captured, OptionalAttr<IndexAttr>:$diArgNumber
  );

  let results = (outs
    Res<TypeScript_Ref, "", [MemAlloc]>:$reference
  );

  
}

def TypeScript_DebugVariableOp : TypeScript_Op<"DebugVariable", []> {
  let summary = [{
    Placeholder to Generate DebugInfo for constant values.
  }];

  let description = [{

    ```mlir
    %0 = ts.constant ...

    %1 = ts.debug_variable : f32
    ```
  }];

  let arguments = (ins
    AnyType:$initializer
  );

  let results = (outs
  ); 
}

def TypeScript_DefaultOp : TypeScript_Op<"Default"> {
  let description = [{
    Example:
      ts.default : i32
  }];
  let arguments = (ins );
  let results = (outs AnyType:$res);
}

// Not Pure: lowering (ValueOptionalOpLowering) routes through CastLogicHelper::cast(), the
// generic dispatcher that can call ch.MemoryAlloc via castToAny/castToArrayType depending on
// the boxed type - see TypeScript_CreateUnionInstanceOp.
def TypeScript_OptionalValueOp : TypeScript_Op<"OptionalValue",
    [TypesMatchWith<"type of 'value' matches element type of 'optional'",
                     "res", "in",
                     "cast<OptionalType>($_self).getElementType()">]> {
  let description = [{
    Example:
      ts.optional_value %v : i32 to ts.optional<i32>

    With $hasValue the optional holds the value only when that is true, and is undefined otherwise (what `pop` of an
    array that may be empty gives; $in is zeroed then).
  }];
  let arguments = (ins AnyType:$in, Optional<TypeScript_Boolean>:$hasValue);
  let results = (outs TypeScript_AnyOptional:$res);

  let builders = [
    OpBuilder<(ins "mlir::Type":$res, "mlir::Value":$in), [{
      build($_builder, $_state, res, in, mlir::Value());
    }]>
  ];
}

def TypeScript_OptionalUndefOp : TypeScript_Op<"OptionalUndef", [Pure]> {
  let description = [{
    Example:
      ts.optional_undef : ts.optional<i32>
  }];
  let arguments = (ins );
  let results = (outs TypeScript_AnyOptional:$res);
}

def TypeScript_HasValueOp : TypeScript_Op<"HasValue", [Pure]> {
  let description = [{
    Example:
      ts.has_value %v : ts.optional<i32> to bool
  }];
  let arguments = (ins TypeScript_AnyOptional:$in);
  let results = (outs TypeScript_Boolean:$res);
}

def TypeScript_ValueOp : TypeScript_Op<"Value",
    [Pure, TypesMatchWith<"type of 'value' matches element type of 'optional'",
                     "in", "res",
                     "cast<OptionalType>($_self).getElementType()">]> {
  let description = [{
    Example:
      ts.value %v : ts.optional<i32> to i32
  }];
  let arguments = (ins TypeScript_AnyOptional:$in);
  let results = (outs AnyType:$res);

  let hasCanonicalizer = 1;
}

def TypeScript_ValueOrDefaultOp : TypeScript_Op<"ValueOrDefault",
    [Pure, TypesMatchWith<"type of 'value' matches element type of 'optional'",
                     "in", "res",
                     "cast<OptionalType>($_self).getElementType()">]> {
  let description = [{
    Example:
      ts.value_of_default %v : ts.optional<i32> to i32
  }];
  let arguments = (ins TypeScript_AnyOptional:$in);
  let results = (outs AnyType:$res);
}

def TypeScript_OptionalValueOrDefaultOp : TypeScript_Op<"OptValueOrDefault", [SingleBlockImplicitTerminator<"typescript::ResultOp">]> {
  let summary = [{
  }];

  let description = [{

    ```mlir
    %0 = ts.opt_value_or_default : !ts.optional<f32>
    ```
  }];

  let arguments = (ins
    TypeScript_AnyOptional:$argValue
  );

  let results = (outs
    AnyType:$value
  );

  let regions = (region AnyRegion:$defaultValueRegion);

  let extraClassDeclaration = [{
    OpBuilder getDefaultValueBuilder(OpBuilder::Listener *listener = nullptr) {
      Block* body = getBody(0);
      return OpBuilder::atBlockEnd(body, listener);
    }
  }];

}

def TypeScript_AllocaOp : TypeScript_Op<"Alloca", []> {
  let summary = [{
    Allocate an object in stack memory.
  }];

  let arguments = (ins
    Index:$count
  );

  let results = (outs
    Res<TypeScript_Ref, "", [MemAlloc<AutomaticAllocationScopeResource>]>:$reference
  );

  
}

// TODO: add verify logic to match types for BoundRef and BoundFunction
def TypeScript_StoreOp : TypeScript_Op<"Store", []> {
  let summary = "stores the value into the reference";
  let description = [{
    The `store` operation stores the value into the reference storage.
  }];

  let arguments = (ins AnyType:$value, Arg<TypeScript_RefOrBoundRefOrValueRef, "the reference to store to", [MemWrite]>:$reference);

}

def TypeScript_SwapOp : TypeScript_Op<"Swap", [AllTypesMatch<["first", "second"]>]> {
  let summary = "exchanges the values of two places";
  let description = [{
    `[p, q] = [q, p]` of two elements or fields: each place takes the other's value. Every value
    keeps exactly one place, so nothing is retained, released or dropped, in any memory model
    (own spec 42).
  }];

  let arguments = (ins
    Arg<TypeScript_Ref, "the first place", [MemRead, MemWrite]>:$first,
    Arg<TypeScript_Ref, "the second place", [MemRead, MemWrite]>:$second
  );
}

def TypeScript_LoadOp : TypeScript_Op<"Load", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "loads the value from the reference type";
  let description = [{
    The `load` operation loads the value from the reference value. It reads the reference; one that is
    a statement of its own (`iface.field;`, marked __getter_statement) may call a getter and is kept.
  }];

  let arguments = (ins TypeScript_RefOrBoundRefOrValueRef:$reference);
  let results = (outs AnyType:$result);
  

  let hasCanonicalizer = 1;
}

def TypeScript_ExtractPropertyOp : TypeScript_Op<"ExtractProperty", [Pure]> {
  let description = [{
    ```mlir
    %2 = ts.extract_property %1, %2 : f32
    ```
  }];

  let arguments = (ins
    TypeScript_AnyStructLike:$object,
    DenseI64ArrayAttr:$position
  );

  let results = (outs
    AnyType:$result
  );

  
}

def TypeScript_InsertPropertyOp : TypeScript_Op<"InsertProperty"> {
  let description = [{
    ```mlir
    ts.insert_property %1, %2, %3
    ```
  }];

  let arguments = (ins
    AnyType:$value,
    TypeScript_AnyStructLike:$object,
    DenseI64ArrayAttr:$position
  );

  let results = (outs 
    TypeScript_AnyStructLike:$res
  );
}

def TypeScript_ElementRefOp : TypeScript_Op<"ElementRef"> {
  let description = [{
    ```mlir
    %3 = ts.element_ref %1, %2 : !ts.ref<f32>
    ```
  }];

  let arguments = (ins
    TypeScript_ArrayLike:$array,
    I32:$index
  );

  let results = (outs
    TypeScript_Ref:$result
  );

  
}

def TypeScript_PropertyRefOp : TypeScript_Op<"PropertyRef"> {
  let description = [{
    ```mlir
    %2 = ts.property_ref %1, %2 : !ts.ref<f32>
    ```
  }];

  let arguments = (ins
    TypeScript_AnyStructRefLike:$objectRef,
    I32Attr:$position
  );

  let results = (outs
    TypeScript_RefOrBoundRef:$result
  );

  
}

def TypeScript_PointerOffsetRefOp : TypeScript_Op<"PointerOffsetRef"> {
  let description = [{
    ```mlir
    %3 = ts.pointer_offset_ref %1, %2 : !ts.ref<f32>
    ```
  }];

  let arguments = (ins
    TypeScript_Ref:$ref,
    Index:$index
  );

  let results = (outs
    TypeScript_Ref:$result
  );

  
}

def TypeScript_StoreBoundRefOp : TypeScript_Op<"StoreBoundRef", []> {
  let summary = "stores the value into the bound reference";
  let description = [{
    The `store` operation stores the value into the bound reference storage.
  }];

  let arguments = (ins AnyType:$value, Arg<TypeScript_BoundRef, "the bound reference to store to", [MemWrite]>:$reference);
  
}

def TypeScript_LoadBoundRefOp : TypeScript_Op<"LoadBoundRef", []> {
  let summary = "loads the value from the bound reference type";
  let description = [{
    The `load` operation loads the value from the bound reference value.
  }];

  let arguments = (ins Arg<TypeScript_BoundRef, "the bound reference to load from", [MemRead]>:$reference);
  let results = (outs AnyType:$result);
  
}

def TypeScript_CreateBoundRefOp : TypeScript_Op<"CreateBoundRef"> {
  let description = [{
    ```mlir
    %2 = ts.create_bound_ref %1, %2 : !ts.bound_ref<i32>
    ```
  }];

  let arguments = (ins
    TypeScript_AnyRefLike:$thisVal, TypeScript_Ref:$valueRef
  );

  let results = (outs
    TypeScript_BoundRef:$result
  );

  
}

def TypeScript_CreateExtensionFunctionOp : TypeScript_Op<"CreateExtensionFunction"> {
  let description = [{
    ```mlir
    %2 = ts.extention_function %1, %2 : !ts.this_func<()->void>
    ```
  }];

  let arguments = (ins
    AnyType:$thisVal, TypeScript_Function:$func
  );

  let results = (outs
    TypeScript_ExtensionFunction:$result
  );

  

  let hasCanonicalizer = 1;
}

def TypeScript_CreateBoundFunctionOp : TypeScript_Op<"CreateBoundFunction"> {
  let description = [{
    ```mlir
    %2 = ts.create_bound_function %1, %2 : !ts.this_func<()->void>
    ```
  }];

  let arguments = (ins
    TypeScript_AnyRefLike:$thisVal, TypeScript_Callable:$func
  );

  let results = (outs
    TypeScript_BoundFunctionLike:$result
  );

  
}

def TypeScript_GetThisOp : TypeScript_Op<"GetThis", [Pure]> {
  let description = [{
    ```mlir
    %2 = ts.get_this %1 : !ts.ref<any>
    ```
  }];

  let arguments = (ins
    TypeScript_BoundFunctionLike:$boundFunc
  );

  let results = (outs
    TypeScript_AnyRefLike:$result
  );


}

// Not Pure: lowering (GetMethodOpLowering) calls CastLogicHelper::cast(), the generic
// dispatcher that can call ch.MemoryAlloc via castToAny/castToArrayType depending on the
// operand's runtime type - see TypeScript_CreateUnionInstanceOp.
def TypeScript_GetMethodOp : TypeScript_Op<"GetMethod"> {
  let description = [{
    ```mlir
    %2 = ts.get_method %1 : !ts.ref<()->void>
    ```
  }];

  let arguments = (ins
    TypeScript_BoundFunctionLike:$boundFunc
  );

  let results = (outs
    TypeScript_Function:$result
  );

  
}

// Shared shape for the opCode+operand1->AnyType family of unary operators. Purity differs
// per op (prefix/postfix carry increment/decrement side effects), so traits stay per-def.
class TypeScript_UnaryOpBase<string mnemonic, list<Trait> traits = []> :
    TypeScript_Op<mnemonic, traits> {
  let arguments = (ins
    I32Attr:$opCode,
    AnyType:$operand1
  );

  let results = (outs
    AnyType:$result
  );
}

def TypeScript_ArithmeticUnaryOp : TypeScript_UnaryOpBase<"ArithmeticUnary", [Pure]> {
  let description = [{
    ```mlir
    %2 = ts.arithmetic_unary 1, %1 : f32
    ```
  }];
}

def TypeScript_IncDecOp : TypeScript_Op<"IncDec"> {
  let summary = "`++`/`--` on a loaded place, stored back";
  let description = [{
    $opCode is `++` or `--` (SyntaxKind::PlusPlusToken / MinusMinusToken); $operand1 is the value
    loaded from the place, and the new value is stored back to it. The result is the new value
    (`++x`), or with $postfix the value it had before (`x++`).
  }];

  let arguments = (ins
    I32Attr:$opCode,
    AnyType:$operand1,
    UnitAttr:$postfix
  );

  let results = (outs
    AnyType:$result
  );
}

// Shared opCode+operand1+operand2 arguments for the binary operator family. Result types
// differ (AnyType vs TypeScript_Boolean), so only the argument list is factored.
class TypeScript_BinaryOpArgsBase<string mnemonic, list<Trait> traits = []> :
    TypeScript_Op<mnemonic, traits> {
  let arguments = (ins
    I32Attr:$opCode,
    AnyType:$operand1,
    AnyType:$operand2
  );
}

// Not Pure: `a + b` of texts makes a new one (getEffects), of numbers it has no effect
def TypeScript_ArithmeticBinaryOp : TypeScript_BinaryOpArgsBase<"ArithmeticBinary", [
    AlwaysSpeculatable,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let description = [{
    ```mlir
    %2 = ts.arithmetic_binary 1, %0, %1 : f32
    ```
  }];

  let results = (outs
    AnyType:$result
  );
}

def TypeScript_LogicalBinaryOp : TypeScript_BinaryOpArgsBase<"LogicalBinary"> {
  let description = [{
    ```mlir
    %2 = ts.logical_binary 1, %0, %1 : ts.boolean
    ```
  }];

  let results = (outs
    TypeScript_Boolean:$result
  );

  let hasCanonicalizer = 1;
}

def TypeScript_CastOp : TypeScript_Op<"Cast", [
    DeclareOpInterfaceMethods<CastOpInterface>,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let description = [{
    Example:
      ts.cast %v : i32 to f16
  }];
  let arguments = (ins AnyType:$in);
  let results = (outs AnyType:$res);


  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def TypeScript_SafeCastOp : TypeScript_Op<"SafeCast", [
    DeclareOpInterfaceMethods<CastOpInterface>, 
    AllTypesMatch<["safe", "res"]>,
    Pure]> {
  let description = [{
    Example:
      ts.safe_cast %v : i32 to f16
  }];
  let arguments = (ins AnyType:$safe, AnyType:$value);
  let results = (outs AnyType:$res);

  let hasFolder = 1;
}

def TypeScript_BoxOp : TypeScript_Op<"Box", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let description = [{
    Example:
      %ti = ts.typeof %1
      ts.box %v, %ti : i32 to ts.any
  }];
  let arguments = (ins AnyType:$in, TypeScript_String:$typeInfo);
  let results = (outs TypeScript_Any:$res);

}

def TypeScript_UnboxOp : TypeScript_Op<"Unbox", [Pure]> {
  let description = [{
    Example:
      ts.unbox %v : ts.any to i32

    With $anyNumber the box holds a number of any width and the result is a `number`: converted, not read as one.
  }];
  let arguments = (ins TypeScript_Any:$in, UnitAttr:$anyNumber);
  let results = (outs AnyType:$res);
  
}

// Safe as Pure only because CreateUnionInstanceOpLowering calls CastLogicHelper::castLLVMTypes
// (bitcast/struct-GEP only) directly, never CastLogicHelper::cast() - the dispatcher whose
// castToArrayType branch is what made CastOp/BoxOp unsafely Pure (each called ch.MemoryAlloc
// under the hood). If this op's lowering is ever changed to route through cast() instead,
// re-audit whether it can still be Pure.
def TypeScript_CreateUnionInstanceOp : TypeScript_Op<"CreateUnionInstance", [Pure]> {
  let description = [{
    Example:
      %ti = ts.typeof %1
      ts.create_union %v, %ti : i32 to ts.union
  }];
  let arguments = (ins AnyType:$in, TypeScript_String:$typeInfo);
  let results = (outs TypeScript_Union:$res);
  
}

def TypeScript_GetValueFromUnionOp : TypeScript_Op<"GetValueFromUnionOp", [Pure]> {
  let description = [{
    Example:
      %1 = ts.getvalue_from_union %v : ts.union to i32
  }];
  let arguments = (ins TypeScript_Union:$in);
  let results = (outs TypeScript_NonUnion:$res);
  
}

def TypeScript_GetTypeInfoFromUnionOp : TypeScript_Op<"GetTypeInfoFromUnionOp", [Pure]> {
  let description = [{
    Example:
      %1 = ts.gettype_from_union %v : ts.union to i32
  }];
  let arguments = (ins TypeScript_Union:$in);
  let results = (outs TypeScript_String:$res);
  
}

def TypeScript_DialectCastOp : TypeScript_Op<"DialectCast", [DeclareOpInterfaceMethods<CastOpInterface>, Pure]> {
  let description = [{
    Example:
      ts.dialect_cast %v : ts.number to f64
  }];
  let arguments = (ins AnyType:$in);
  let results = (outs AnyType:$res);
  
}

def TypeScript_EntryOp : TypeScript_Op<"Entry"> {
  let description = [{
    To prepare data for return value

    #### Example:

    ```mlir
    ts.entry
    ```
  }];

  let arguments = (ins
  );  

  let results = (outs
    Optional<TypeScript_Ref>:$reference
  );  
}

def TypeScript_ReturnOp : TypeScript_Op<"Return"> {
  let description = [{
    ```
    return-value-op ::= `ts.return` ssa-use `:` typescript-type
    ```

    #### Example:

    ```mlir
    ts.return
    ```
  }];

  let arguments = (ins
  );
}

def TypeScript_ReturnValOp : TypeScript_Op<"ReturnVal"> {
  let description = [{
    ```
    return-value-op ::= `ts.returnVal` ssa-use `:` typescript-type
    ```

    #### Example:

    ```mlir
    ts.return %0 : f32
    ```
  }];

  let arguments = (ins
    AnyType:$operand,
    Res<TypeScript_Ref, "", [MemWrite]>:$reference
  );
}

def TypeScript_YieldReturnValOp : TypeScript_Op<"YieldReturnVal"> {
  let description = [{
    ```
    return-value-op ::= `ts.yieldReturnVal` ssa-use `:` typescript-type
    ```

    #### Example:

    ```mlir
    ts.yieldReturn %0 : f32
    ```
  }];

  let arguments = (ins
    AnyType:$operand,
    Res<TypeScript_Ref, "", [MemWrite]>:$reference
  );
}

def TypeScript_ExitOp : TypeScript_Op<"Exit", [Pure, ReturnLike, Terminator]> {
  let description = [{
    To prepare exit data for return

    #### Example:

    ```mlir
    ts.exit
    ```
  }];

  let arguments = (ins
    Optional<TypeScript_Ref>:$reference
  );
}

def TypeScript_ReturnInternalOp : TypeScript_Op<"ReturnInternal", [Pure, HasParent<"FuncOp">,
                                ReturnLike, Terminator]> {
  let summary = "return 'internal' operation";
  let description = [{
  }];

  let arguments = (ins Variadic<AnyType>:$retOperands);

  let builders = [
    OpBuilder<(ins),
    [{ build($_builder, $_state, {}); }]>];

  
}

def TypeScript_IfOp : TypeScript_Op<"If",
      [DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getSuccessorInputs"]>, SingleBlockImplicitTerminator<"typescript::ResultOp">,
      NoRegionArguments]> {
  let summary = "if-then-else operation";

  let arguments = (ins TypeScript_Boolean:$condition);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$thenRegion, AnyRegion:$elseRegion);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "Value":$cond, "bool":$withElseRegion)>,
    OpBuilder<(ins "TypeRange":$resultTypes, "Value":$cond,
      "bool":$withElseRegion)>,
    OpBuilder<(ins "TypeRange":$resultTypes, "Value":$cond,
      CArg<"function_ref<void(OpBuilder &, Location)>",
           "buildTerminatedBody">:$thenBuilder,
      CArg<"function_ref<void(OpBuilder &, Location)>",
           "nullptr">:$elseBuilder)>,
    OpBuilder<(ins "Value":$cond,
      CArg<"function_ref<void(OpBuilder &, Location)>",
           "buildTerminatedBody">:$thenBuilder,
      CArg<"function_ref<void(OpBuilder &, Location)>",
           "nullptr">:$elseBuilder)>
  ];

  let extraClassDeclaration = [{
    OpBuilder getThenBodyBuilder(OpBuilder::Listener *listener = nullptr) {
      Block* body = getBody(0);
      return getResults().empty() ? OpBuilder::atBlockTerminator(body, listener)
                               : OpBuilder::atBlockEnd(body, listener);
    }
    OpBuilder getElseBodyBuilder(OpBuilder::Listener *listener = nullptr) {
      Block* body = getBody(1);
      return getResults().empty() ? OpBuilder::atBlockTerminator(body, listener)
                               : OpBuilder::atBlockEnd(body, listener);
    }
  }];

  let hasCanonicalizer = 1;
}

// Shared shape for region-yield terminators: a Variadic<AnyType> operand list plus the
// argument-less builder used when a region has no yielded values.
class TypeScript_YieldOpBase<string mnemonic, list<string> parents> :
    TypeScript_Op<mnemonic, [Pure, ReturnLike, Terminator, ParentOneOf<parents>]> {
  let arguments = (ins Variadic<AnyType>:$results);
  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];
}

def TypeScript_ResultOp : TypeScript_YieldOpBase<"Result",
    ["IfOp", "DoWhileOp", "WhileOp", "ForOp", "TryOp", "OptionalValueOrDefaultOp"]> {
  let summary = "loop yield and termination operation";
}

def TypeScript_WhileOp : TypeScript_Op<"While",
    [
        LoopLikeOpInterface,
        ConditionallySpeculatable,
        DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs"]>
    ]> {
  let summary = "a generic 'while' loop";
  let description = [{
    This operation represents a generic "while" loop that keeps
    iterating as long as a condition is satisfied. There is no restriction on
    the complexity of the condition. It consists of two regions (with single
    block each): "before" region and "body" region. The names of regions
    indicates whether they execute before or after the condition check.
    Therefore,

    The "cond" region terminates with a special operation, `ts.condition`,
    that accepts as its first operand an `i1` value indicating whether to
    proceed to the "body" region (value is `true`) or not. The two regions
    communicate by means of region arguments. Initially, the "cond" region
    accepts as arguments the operands of the `ts.while` operation and uses them
    to evaluate the condition. It forwards the trailing, non-condition operands
    of the `ts.condition` terminator either to the "body" region if the
    control flow is transferred there or to results of the `ts.while` operation
    otherwise. The "body" region takes as arguments the values produced by the
    "before" region and uses `ts.yield` to supply new arguments for the "body"
    region, into which it transfers the control flow unconditionally.
  }];

  let arguments = (ins Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$cond, AnyRegion:$body);

  let extraClassDeclaration = [{
    llvm::SmallVector<mlir::Region *> getLoopRegions() { return {&getCond(), &getBody()}; }    
    Speculation::Speculatability getSpeculatability() {  
        return isTrue(getCond()) 
            ? Speculation::Speculatable
            : Speculation::NotSpeculatable;
    };
  }];

  let assemblyFormat =
      [{ ($inits^)? attr-dict `:` type($inits) `->` type($results) `(` $cond `)` $body }];
}

def TypeScript_DoWhileOp : TypeScript_Op<"DoWhile",
    [
        LoopLikeOpInterface,
        ConditionallySpeculatable,
        DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs"]>
    ]> {
  let summary = "a generic 'do-while' loop";
  let description = [{
    This operation represents a generic "do-while" loop.
  }];

  let arguments = (ins Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region AnyRegion:$body, SizedRegion<1>:$cond);

  let extraClassDeclaration = [{
    llvm::SmallVector<mlir::Region *> getLoopRegions() { return {&getBody(), &getCond()}; }
    Speculation::Speculatability getSpeculatability() {  
        return isTrue(getCond()) 
            ? Speculation::Speculatable
            : Speculation::NotSpeculatable;
    };    
  }];

  let assemblyFormat =
      [{ ($inits^)? attr-dict `:` type($inits) `->` type($results) $body `(` $cond `)` }];  
}

def TypeScript_ForOp : TypeScript_Op<"For",
    [
        LoopLikeOpInterface,
        ConditionallySpeculatable,
        DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs"]>
    ]> {
  let summary = "a generic 'for' loop";

  let arguments = (ins Variadic<AnyType>:$inits);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$cond, AnyRegion:$body, SizedRegion<1>:$incr);

  let extraClassDeclaration = [{
    llvm::SmallVector<mlir::Region *> getLoopRegions() { return {&getCond(), &getBody(), &getIncr()}; }
    Speculation::Speculatability getSpeculatability() {  
        return isTrue(getCond()) || isEmpty(getCond()) 
            ? Speculation::Speculatable
            : Speculation::NotSpeculatable;
    };    
  }];

  let assemblyFormat =
      [{ attr-dict ($inits^)? `:` type($inits) `->` type($results) `(` $cond `,` $incr `)` $body }];   
}

def TypeScript_ConditionOp : TypeScript_Op<"Condition",
                         [HasParent<"DoWhileOp, WhileOp, ForOp">, Pure, Terminator]> {
  let summary = "loop continuation condition";
  let description = [{
    This operation accepts the continuation (i.e., inverse of exit) condition
    of the `ts.while` construct. If its first argument is true, the "after"
    region of `ts.while` is executed, with the remaining arguments forwarded
    to the entry block of the region. Otherwise, the loop terminates.
  }];

  let arguments = (ins TypeScript_Boolean:$condition, Variadic<AnyType>:$args);

  let assemblyFormat =
      [{ `(` $condition `)` ($args^)? attr-dict `:` type($args) }];
}

def TypeScript_NoConditionOp : TypeScript_Op<"NoCondition",
                         [HasParent<"ForOp">, Terminator]> {
  let summary = "loop continuation condition";
  let description = [{
    This operation accepts the continuation (i.e., inverse of exit) condition
    of the `ts.while` construct. If its first argument is true, the "after"
    region of `ts.while` is executed, with the remaining arguments forwarded
    to the entry block of the region. Otherwise, the loop terminates.
  }];

  let arguments = (ins Variadic<AnyType>:$args);

  let assemblyFormat =
      [{ attr-dict ($args^ `:` type($args))? }];
}

def TypeScript_ContinueOp : TypeScript_Op<"Continue"> {
  let summary = "loop continuation";

  let arguments = (ins OptionalAttr<StrAttr>:$label);
}

def TypeScript_BreakOp : TypeScript_Op<"Break"> {
  let summary = "loop termination";

  let arguments = (ins OptionalAttr<StrAttr>:$label);
}

def TypeScript_LabelOp : TypeScript_Op<"Label",
      [DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getSuccessorInputs"]>,
       NoRegionArguments]> {
  let summary = "label operation";

  let arguments = (ins  StrAttr:$label);
  let results = (outs );
  let regions = (region AnyRegion:$labelRegion);

  let extraClassDeclaration = [{
    /// Returns the selection merge block.
    Block *getMergeBlock();

    /// Adds a selection merge block containing one ts.merge op.
    void addMergeBlock();
  }];  
}

def TypeScript_SwitchStateOp : TypeScript_Op<"SwitchState",
      [Terminator]> {
  let summary = "switch state operation";

  let arguments = (ins  I32:$state);
  let results = (outs );
  let successors = (successor AnySuccessor:$defaultDest,
                              VariadicSuccessor<AnySuccessor>:$cases);
}

def TypeScript_SwitchStateInternalOp : TypeScript_Op<"SwitchStateInternal",
      [Terminator]> {
  let summary = "switch state (internal) operation";

  let arguments = (ins  I32:$state);
  let results = (outs );
  let successors = (successor AnySuccessor:$defaultDest,
                              VariadicSuccessor<AnySuccessor>:$cases);
}

def TypeScript_StateLabelOp : TypeScript_Op<"StateLabel",
      []> {
  let summary = "state label operation";

  let arguments = (ins  StrAttr:$label);
  let results = (outs );
}

def TypeScript_SwitchOp : TypeScript_Op<"Switch",
      [DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getSuccessorInputs"]>, NoRegionArguments]> {
  let summary = "switch operation";

  let arguments = (ins AnyType:$value);
  let results = (outs );
  let regions = (region AnyRegion:$casesRegion);
  
  let extraClassDeclaration = [{
    /// Returns the selection header block.
    Block *getHeaderBlock();

    /// Returns the selection merge block.
    Block *getMergeBlock();

    /// Adds a selection merge block containing one ts.merge op.
    void addMergeBlock();
  }];
}

def TypeScript_MergeOp : TypeScript_Op<"Merge", [Pure, HasParent<"SwitchOp, LabelOp">, Terminator]> {
  let summary = "A special terminator for merging a switch or label.";

  let arguments = (ins);

  let results = (outs);
}

def TypeScript_TryOp : TypeScript_Op<"Try",
    [DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands", "getSuccessorInputs"]>]> {
  let summary = "a generic 'try' clause";
  let description = [{
    This operation represents a generic "try" clause.
  }];

  let arguments = (ins );
  let results = (outs );
  let regions = (region AnyRegion:$body, AnyRegion:$cleanup, AnyRegion:$catches, AnyRegion:$finally);
}

def TypeScript_CatchOp : TypeScript_Op<"Catch",
                         [HasParent<"TryOp">]> {
  let summary = "try catch";
  let description = [{
  }];

  let arguments = (ins TypeScript_Ref:$catchArg);
}

def TypeScript_ThrowOp : TypeScript_Op<"Throw"> {
  let arguments = (ins AnyType:$exception);
  let results = (outs );

}

def TypeScript_LandingPadOp : TypeScript_Op<"LandingPad"> {
  let summary = "Landing Pad - for affine layer";
  let description = [{
  }];

  let arguments = (ins BoolAttr:$cleanup, Variadic<AnyType>:$catches);
  let results = (outs TypeScript_Tuple:$result);
}

def TypeScript_CompareCatchTypeOp : TypeScript_Op<"CompareCatchType"> {
  let summary = "CompareCatchType - for affine layer";
  let description = [{
  }];

  let arguments = (ins TypeScript_Tuple:$landingPad, TypeScript_Ref:$throwTypeInfo);
  let results = (outs TypeScript_Boolean:$result);
}

def TypeScript_BeginCatchOp : TypeScript_Op<"BeginCatch"> {
  let summary = "BeginCatch - for affine layer";
  let description = [{
  }];

  let arguments = (ins TypeScript_Tuple:$landingPad);
  let results = (outs TypeScript_Opaque:$exceptionInfo);
}

def TypeScript_SaveCatchVarOp : TypeScript_Op<"SaveCatchVar"> {
  let summary = "SaveCatchVar - for affine layer";
  let description = [{
  }];

  let arguments = (ins TypeScript_Opaque:$exceptionInfo, TypeScript_Ref:$varStore);
  let results = (outs );
}

def TypeScript_EndCatchOp : TypeScript_Op<"EndCatch"> {
  let summary = "EndCatch - for affine layer";
  let description = [{
  }];

  let arguments = (ins );
  let results = (outs );
}

def TypeScript_TryEntryOp : TypeScript_Op<"TryEntry"> {
  let summary = "TryEntry - for affine layer";
  let description = [{
    Where a try is entered, on the Itanium path: lowered to a call to ts.internal.eh_try(id),
    which ItaniumEndCatchPass reads (the catches active there are the ones the try's landing
    pads expect) and removes. Erased everywhere else.
  }];

  let arguments = (ins I32Attr:$id);
  let results = (outs );
}

def TypeScript_BeginCleanupOp : TypeScript_Op<"BeginCleanup"> {
  let summary = "BeginCleanup - for affine layer";
  let description = [{
  }];

  let arguments = (ins );
  let results = (outs );
}

def TypeScript_EndCleanupOp : TypeScript_Op<"EndCleanup", [Terminator]> {
  let summary = "EndCleanup - for affine layer";
  let description = [{
  }];

  let arguments = (ins TypeScript_Tuple:$landingPad);
  let results = (outs );
  let successors = (successor VariadicSuccessor<AnySuccessor>:$unwindDest);
}

def TypeScript_ThrowUnwindOp : TypeScript_Op<"ThrowUnwind", [Terminator]> {
  let summary = "Throw (unwind) - for affine layer";
  let arguments = (ins AnyType:$exception);
  let results = (outs );
  let successors = (successor AnySuccessor:$unwindDest);
  
}

def TypeScript_ThrowCallOp : TypeScript_Op<"ThrowCall", [Terminator]> {
  let summary = "Throw (just call) - for affine layer";
  let arguments = (ins AnyType:$exception);
  let results = (outs );
  
}

def TypeScript_AddressOfOp : TypeScript_Op<"AddressOf"> {
  let arguments = (ins FlatSymbolRefAttr:$global_name, OptionalAttr<I32Attr>:$offset);
  let results = (outs TypeScript_RefOrOpaque:$reference);

  let builders = [
    OpBuilder<(ins "GlobalOp":$global,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs),
    [{
      build($_builder, $_state, RefType::get(global.getType()), global.getSymName(), mlir::IntegerAttr());
      $_state.addAttributes(attrs);
    }]>,
    OpBuilder<(ins "FuncOp":$func, CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs),
    [{
      build($_builder, $_state, RefType::get(func.getFunctionType()), func.getName(), mlir::IntegerAttr());
      $_state.addAttributes(attrs);
    }]>
  ];

  let extraClassDeclaration = [{
    /// Return the ts.global operation that defined the value referenced here.
    GlobalOp getGlobal();

    /// Return the ts.func operation that is referenced here.
    FuncOp getFunction();
  }];
}

// The initializer is one block as MLIRGen builds it, ending in ts.GlobalResult; lowering a branch
// in it (a conditional, an optional widened into a union) adds blocks, and GlobalOpLowering then
// makes the global a constructor (#462).
def TypeScript_GlobalOp : TypeScript_Op<"Global",
    [IsolatedFromAbove, Symbol]> {
  let arguments = (ins
    TypeAttr:$type,
    UnitAttr:$constant,
    StrAttr:$sym_name,
    Linkage:$linkage,
    OptionalAttr<AnyAttr>:$value,
    OptionalAttr<I32Attr>:$comdat
  );

  let regions = (region AnyRegion:$initializer);
  let builders = [
    OpBuilder<(ins "Type":$type, "bool":$isConstant, "StringRef":$name, "LLVM::Linkage":$linkage)>,
    OpBuilder<(ins "Type":$type, "bool":$isConstant, "StringRef":$name, "LLVM::Linkage":$linkage, "Attribute":$value)>,
    OpBuilder<(ins "Type":$type, "bool":$isConstant, "StringRef":$name, "LLVM::Linkage":$linkage, "ArrayRef<NamedAttribute>":$attrs)>,
    OpBuilder<(ins "Type":$type, "bool":$isConstant, "StringRef":$name, "LLVM::Linkage":$linkage, "Attribute":$value, "ArrayRef<NamedAttribute>":$attrs)>    
  ];

  let extraClassDeclaration = [{
    /// Return the initializer region. This may be empty, but if it is not it
    /// terminates in an `llvm.return` op with the initializer value.
    Region &getInitializerRegion() {
      return getOperation()->getRegion(0);
    }
    /// Return the initializer block. If the initializer region is empty this
    /// is nullptr. If it is not nullptr, it terminates with an `llvm.return`
    /// op with the initializer value.
    Block *getInitializerBlock() {
      return getInitializerRegion().empty() ?
        nullptr : &getInitializerRegion().front();
    }
    /// A variable nothing reads goes, unless its initializer does something besides making its value
    /// (`const t = setTimeout(f, 1)`, #2354).
    bool canDiscardOnUseEmpty();
  }];
}

def TypeScript_GlobalResultOp : TypeScript_YieldOpBase<"GlobalResult", ["GlobalOp"]> {
  let summary = "global init yield and termination operation";
}

def TypeScript_GlobalConstructorOp : TypeScript_Op<"GlobalConstructor"> {
  let arguments = (ins FlatSymbolRefAttr:$global_name, IndexAttr:$priority);
  let results = (outs );

  let builders = [
    OpBuilder<(ins "FuncOp":$func, "IntegerAttr":$priority, CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs),
    [{
      build($_builder, $_state, RefType::get(func.getFunctionType()), FlatSymbolRefAttr::get(func.getNameAttr()), priority);
      $_state.addAttributes(attrs);
    }]>
  ];

  let extraClassDeclaration = [{
    /// Return the ts.func operation that is referenced here.
    FuncOp getFunction();
  }];
}

def TypeScript_AppendToUsedOp : TypeScript_Op<"AppendToUsed"> {
  let arguments = (ins FlatSymbolRefAttr:$global_name);
  let results = (outs );
}

def TypeScript_ArrayPushOp : TypeScript_Op<"ArrayPush"> {
  let arguments = (ins Arg<TypeScript_AnyArrayRef, "", [MemAlloc, MemWrite]>:$op, Variadic<AnyType>:$items);
  let results = (outs Index:$new_size);

  // every item is of the element type (a RangedTypesMatchWith against a one-type range
  // accepted only a single item)
  let hasVerifier = 1;
}

def TypeScript_ArrayPopOp : TypeScript_Op<"ArrayPop", [
    TypesMatchWith<"array element type match all items types",
                "op", "item",
                "(cast<ArrayType>(cast<RefType>($_self).getElementType()).getElementType())">
]> {
  let arguments = (ins Arg<TypeScript_AnyArrayRef, "", [MemFree, MemRead]>:$op);
  let results = (outs AnyType:$item);
}

def TypeScript_ArrayUnshiftOp : TypeScript_Op<"ArrayUnshift"> {
  let arguments = (ins Arg<TypeScript_AnyArrayRef, "", [MemAlloc, MemWrite]>:$op, Variadic<AnyType>:$items);
  let results = (outs Index:$new_size);
}

def TypeScript_ArrayShiftOp : TypeScript_Op<"ArrayShift", [
    TypesMatchWith<"array element type match all items types",
                "op", "item",
                "(cast<ArrayType>(cast<RefType>($_self).getElementType()).getElementType())">
]> {
  let arguments = (ins Arg<TypeScript_AnyArrayRef, "", [MemFree, MemRead]>:$op);
  let results = (outs AnyType:$item);
}

def TypeScript_ArraySpliceOp : TypeScript_Op<"ArraySplice"> {
  // the elements it removes, in a new array that holds them now (JavaScript's result): when nothing
  // uses it, the lowering releases them in place and allocates nothing
  let arguments = (ins Arg<TypeScript_AnyArrayRef, "", [MemAlloc, MemWrite]>:$op, Index:$start, Index:$deleteCount, Variadic<AnyType>:$items);
  let results = (outs TypeScript_Array:$removed);
}

def TypeScript_ArrayViewOp : TypeScript_Op<"ArrayView", [AllTypesMatch<["op", "result"]>]> {
  let arguments = (ins TypeScript_Array:$op, Index:$offset, Index:$count);
  let results = (outs TypeScript_Array:$result);
}

def TypeScript_LengthOfOp : TypeScript_Op<"LengthOf"> {
  let arguments = (ins TypeScript_ArrayLike:$op);
  let results = (outs Index:$result);
}

def TypeScript_SetLengthOfOp : TypeScript_Op<"SetLengthOf"> {
  let arguments = (ins Arg<TypeScript_AnyArrayRef, "", [MemAlloc, MemWrite]>:$op, Index:$newLength);
  let results = (outs );
}

// A new string of `size` bytes holding the start of `op` - `s.length = n`, whose result is then
// assigned to `s`. The source is left alone: whoever else holds it still does.
def TypeScript_StringResizeOp : TypeScript_Op<"StringResize"> {
  let arguments = (ins TypeScript_String:$op, Index:$size);
  let results = (outs Res<TypeScript_String, "", [MemAlloc]>:$result);
}

def TypeScript_StringLengthOp : TypeScript_Op<"StringLength"> {
  let arguments = (ins TypeScript_String:$op);
  let results = (outs Index:$result);
}

def TypeScript_StringConcatOp : TypeScript_Op<"StringConcat"> {
  let arguments = (ins Variadic<TypeScript_String>:$ops, OptionalAttr<BoolAttr>:$allocInStack);
  let results = (outs Res<TypeScript_String, "", [MemAlloc]>:$result);
}

// `s += x` on a local string, in place (StringAppendBuilderPass; docs/superpowers/specs/
// 2026-12-10-string-append-builder-design.md). $slot is the string variable, $lengthSlot and $capacitySlot
// two hidden index variables of the builder: the text's length and its buffer's size, the capacity 0 while
// the buffer is not the builder's.
//   capacity 0: a fresh buffer of n + k + 1 bytes takes the text (a null string as "null")
//     and the parts; the old value is released, when $releaseOld, as the `ts.ReleaseSlot` the pass replaced
//     would have released it; when $retainNew, the new buffer is retained for the slot, as the `ts.Retain` of
//     the concatenation's result the pass replaced would have (rc: a new block's count starts at 0).
//   fits: the parts are copied after the text, nothing allocated or released.
//   full: the buffer grows to max(2 * capacity, n + k + 1) (MemoryRealloc), then as above.
// A part that is the buffer itself (`s += s`) is copied from where the buffer is after it grew.
def TypeScript_StringAppendOp : TypeScript_Op<"StringAppend", [AttrSizedOperandSegments]> {
  let arguments = (ins TypeScript_Ref:$slot, TypeScript_Ref:$lengthSlot, TypeScript_Ref:$capacitySlot,
                       Variadic<TypeScript_String>:$parts, Optional<AnyType>:$mark, UnitAttr:$releaseOld,
                       UnitAttr:$retainNew);
}

// The builder's buffer about to be seen by others (StringAppendBuilderPass, before a read of the variable that may
// keep it): its capacity back to 0, and when the spare room is more than 4096 bytes and more than a quarter
// of the text's length, the buffer first shrunk to its text (MemoryRealloc), the slot given where it is now.
// With a mark (TEXT_MARK_ATTR_NAME) nobody has seen the buffer yet: it is left as it is, for the next append of
// another function.
def TypeScript_StringAppendResetOp : TypeScript_Op<"StringAppendReset"> {
  let arguments = (ins TypeScript_Ref:$slot, TypeScript_Ref:$lengthSlot, TypeScript_Ref:$capacitySlot,
                       Optional<AnyType>:$mark);
}

// A copy of a string: a new block holding the same text, null when `in` is null (or, for an
// optional, when it holds no value). Made by -mm=own's inference pass only, where a second
// reference to a string cannot be proven a move or a borrow (spec 22); it lowers under every
// model.
def TypeScript_StringCopyOp : TypeScript_Op<"StringCopy", [AllTypesMatch<["in", "result"]>]> {
  let arguments = (ins AnyType:$in);
  let results = (outs Res<AnyType, "", [MemAlloc]>:$result);
}

// Shared<T> (own spec 23). `new Shared(x)`: a block of one T, which `value` moves into.
def TypeScript_SharedNewOp : TypeScript_Op<"SharedNew"> {
  let arguments = (ins AnyType:$value);
  let results = (outs Res<TypeScript_Shared, "", [MemAlloc]>:$result);
}

// The place `s.value`: a reference to the handle's payload. It is read with ts.Load and written
// with ts.Store, as a field is.
def TypeScript_SharedValueRefOp : TypeScript_Op<"SharedValueRef"> {
  let arguments = (ins TypeScript_Shared:$shared);
  let results = (outs TypeScript_Ref:$result);
}

// `new WeakRef(x)` (own spec 84): a reference to x that does not own it. `weakField` names the
// @weak field written (`"Node.parent"`, own spec 93).
def TypeScript_WeakRefNewOp : TypeScript_Op<"WeakRefNew"> {
  let arguments = (ins AnyType:$target, OptionalAttr<StrAttr>:$weakField);
  let results = (outs TypeScript_WeakRef:$result);
}

// `w.deref()`: the target while it lives (an optional holding it), else an empty optional.
// A read of a @weak field (own spec 93, `weakField` = `"Node.parent"`) gives the class pointer
// instead: `checked`, the target or null, stopping the program on a freed target; `raw`, the
// stored pointer untested (an identity comparison).
def TypeScript_WeakRefDerefOp : TypeScript_Op<"WeakRefDeref"> {
  let arguments = (ins TypeScript_WeakRef:$weakRef, UnitAttr:$checked, UnitAttr:$raw, OptionalAttr<StrAttr>:$weakField);
  let results = (outs AnyType:$result);
}

// `Shared.count(s)`: the number of handles under rc and own, -1 under gc and none.
def TypeScript_SharedCountOp : TypeScript_Op<"SharedCount"> {
  let arguments = (ins TypeScript_Shared:$shared);
  let results = (outs TypeScript_Number:$result);
}

def TypeScript_StringCompareOp : TypeScript_Op<"StringCompare"> {
  let arguments = (ins TypeScript_String:$op1, TypeScript_String:$op2, I32Attr:$code);
  let results = (outs TypeScript_Boolean:$result);
}

def TypeScript_AnyCompareOp : TypeScript_Op<"AnyCompare"> {
  let arguments = (ins TypeScript_Any:$op1, TypeScript_Any:$op2, I32Attr:$code);
  let results = (outs TypeScript_Boolean:$result);
}

def TypeScript_CharToStringOp : TypeScript_Op<"CharToString"> {
  let arguments = (ins TypeScript_Char:$op);
  let results = (outs TypeScript_String:$result);
}

// Shared getSource()/getTarget() accessors for ops with a MemWrite $dst and MemRead $src.
class TypeScript_MemCopyLikeOpBase<string mnemonic, list<Trait> traits = []> :
    TypeScript_Op<mnemonic, !listconcat([AllTypesMatch<["dst", "src"]>], traits)> {
  let extraClassDeclaration = [{
    Value getSource() { return getSrc(); }
    Value getTarget() { return getDst(); }
  }];
}

def TypeScript_LoadSaveOp : TypeScript_MemCopyLikeOpBase<"LoadSave"> {
  let arguments = (ins Arg<AnyType, "copy to", [MemWrite]>:$dst, Arg<AnyType, "copy from", [MemRead]>:$src);
  let results = (outs );
}

def TypeScript_CopyStructOp : TypeScript_MemCopyLikeOpBase<"CopyStruct"> {
  let arguments = (ins Arg<AnyType, "copy to", [MemWrite]>:$dst, Arg<AnyType, "copy from", [MemRead]>:$src);
  let results = (outs );
}

def TypeScript_MemoryCopyOp : TypeScript_MemCopyLikeOpBase<"MemoryCopy"> {
  let arguments = (ins Arg<AnyType, "copy to", [MemWrite]>:$dst, Arg<AnyType, "copy from", [MemRead]>:$src, Index:$count);
  let results = (outs );
}

def TypeScript_MemoryMoveOp : TypeScript_MemCopyLikeOpBase<"MemoryMove"> {
  let arguments = (ins Arg<AnyType, "move to", [MemWrite]>:$dst, Arg<AnyType, "copy from", [MemRead]>:$src, Index:$count);
  let results = (outs );
}

def TypeScript_DebuggerOp : TypeScript_Op<"Debugger"> {
  let summary = "debugger";
}

def TypeScript_UnreachableOp : TypeScript_Op<"unreachable", [Terminator]> {
  let summary = "unreachable";
}

// GC support
def TypeScript_GCMakeDescriptorOp : TypeScript_Op<"GCMakeDescriptor"> {
  let summary = "GC make descriptor operation";

  // The descriptor is a Boehm GC_descr, a typedef of GC_word - the integer the size of `void *` -
  // so it is pointer-wide, i32 on a 32-bit target. An I64 constraint would reject it there.
  let arguments = (ins TypeScript_Ref:$typeBitmap, Index:$sizeOfBitmapInElements);
  let results = (outs AnySignlessInteger:$descr);
}

def TypeScript_GCNewExplicitlyTypedOp : TypeScript_Op<"GCNewExplicitlyTyped"> {
  let summary = "GC new exmplicitly typed operation";

  // Same GC_descr contract as GCMakeDescriptorOp above: pointer-wide, not a fixed 64 bits.
  let arguments = (ins AnySignlessInteger:$typeDescr);
  let results = (outs Res<TypeScript_AnyClassOrValueRef, "", [MemAlloc]>:$instance);
}

// Shared libraries support
def TypeScript_LoadLibraryPermanentlyOp : TypeScript_Op<"LoadLibraryPermanentlyOp"> {
  let description = [{
    Example:
      %1 = ts.load_library_permanently %file_name : i32

    `native`: a library `@dllimport("name")` names on a function, which is not one of tslang's:
    it is loaded as it is, without the checks a library of declarations gets.
  }];
  let arguments = (ins TypeScript_String:$filename, UnitAttr:$native);
  let results = (outs I32:$result);
}

def TypeScript_SearchForAddressOfSymbolOp : TypeScript_Op<"SearchForAddressOfSymbolOp"> {
  let description = [{
    Example:
      %1 = ts.search_for_address_of_symbol %symbol_name : ptr
  }];
  let arguments = (ins TypeScript_String:$symbolName);
  let results = (outs TypeScript_Opaque:$addr);
}

def TypeScript_AtomicRMWOp : TypeScript_Op<"AtomicRMW"> {
  let summary = "AtomicRMW command";
  let description = [{
    The "AtomicRMW" builtin operation to read/write access.
  }];

  let arguments = (ins I32Attr:$bin_op, TypeScript_AnyRefLike:$ptr, AnyType:$value, I32Attr:$ordering, OptionalAttr<StrAttr>:$syncscope, OptionalAttr<I64Attr>:$alignment, UnitAttr:$volatile_);
  let results = (outs AnyType:$res);
}

def TypeScript_AtomicCmpXchgOp : TypeScript_Op<"CmpXchg"> {
  let summary = "CmpXchg command";
  let description = [{
    The "CmpXchg" builtin operation to exchange values.
  }];

  let arguments = (ins TypeScript_AnyRefLike:$ptr, AnyType:$cmp, AnyType:$value, I32Attr:$success_ordering, I32Attr:$failure_ordering, OptionalAttr<StrAttr>:$syncscope, OptionalAttr<I64Attr>:$alignment, UnitAttr:$weak, UnitAttr:$volatile_);
  let results = (outs AnyType:$res);
}

def TypeScript_AtomicLoadOp : TypeScript_Op<"AtomicLoad"> {
  let summary = "atomicload command";
  let description = [{
    The "atomicload" builtin operation: an LLVM `load atomic` of the value $ptr points at. An
    alignment of none is the natural alignment of the value.
  }];

  let arguments = (ins TypeScript_AnyRefLike:$ptr, I32Attr:$ordering, OptionalAttr<StrAttr>:$syncscope, OptionalAttr<I64Attr>:$alignment, UnitAttr:$volatile_);
  let results = (outs AnyType:$res);
}

def TypeScript_AtomicStoreOp : TypeScript_Op<"AtomicStore"> {
  let summary = "atomicstore command";
  let description = [{
    The "atomicstore" builtin operation: an LLVM `store atomic` of $value where $ptr points. An
    alignment of none is the natural alignment of the value.
  }];

  let arguments = (ins TypeScript_AnyRefLike:$ptr, AnyType:$value, I32Attr:$ordering, OptionalAttr<StrAttr>:$syncscope, OptionalAttr<I64Attr>:$alignment, UnitAttr:$volatile_);
  let results = (outs );
}

def TypeScript_FenceOp : TypeScript_Op<"Fence"> {
  let summary = "fence command";
  let description = [{
    The "fence" builtin operation to sync access.
  }];

  let arguments = (ins I32Attr:$ordering, OptionalAttr<StrAttr>:$syncscope);
  let results = (outs );
}

def TypeScript_InlineAsmOp : TypeScript_Op<"InlineAsm"> {
  let summary = "inline_asm command";
  let description = [{
    The "inline_asm" builtin operation to compile asm code.
  }];

  // asm_dialect = 0 - ATT, 1 - Intel  
  let arguments = (ins Variadic<AnyType>:$operands, StrAttr:$asm_string, StrAttr:$constraints, UnitAttr:$has_side_effects, UnitAttr:$is_align_stack, 
    OptionalAttr<I32Attr>:$asm_dialect, OptionalAttr<ArrayAttr>:$operand_attrs);
  let results = (outs Optional<AnyType>:$results);
}

def TypeScript_CallIntrinsicOp : TypeScript_Op<"CallIntrinsicOp"> {
  let summary = "Call to an LLVM intrinsic function.";
  let description = [{
    Call the specified llvm intrinsic. If the intrinsic is overloaded, use
    the MLIR function type of this op to determine which intrinsic to call.
  }];

  let arguments = (ins StrAttr:$intrin, Variadic<AnyType>:$args, I32Attr:$fastmathFlags);
  let results = (outs Optional<AnyType>:$results);
}

def TypeScript_LinkerOptionsOp : TypeScript_Op<"LinkerOptions"> {
  let summary = "Options to pass to the linker when the object file is linked";
  let description = [{
    Pass the given options to the linker when the resulting object file is linked.
  }];

  let arguments = (ins StrArrayAttr:$options);
  let results = (outs );
}

#endif // TYPESCRIPT_OPS
