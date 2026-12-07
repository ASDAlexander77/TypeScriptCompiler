// The comment and blank line before the reference stay part of the top of the file the JIT cache reads for its
// references (jit-cache-references.cmake).

/// <reference path="refs_shape.d.ts" />

export function make(): Shape {
    return { n: 7 };
}
