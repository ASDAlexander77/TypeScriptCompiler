# The collector tslang links: bdwgc as it is released, with the patches of gc/patches/<version>
# applied. Every build of the collector goes through this file (scripts/build_gc_*, the workflows),
# so that no build can leave the patches out:
#
#   cmake <repo>/gc -G ... -DCMAKE_INSTALL_PREFIX=<repo>/3rdParty/gc/... <the collector's own options>
#
# The release is taken from 3rdParty/gc-<version> (prepare_3rdParty* unpacks it there, with
# libatomic_ops inside) and is left as it was unpacked: the patches go onto a copy in the build
# folder. The copy is made again when the version or any patch changes.
#
#   -DTSLANG_GC_VERSION=8.2.12        the release to build
#   -DTSLANG_GC_SOURCE_DIR=<folder>   where it was unpacked, when not in 3rdParty
cmake_minimum_required(VERSION 3.19)

project(tslang_gc)

set(TSLANG_GC_VERSION "8.2.12" CACHE STRING "bdwgc release to build")
set(TSLANG_GC_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../3rdParty/gc-${TSLANG_GC_VERSION}" CACHE PATH
    "Folder the bdwgc release was unpacked into")

get_filename_component(gc_release "${TSLANG_GC_SOURCE_DIR}" ABSOLUTE)
if (NOT EXISTS "${gc_release}/CMakeLists.txt")
  message(FATAL_ERROR "bdwgc ${TSLANG_GC_VERSION} is not in ${gc_release}: run prepare_3rdParty, or give -DTSLANG_GC_SOURCE_DIR")
endif()

set(gc_patch_dir "${CMAKE_CURRENT_SOURCE_DIR}/patches/${TSLANG_GC_VERSION}")
file(GLOB gc_patches "${gc_patch_dir}/*.patch")
list(SORT gc_patches)
if (NOT gc_patches)
  message(FATAL_ERROR "no patches for bdwgc ${TSLANG_GC_VERSION} in ${gc_patch_dir}: a new release needs them carried over")
endif()

# What the copy was made from: the release and the text of every patch.
set(gc_patch_list "")
foreach (gc_patch IN LISTS gc_patches)
  file(SHA256 "${gc_patch}" gc_patch_hash)
  get_filename_component(gc_patch_name "${gc_patch}" NAME)
  string(APPEND gc_patch_list "${gc_patch_name} ${gc_patch_hash}\n")
endforeach()
set(gc_made_from "bdwgc ${TSLANG_GC_VERSION} from ${gc_release}\n${gc_patch_list}")

set(gc_patched "${CMAKE_CURRENT_BINARY_DIR}/patched/gc-${TSLANG_GC_VERSION}")
set(gc_stamp "${CMAKE_CURRENT_BINARY_DIR}/patched/gc-${TSLANG_GC_VERSION}.stamp")

set(gc_stamp_text "")
if (EXISTS "${gc_stamp}")
  file(READ "${gc_stamp}" gc_stamp_text)
endif()

if (NOT gc_stamp_text STREQUAL gc_made_from)
  find_package(Git REQUIRED)

  file(REMOVE "${gc_stamp}")
  file(REMOVE_RECURSE "${gc_patched}")
  file(COPY "${gc_release}/" DESTINATION "${gc_patched}")

  # git must not look for a repository above the copy: inside one it reads the paths of a patch
  # from the repository's top folder, finds none of them under the copy and applies nothing,
  # without an error. A patch is therefore also checked after it is applied - taking it out again
  # must be possible.
  set(gc_git "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}/patched"
      "${GIT_EXECUTABLE}" -c core.autocrlf=false -c core.safecrlf=false)

  foreach (gc_patch IN LISTS gc_patches)
    get_filename_component(gc_patch_name "${gc_patch}" NAME)
    execute_process(COMMAND ${gc_git} apply --whitespace=nowarn "${gc_patch}"
                    WORKING_DIRECTORY "${gc_patched}"
                    RESULT_VARIABLE gc_result OUTPUT_VARIABLE gc_output ERROR_VARIABLE gc_output)
    if (NOT gc_result EQUAL 0)
      message(FATAL_ERROR "${gc_patch_name} does not apply to bdwgc ${TSLANG_GC_VERSION}:\n${gc_output}")
    endif()
    execute_process(COMMAND ${gc_git} apply --reverse --check "${gc_patch}"
                    WORKING_DIRECTORY "${gc_patched}"
                    RESULT_VARIABLE gc_result OUTPUT_VARIABLE gc_output ERROR_VARIABLE gc_output)
    if (NOT gc_result EQUAL 0)
      message(FATAL_ERROR "${gc_patch_name} was not applied to bdwgc ${TSLANG_GC_VERSION}:\n${gc_output}")
    endif()
    message(STATUS "bdwgc ${TSLANG_GC_VERSION}: applied ${gc_patch_name}")
  endforeach()

  file(WRITE "${gc_stamp}" "${gc_made_from}")
else()
  message(STATUS "bdwgc ${TSLANG_GC_VERSION}: patched copy is up to date")
endif()

# A patch that changes re-runs this file, and so makes the copy again.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${gc_patches})

add_subdirectory("${gc_patched}" gc)

# Installed beside the collector: which patches it was built with, a line "<file> <sha256>" each.
# A machine that keeps its built collector (the self-hosted runner) reads it to see that the
# collector is older than the patches.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/patched/tslang-gc-patches.txt" "${gc_patch_list}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/patched/tslang-gc-patches.txt" DESTINATION .)
