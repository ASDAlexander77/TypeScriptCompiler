# tslang_version_details(<target> <description>): the name and version Windows shows for a program or DLL, the same for
# all of a release's. A release build has the tag, v0.0-pre-alpha164 (0.0.164.0 as numbers); any other has 0.0.0-dev, not
# the commit, so that a commit alone links nothing again.
function(tslang_version_details target description)
  if (NOT MSVC)
    return()
  endif()

  set(VERSION_DETAILS_DESCRIPTION "${description}")
  if (TSLANG_PACKAGE_VERSION)
    set(VERSION_DETAILS_VERSION "${TSLANG_PACKAGE_VERSION}")
  else()
    set(VERSION_DETAILS_VERSION "0.0.0-dev")
  endif()

  # v<major>.<minor>-pre-alpha<n>, or v<major>.<minor>.<patch>
  set(VERSION_DETAILS_NUMBERS "0,0,0,0")
  if (VERSION_DETAILS_VERSION MATCHES "^v?([0-9]+)\\.([0-9]+)[^0-9]+([0-9]+)$")
    set(VERSION_DETAILS_NUMBERS "${CMAKE_MATCH_1},${CMAKE_MATCH_2},${CMAKE_MATCH_3},0")
  endif()

  set(VERSION_DETAILS_FLAGS "0")
  if (VERSION_DETAILS_VERSION MATCHES "-")
    set(VERSION_DETAILS_FLAGS "VS_FF_PRERELEASE")
  endif()

  get_target_property(type ${target} TYPE)
  if (type STREQUAL "EXECUTABLE")
    set(VERSION_DETAILS_TYPE "VFT_APP")
    set(VERSION_DETAILS_FILE "${target}.exe")
  else()
    set(VERSION_DETAILS_TYPE "VFT_DLL")
    set(VERSION_DETAILS_FILE "${target}.dll")
  endif()

  set(rc "${CMAKE_CURRENT_BINARY_DIR}/${target}_version.rc")
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/version_details.rc.in" "${rc}" @ONLY)
  target_sources(${target} PRIVATE "${rc}")
endfunction()
