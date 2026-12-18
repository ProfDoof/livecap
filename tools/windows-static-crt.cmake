# CMake toolchain file for Windows builds: every C and C++ library built by a
# crate's build script uses the static C runtime (/MT), like CTranslate2 does.
# Used through CMAKE_TOOLCHAIN_FILE; see CLAUDE.md.
#
# cmake-rs passes /MT in CMAKE_<LANG>_FLAGS, but that is not enough:
# - projects with policy CMP0091 take the runtime from CMAKE_MSVC_RUNTIME_LIBRARY;
# - older ones (oneDNN) put /MD in CMAKE_<LANG>_FLAGS_<CONFIG>, which comes
#   later on the command line and wins. Cached here first, CMake keeps these.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
foreach(lang C CXX)
  set(CMAKE_${lang}_FLAGS_RELEASE "/MT /O2 /Ob2 /DNDEBUG" CACHE STRING "")
  set(CMAKE_${lang}_FLAGS_RELWITHDEBINFO "/MT /Zi /O2 /Ob1 /DNDEBUG" CACHE STRING "")
  set(CMAKE_${lang}_FLAGS_MINSIZEREL "/MT /O1 /Ob1 /DNDEBUG" CACHE STRING "")
  set(CMAKE_${lang}_FLAGS_DEBUG "/MTd /Zi /Ob0 /Od /RTC1" CACHE STRING "")
endforeach()

# espeak-ng (Piper voices) needs a shim to build with Visual Studio 2026; see
# windows-espeak-ng.h.
set(CMAKE_PROJECT_espeak-ng_INCLUDE "${CMAKE_CURRENT_LIST_DIR}/windows-espeak-ng.cmake")
