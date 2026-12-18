# Included by CMake right after espeak-ng's project() call, through
# CMAKE_PROJECT_espeak-ng_INCLUDE in tools/windows-static-crt.cmake: forces
# windows-espeak-ng.h into its sources, as MSVC's /D cannot define a
# function-like macro. Only espeak-ng gets it.
if(MSVC)
  add_compile_options("/FI${CMAKE_CURRENT_LIST_DIR}/windows-espeak-ng.h")
endif()
