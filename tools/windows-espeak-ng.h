/* Forced into every espeak-ng source file on Windows (see
 * tools/windows-espeak-ng.cmake). The espeak-ng in espeak-rs-sys 0.2.0 tests
 * __has_include_next in its compat headers, which MSVC lacks: Visual Studio
 * 2026 (MSVC 14.52) stops with C7780 where 2022 let it pass. espeak-ng made
 * the same fix upstream (espeak-ng#2702); drop this once espeak-rs-sys
 * bundles it. */
#ifndef __has_include_next
#define __has_include_next(header) 0
#endif
