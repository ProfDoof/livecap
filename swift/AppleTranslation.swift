// A C interface to Apple's Translation framework, which has only a Swift API.
// build.rs compiles this into a static library; src/translate/apple.rs calls it.
//
// Every function blocks the calling thread until Translation answers. Rust calls
// them from its own worker threads, never from a thread Swift concurrency runs on.

import Foundation
import Translation

// Status codes. Keep in step with `Availability` in src/translate/apple.rs.
private let statusInstalled: Int32 = 0
private let statusNeedsDownload: Int32 = 1
private let statusUnsupported: Int32 = 2
private let statusOSTooOld: Int32 = 3

private final class ResultBox<T>: @unchecked Sendable {
    var value: Result<T, Error>?
}

/// Runs async work to completion on a detached task and waits for it.
private func blocking<T>(_ work: @escaping @Sendable () async throws -> T) -> Result<T, Error> {
    let done = DispatchSemaphore(value: 0)
    let box = ResultBox<T>()
    Task.detached {
        do { box.value = .success(try await work()) } catch { box.value = .failure(error) }
        done.signal()
    }
    done.wait()
    return box.value!
}

private func language(_ code: UnsafePointer<CChar>) -> Locale.Language {
    Locale.Language(identifier: String(cString: code))
}

@_cdecl("livecap_apple_status")
public func livecapAppleStatus(_ source: UnsafePointer<CChar>, _ target: UnsafePointer<CChar>) -> Int32 {
    guard #available(macOS 26.0, *) else { return statusOSTooOld }
    let from = language(source), to = language(target)
    let status = blocking { await LanguageAvailability().status(from: from, to: to) }
    switch status {
    case .success(.installed): return statusInstalled
    case .success(.supported): return statusNeedsDownload
    default: return statusUnsupported
    }
}

/// Holds a TranslationSession, which only exists on macOS 26 and later.
private final class SessionBox: @unchecked Sendable {
    let session: AnyObject
    init(_ session: AnyObject) { self.session = session }
}

/// Returns a session handle, or nil on macOS older than 26.
@_cdecl("livecap_apple_open")
public func livecapAppleOpen(_ source: UnsafePointer<CChar>, _ target: UnsafePointer<CChar>) -> UnsafeMutableRawPointer? {
    guard #available(macOS 26.0, *) else { return nil }
    let session = TranslationSession(installedSource: language(source), target: language(target))
    return Unmanaged.passRetained(SessionBox(session)).toOpaque()
}

/// Translates `text`. Returns a string to free with `livecap_apple_free_string`:
/// the translation if `*ok` is set to true, otherwise an error message.
@_cdecl("livecap_apple_translate")
public func livecapAppleTranslate(
    _ handle: UnsafeMutableRawPointer,
    _ text: UnsafePointer<CChar>,
    _ ok: UnsafeMutablePointer<Bool>
) -> UnsafeMutablePointer<CChar>? {
    guard #available(macOS 26.0, *) else {
        ok.pointee = false
        return strdup("Apple Translation needs macOS 26 or later")
    }
    let box = Unmanaged<SessionBox>.fromOpaque(handle).takeUnretainedValue()
    let session = box.session as! TranslationSession
    let input = String(cString: text)
    switch blocking({ try await session.translate(input).targetText }) {
    case .success(let output):
        ok.pointee = true
        return strdup(output)
    case .failure(let error):
        ok.pointee = false
        return strdup(String(describing: error))
    }
}

@_cdecl("livecap_apple_close")
public func livecapAppleClose(_ handle: UnsafeMutableRawPointer) {
    Unmanaged<SessionBox>.fromOpaque(handle).release()
}

/// Hands the main thread to Apple's frameworks for good. Translation does part
/// of its work on the main queue, so if the main thread is ever blocked waiting
/// for a translation, the two deadlock. Never returns; the app exits from
/// another thread.
@_cdecl("livecap_apple_serve_main_thread")
public func livecapAppleServeMainThread() -> Never {
    dispatchMain()
}

@_cdecl("livecap_apple_free_string")
public func livecapAppleFreeString(_ s: UnsafeMutablePointer<CChar>?) {
    free(s)
}
