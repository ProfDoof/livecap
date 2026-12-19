// A C interface to Apple's speech synthesis voices (the System Settings >
// Accessibility > Spoken Content voices). build.rs compiles this into the
// static library; src/speak/apple.rs calls it.
//
// Speaking blocks the calling thread on a semaphore until the voice has
// finished: AVSpeechSynthesizer writes into memory on its own queue, and the
// worker thread's run loop has no sources, so running it would only spin.
// Rust calls it from its own worker threads.

import AVFoundation
import Foundation

private func cString(_ s: String) -> UnsafeMutablePointer<CChar> {
    strdup(s)!
}

/// Every installed voice, as a JSON list of {id, name, lang}. Free the
/// result with livecap_apple_free_string.
@_cdecl("livecap_voices")
public func livecapVoices() -> UnsafeMutablePointer<CChar> {
    let voices = AVSpeechSynthesisVoice.speechVoices().map { v -> [String: String] in
        ["id": v.identifier, "name": v.name, "lang": v.language]
    }
    let json = (try? JSONSerialization.data(withJSONObject: voices)) ?? Data("[]".utf8)
    return cString(String(decoding: json, as: UTF8.self))
}

private final class Speaker {
    let synthesizer = AVSpeechSynthesizer()
    let voice: AVSpeechSynthesisVoice
    init(_ voice: AVSpeechSynthesisVoice) { self.voice = voice }
}

/// What the synthesizer has written so far, shared with its callback.
private final class Collected: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private var rate: Double = 0
    private var finished = false
    /// Signalled once, when the last buffer has arrived.
    let done = DispatchSemaphore(value: 0)

    func add(_ buffer: AVAudioPCMBuffer) {
        let n = Int(buffer.frameLength)
        var chunk: [Float]
        if let f = buffer.floatChannelData {
            chunk = Array(UnsafeBufferPointer(start: f[0], count: n))
        } else if let i = buffer.int16ChannelData {
            chunk = UnsafeBufferPointer(start: i[0], count: n).map { Float($0) / 32768 }
        } else if let i = buffer.int32ChannelData {
            chunk = UnsafeBufferPointer(start: i[0], count: n).map { Float($0) / 2147483648 }
        } else {
            chunk = []
        }
        lock.lock()
        samples.append(contentsOf: chunk)
        rate = buffer.format.sampleRate
        lock.unlock()
        // An empty buffer marks the end of the utterance.
        if n == 0 { finish() }
    }

    func finish() {
        lock.lock()
        finished = true
        lock.unlock()
        done.signal()
    }

    var isFinished: Bool {
        lock.lock()
        defer { lock.unlock() }
        return finished
    }

    func take() -> ([Float], Double) {
        lock.lock()
        defer { lock.unlock() }
        return (samples, rate)
    }
}

/// A handle for the voice with this identifier, or nil if it is not installed.
@_cdecl("livecap_voice_open")
public func livecapVoiceOpen(_ id: UnsafePointer<CChar>) -> UnsafeMutableRawPointer? {
    guard let voice = AVSpeechSynthesisVoice(identifier: String(cString: id)) else { return nil }
    return Unmanaged.passRetained(Speaker(voice)).toOpaque()
}

/// Speaks `text` into memory: mono samples at `rate`, `count` of them, to
/// free with livecap_voice_free_samples. Nil if the voice produced nothing
/// within 30 seconds.
@_cdecl("livecap_voice_say")
public func livecapVoiceSay(
    _ handle: UnsafeMutableRawPointer, _ text: UnsafePointer<CChar>,
    _ rate: UnsafeMutablePointer<Double>, _ count: UnsafeMutablePointer<Int>
) -> UnsafeMutablePointer<Float>? {
    let speaker = Unmanaged<Speaker>.fromOpaque(handle).takeUnretainedValue()
    let utterance = AVSpeechUtterance(string: String(cString: text))
    utterance.voice = speaker.voice
    let collected = Collected()
    speaker.synthesizer.write(utterance) { buffer in
        if let pcm = buffer as? AVAudioPCMBuffer {
            collected.add(pcm)
        } else {
            collected.finish()
        }
    }
    // The synthesizer delivers buffers on its own queue, not this thread's
    // run loop (which has no sources here, so running it would only spin).
    _ = collected.done.wait(timeout: .now() + 30)
    let (samples, sampleRate) = collected.take()
    guard collected.isFinished, !samples.isEmpty, sampleRate > 0 else { return nil }
    let out = UnsafeMutablePointer<Float>.allocate(capacity: samples.count)
    out.initialize(from: samples, count: samples.count)
    rate.pointee = sampleRate
    count.pointee = samples.count
    return out
}

@_cdecl("livecap_voice_free_samples")
public func livecapVoiceFreeSamples(_ samples: UnsafeMutablePointer<Float>) {
    samples.deallocate()
}

@_cdecl("livecap_voice_close")
public func livecapVoiceClose(_ handle: UnsafeMutableRawPointer) {
    Unmanaged<Speaker>.fromOpaque(handle).release()
}
