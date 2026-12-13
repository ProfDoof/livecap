// Window tweaks AppKit offers but winit does not.

import AppKit

/// Shows the window holding `view` on every Space, and over full-screen apps,
/// so captions stay visible wherever the user goes. Only takes effect for an
/// accessory app (see gui.rs). Call on the main thread.
@_cdecl("livecap_show_on_all_spaces")
public func livecapShowOnAllSpaces(_ view: UnsafeMutableRawPointer) {
    let view = Unmanaged<NSView>.fromOpaque(view).takeUnretainedValue()
    view.window?.collectionBehavior.formUnion([.canJoinAllSpaces, .fullScreenAuxiliary])
}

