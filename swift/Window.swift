// Spaces and the menu bar: AppKit features winit does not offer. Call
// everything here on the main thread.

import AppKit

/// Puts the window holding `view` on every Space, or on one. Both include
/// full-screen apps' Spaces. Following the user onto every Space only works
/// for an accessory app.
@_cdecl("livecap_set_all_spaces")
public func livecapSetAllSpaces(_ view: UnsafeMutableRawPointer, _ all: Bool) {
    guard let window = window(of: view) else { return }
    window.collectionBehavior.insert(.fullScreenAuxiliary)
    if all {
        window.collectionBehavior.insert(.canJoinAllSpaces)
    } else {
        window.collectionBehavior.remove(.canJoinAllSpaces)
    }
    reshow(window)
}

/// Brings the window to the Space the user is on, in front.
@_cdecl("livecap_move_here")
public func livecapMoveHere(_ view: UnsafeMutableRawPointer) {
    guard let window = window(of: view) else { return }
    reshow(window)
    NSApp.activate()
    window.makeKey()
}

/// Takes the window off screen and puts it straight back. macOS applies
/// Spaces settings only when a window comes on screen, and a window coming
/// on screen lands on the Space the user is looking at.
private func reshow(_ window: NSWindow) {
    guard window.isVisible else { return }
    window.orderOut(nil)
    window.orderFrontRegardless()
}

/// Shows the window, in front and on the Space the user is on, or hides it.
@_cdecl("livecap_set_shown")
public func livecapSetShown(_ view: UnsafeMutableRawPointer, _ shown: Bool) {
    guard let window = window(of: view) else { return }
    if shown {
        window.orderFrontRegardless()
        NSApp.activate()
        window.makeKey()
    } else {
        window.orderOut(nil)
    }
}

private func window(of view: UnsafeMutableRawPointer) -> NSWindow? {
    Unmanaged<NSView>.fromOpaque(view).takeUnretainedValue().window
}

/// What a menu bar item asks for. The numbers are shared with gui.rs.
private enum MenuAction: Int32 {
    case toggleCaptions = 1
    case moveHere = 2
    case toggleAllSpaces = 3
    case settings = 4
    case quit = 5
    case saveRecording = 6
    case toggleMute = 7
    case models = 8
}

/// The menu bar icon and its menu. Clicks are passed to Rust as action numbers.
private final class MenuBar: NSObject {
    let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    let callback: @convention(c) (Int32) -> Void
    let toggleCaptions = NSMenuItem(title: "Start Captions", action: nil, keyEquivalent: "")
    let allSpaces = NSMenuItem(title: "Show on Every Space", action: nil, keyEquivalent: "")
    let mute = NSMenuItem(title: "Mute Speaking", action: nil, keyEquivalent: "")

    init(_ callback: @escaping @convention(c) (Int32) -> Void) {
        self.callback = callback
        super.init()
        let menu = NSMenu()
        add(toggleCaptions, .toggleCaptions, to: menu)
        add(mute, .toggleMute, to: menu)
        add(NSMenuItem(title: "Move Window to This Space", action: nil, keyEquivalent: ""), .moveHere, to: menu)
        add(allSpaces, .toggleAllSpaces, to: menu)
        menu.addItem(.separator())
        add(NSMenuItem(title: "Settings…", action: nil, keyEquivalent: ","), .settings, to: menu)
        add(NSMenuItem(title: "Models…", action: nil, keyEquivalent: ""), .models, to: menu)
        add(NSMenuItem(title: "Save the Last Minute of Audio", action: nil, keyEquivalent: ""), .saveRecording, to: menu)
        menu.addItem(.separator())
        add(NSMenuItem(title: "Quit livecap", action: nil, keyEquivalent: "q"), .quit, to: menu)
        item.menu = menu
        update(running: false, allSpaces: false, speakMode: false, canMute: false, muted: false)
    }

    private func add(_ entry: NSMenuItem, _ action: MenuAction, to menu: NSMenu) {
        entry.target = self
        entry.action = #selector(clicked(_:))
        entry.tag = Int(action.rawValue)
        menu.addItem(entry)
    }

    @objc func clicked(_ sender: NSMenuItem) {
        callback(Int32(sender.tag))
    }

    func update(running: Bool, allSpaces on: Bool, speakMode: Bool, canMute: Bool, muted: Bool) {
        let what = speakMode ? "Speaking" : "Captions"
        toggleCaptions.title = running ? "Stop \(what)" : "Start \(what)"
        allSpaces.state = on ? .on : .off
        mute.isHidden = !canMute
        mute.state = muted ? .on : .off
        let symbol = !running ? "captions.bubble" : speakMode ? (muted ? "mic.slash.fill" : "mic.fill") : "captions.bubble.fill"
        let image = NSImage(systemSymbolName: symbol, accessibilityDescription: "livecap")
        image?.isTemplate = true  // drawn in the menu bar's own colour
        item.button?.image = image
    }
}

private var menuBar: MenuBar?

/// Adds the menu bar icon. `callback` receives a `MenuAction` number per click.
@_cdecl("livecap_menu_bar_install")
public func livecapMenuBarInstall(_ callback: @escaping @convention(c) (Int32) -> Void) {
    menuBar = MenuBar(callback)
}

/// Shows whether captions or speaking are running, whether speaking is muted,
/// and where the window lives.
@_cdecl("livecap_menu_bar_update")
public func livecapMenuBarUpdate(_ running: Bool, _ allSpaces: Bool, _ speakMode: Bool, _ canMute: Bool, _ muted: Bool) {
    menuBar?.update(running: running, allSpaces: allSpaces, speakMode: speakMode, canMute: canMute, muted: muted)
}

/// Shows an error in a dialog and waits for it to be dismissed: for errors
/// when there is no terminal to print them to, as when started from Finder.
/// The displays' usable areas (without the menu bar and Dock) in points, as
/// x, y, width, height, with y measured down from the top of the main
/// display, as winit places windows. Writes at most `max`; returns how many.
@_cdecl("livecap_screens")
public func livecapScreens(_ out: UnsafeMutablePointer<Double>, _ max: Int) -> Int {
    let screens = NSScreen.screens
    guard let main = screens.first else { return 0 }
    let top = main.frame.maxY
    var n = 0
    for screen in screens where n < max {
        let f = screen.visibleFrame
        out[n * 4] = f.minX
        out[n * 4 + 1] = top - f.maxY
        out[n * 4 + 2] = f.width
        out[n * 4 + 3] = f.height
        n += 1
    }
    return n
}

@_cdecl("livecap_show_error")
public func livecapShowError(_ message: UnsafePointer<CChar>) {
    let alert = NSAlert()
    alert.alertStyle = .critical
    alert.messageText = "livecap could not start"
    alert.informativeText = String(cString: message)
    // A process that never opened its window may not be allowed any yet.
    if NSApplication.shared.activationPolicy() == .prohibited {
        NSApplication.shared.setActivationPolicy(.accessory)
    }
    NSApplication.shared.activate(ignoringOtherApps: true)
    alert.runModal()
}
