//! Where a window was, and whether it can go back there: a display may have
//! been unplugged or rearranged since.

use eframe::egui::{self, Pos2, Rect, Vec2};

/// Height of the strip along a window's top, its title bar, that must land on
/// a display for the window to be put back where it was.
const TITLE_BAR: f32 = 28.0;
/// How much of the title bar must be on a display, so it can be dragged.
const MIN_VISIBLE: f32 = 80.0;

/// A window's place, in points.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    /// The outer top-left corner.
    pub position: Pos2,
    /// The inner size.
    pub size: Vec2,
    /// Pixels per point where it was, to compare with displays in pixels.
    pub pixels_per_point: f32,
}

impl Placement {
    /// What a viewport reports about itself, once it is shown.
    pub fn of(info: &egui::ViewportInfo) -> Option<Self> {
        Some(Self {
            position: info.outer_rect?.min,
            size: info.inner_rect?.size(),
            pixels_per_point: info.native_pixels_per_point?,
        })
    }

    /// This placement if its title bar is on a connected display, shrunk to
    /// fit that display; otherwise `None`, for the system's default place.
    pub fn on_screen(self) -> Option<Self> {
        let title = Rect::from_min_size(self.position, Vec2::new(self.size.x, TITLE_BAR));
        fits(self, title)
    }
}

#[cfg(target_os = "macos")]
fn fits(placement: Placement, title: Rect) -> Option<Placement> {
    let screen = screens().into_iter().find(|s| {
        let shared = s.intersect(title);
        shared.width() >= MIN_VISIBLE && shared.height() >= 1.0
    })?;
    let size = placement.size.min(screen.size() - Vec2::new(0.0, TITLE_BAR));
    Some(Placement { size, ..placement })
}

/// The displays' usable areas (without the menu bar and Dock), in points,
/// with the origin at the top-left of the main display, as windows are placed.
#[cfg(target_os = "macos")]
fn screens() -> Vec<Rect> {
    unsafe extern "C" {
        fn livecap_screens(out: *mut f64, max: usize) -> usize;
    }
    const MAX: usize = 16;
    let mut out = [0.0f64; MAX * 4];
    // SAFETY: `out` holds MAX rectangles of four numbers.
    let n = unsafe { livecap_screens(out.as_mut_ptr(), MAX) }.min(MAX);
    out[..n * 4]
        .chunks(4)
        .map(|r| Rect::from_min_size(Pos2::new(r[0] as f32, r[1] as f32), Vec2::new(r[2] as f32, r[3] as f32)))
        .collect()
}

#[cfg(windows)]
fn fits(placement: Placement, title: Rect) -> Option<Placement> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONULL, MonitorFromRect};
    // Windows places windows in pixels; the middle of the title bar must be
    // on a display.
    let ppp = placement.pixels_per_point;
    let middle = title.center();
    let half = MIN_VISIBLE / 2.0;
    let rect = RECT {
        left: ((middle.x - half) * ppp) as i32,
        top: (title.top() * ppp) as i32,
        right: ((middle.x + half) * ppp) as i32,
        bottom: (title.bottom() * ppp) as i32,
    };
    // SAFETY: plain call with a rectangle on the stack.
    let monitor = unsafe { MonitorFromRect(&rect, MONITOR_DEFAULTTONULL) };
    (!monitor.is_null()).then_some(placement)
}

#[cfg(not(any(target_os = "macos", windows)))]
fn fits(_: Placement, _: Rect) -> Option<Placement> {
    None
}
