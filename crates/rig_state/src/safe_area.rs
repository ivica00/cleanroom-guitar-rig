//! Thread-safe display cutout & system gesture safe-area insets (in logical dp/points).
//!
//! Populated dynamically on Android from `WindowInsetsCompat` (`displayCutout` + `systemGestures`)
//! via JNI so top bar, VU meters, amp canvas, and floating drawers stay clear of punch-hole
//! cameras (e.g. Xiaomi 14 20:9 OLED), rounded corners, and gesture navigation bars.

use std::sync::atomic::{AtomicU32, Ordering};

/// Safe-area margins in logical points (`dp`). Zero on desktop platforms.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SafeAreaInsets {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

static SAFE_LEFT: AtomicU32 = AtomicU32::new(0);
static SAFE_TOP: AtomicU32 = AtomicU32::new(0);
static SAFE_RIGHT: AtomicU32 = AtomicU32::new(0);
static SAFE_BOTTOM: AtomicU32 = AtomicU32::new(0);

/// Update the active display safe-area insets (in logical `dp`). Safe to call from any thread.
pub fn set_safe_area_insets(insets: SafeAreaInsets) {
    SAFE_LEFT.store(insets.left.max(0.0).min(128.0).to_bits(), Ordering::Relaxed);
    SAFE_TOP.store(insets.top.max(0.0).min(128.0).to_bits(), Ordering::Relaxed);
    SAFE_RIGHT.store(insets.right.max(0.0).min(128.0).to_bits(), Ordering::Relaxed);
    SAFE_BOTTOM.store(insets.bottom.max(0.0).min(128.0).to_bits(), Ordering::Relaxed);
}

/// Read the latest display safe-area insets (in logical `dp`).
#[inline]
pub fn safe_area_insets() -> SafeAreaInsets {
    SafeAreaInsets {
        left: f32::from_bits(SAFE_LEFT.load(Ordering::Relaxed)),
        top: f32::from_bits(SAFE_TOP.load(Ordering::Relaxed)),
        right: f32::from_bits(SAFE_RIGHT.load(Ordering::Relaxed)),
        bottom: f32::from_bits(SAFE_BOTTOM.load(Ordering::Relaxed)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safe_area_insets_store_and_clamp() {
        set_safe_area_insets(SafeAreaInsets {
            left: 34.5,
            top: 0.0,
            right: 16.0,
            bottom: 20.0,
        });
        let got = safe_area_insets();
        assert!((got.left - 34.5).abs() < 1e-5);
        assert!((got.right - 16.0).abs() < 1e-5);
        assert!((got.bottom - 20.0).abs() < 1e-5);

        // Reset to zero so other tests see clean desktop defaults
        set_safe_area_insets(SafeAreaInsets::default());
        assert_eq!(safe_area_insets(), SafeAreaInsets::default());
    }
}
