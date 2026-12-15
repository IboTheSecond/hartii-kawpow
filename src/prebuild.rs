//! Next-epoch DAG pre-build policy: when to start, whether the device can hold two DAGs, how to pace background dispatches.
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Auto,
    On,
    Off,
}
impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "auto" => Some(Mode::Auto),
            "on" => Some(Mode::On),
            "off" => Some(Mode::Off),
            _ => None,
        }
    }
}

/// What to pre-build for the next epoch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Plan {
    /// nothing (outside the window, or mode off)
    None,
    /// only the CPU light cache (cheap; makes the post-boundary rebuild fast)
    CacheOnly,
    /// light cache on the CPU and the whole DAG on the GPU in the background
    Full,
}

/// True when `height` is inside the last `frac` of its epoch (frac 0.10 of 7500 = the last 750 donor blocks).
pub fn in_window(height: u64, epoch_len: u64, frac: f64) -> bool {
    let pos = height % epoch_len;
    let start = (epoch_len as f64 * (1.0 - frac.clamp(0.0, 1.0))).ceil() as u64;
    pos >= start
}

pub struct Sizes {
    pub cur_dataset: u64,
    pub cur_cache: u64,
    pub next_dataset: u64,
    pub next_cache: u64,
}

/// Memory policy. Two DAGs (plus both caches and headroom) must fit in the largest device heap for `Full` in auto mode.
/// `On` always tries Full (an allocation failure at run time falls back to CacheOnly).
pub fn decide(mode: Mode, in_win: bool, z: &Sizes, heap: u64, headroom: u64) -> Plan {
    if mode == Mode::Off || !in_win {
        return Plan::None;
    }
    if mode == Mode::On {
        return Plan::Full;
    }
    if z.cur_dataset + z.cur_cache + z.next_dataset + z.next_cache + headroom <= heap {
        Plan::Full
    } else {
        Plan::CacheOnly
    }
}

/// Pause after a background dispatch that took `d`, so the pre-build uses about `share` of the GPU time.
pub fn pause_after(d: Duration, share: f64) -> Duration {
    let share = share.clamp(0.01, 0.9);
    d.mul_f64((1.0 - share) / share)
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;
    #[test]
    fn window_boundaries() {
        assert!(!in_window(0, 7500, 0.10));
        assert!(!in_window(6749, 7500, 0.10));
        assert!(in_window(6750, 7500, 0.10));
        assert!(in_window(7499, 7500, 0.10));
        assert!(!in_window(7500, 7500, 0.10)); // first block of the next epoch
        assert!(in_window(4669902 / 7500 * 7500 + 7000, 7500, 0.10));
        assert!(!in_window(4669902, 7500, 0.10)); // 4669902 % 7500 = 2402
        assert!(in_window(100, 7500, 1.0));
        assert!(!in_window(7499, 7500, 0.0));
    }
    fn real() -> Sizes {
        use crate::ethash::*;
        Sizes { cur_dataset: dataset_size(622), cur_cache: cache_size(622), next_dataset: dataset_size(623), next_cache: cache_size(623) }
    }
    #[test]
    fn memory_decision_real_epochs() {
        let z = real();
        assert!(z.cur_dataset > 5 * GIB && z.next_dataset > z.cur_dataset);
        let head = 768 << 20;
        // this machine: 8034 MiB heap -> two 5.86 GiB DAGs cannot fit
        assert_eq!(decide(Mode::Auto, true, &z, 8034 << 20, head), Plan::CacheOnly);
        // 12 GiB card: 2 x 5.87 + caches + 0.75 headroom = 12.6 GiB, still not enough
        assert_eq!(decide(Mode::Auto, true, &z, 12 * GIB, head), Plan::CacheOnly);
        // 16 GiB and 24 GiB cards can
        assert_eq!(decide(Mode::Auto, true, &z, 16 * GIB, head), Plan::Full);
        assert_eq!(decide(Mode::Auto, true, &z, 24 * GIB, head), Plan::Full);
        // outside the window nothing happens, off never builds, on always tries
        assert_eq!(decide(Mode::Auto, false, &z, 24 * GIB, head), Plan::None);
        assert_eq!(decide(Mode::Off, true, &z, 24 * GIB, head), Plan::None);
        assert_eq!(decide(Mode::On, true, &z, 8 * GIB, head), Plan::Full);
        assert_eq!(decide(Mode::On, false, &z, 8 * GIB, head), Plan::None);
    }
    #[test]
    fn pacing_keeps_share() {
        let p = pause_after(Duration::from_millis(20), 0.08);
        assert_eq!(p.as_millis(), 230); // 20 ms busy + 230 ms pause = 8 %
        assert_eq!(Mode::parse("auto"), Some(Mode::Auto));
        assert_eq!(Mode::parse("x"), None);
    }
}
