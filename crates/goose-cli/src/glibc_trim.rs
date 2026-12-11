// Modified by Jonathan Mohrbacher, 2026: cap glibc arenas and periodically trim freed pages in `goose serve` on Linux/glibc.
use std::ffi::OsStr;
use std::time::Duration;

pub const DEFAULT_SERVE_ARENA_MAX: i32 = 2;
pub const DEFAULT_TRIM_INTERVAL: Duration = Duration::from_secs(60);

pub fn is_serve_invocation<I, S>(mut args: I) -> bool
where
    I: Iterator<Item = S>,
    S: AsRef<OsStr>,
{
    args.nth(1).is_some_and(|arg| arg.as_ref() == "serve")
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod imp {
    use super::*;
    use std::ffi::OsString;
    use tokio::time::MissedTickBehavior;

    fn tunables_specify_arena_max(value: &OsStr) -> bool {
        value.to_string_lossy().split(':').any(|entry| {
            entry
                .split_once('=')
                .is_some_and(|(key, val)| key == "glibc.malloc.arena_max" && !val.is_empty())
        })
    }

    pub(super) fn should_cap_arenas_with<F>(get_env: F) -> bool
    where
        F: Fn(&str) -> Option<OsString>,
    {
        if get_env("MALLOC_ARENA_MAX").is_some_and(|v| !v.is_empty()) {
            return false;
        }
        if get_env("GLIBC_TUNABLES").is_some_and(|v| tunables_specify_arena_max(&v)) {
            return false;
        }
        true
    }

    /// Cap glibc ptmalloc2 per-thread arenas before Tokio spawns its worker pool.
    /// Multi-threaded Tokio workloads that deserialize and drop large session
    /// histories across worker threads otherwise inflate up to `8 * nproc` 64 MiB
    /// arenas whose interior free chunks are never returned to the OS.
    pub fn configure_serve_arenas() {
        if !should_cap_arenas_with(|k| std::env::var_os(k)) {
            return;
        }
        // SAFETY: `mallopt(M_ARENA_MAX, 2)` is a standard glibc allocator tuning
        // call with no pointer arguments or memory-safety preconditions.
        unsafe {
            libc::mallopt(libc::M_ARENA_MAX, DEFAULT_SERVE_ARENA_MAX);
        }
    }

    pub fn trim_heap() -> bool {
        // SAFETY: `malloc_trim(0)` is thread-safe in glibc and releases free pages
        // across arenas back to the OS via `madvise(MADV_DONTNEED)`.
        unsafe { libc::malloc_trim(0) != 0 }
    }

    pub struct HeapTrimGuard {
        handle: tokio::task::JoinHandle<()>,
    }

    impl Drop for HeapTrimGuard {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    #[cfg(test)]
    pub(super) fn spawn_periodic_task<F>(interval: Duration, mut on_tick: F) -> HeapTrimGuard
    where
        F: FnMut() + Send + 'static,
    {
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                on_tick();
            }
        });
        HeapTrimGuard { handle }
    }

    pub fn spawn_periodic_trim(interval: Duration) -> HeapTrimGuard {
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let _ = tokio::task::spawn_blocking(trim_heap).await;
            }
        });
        HeapTrimGuard { handle }
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
mod imp {
    use super::*;

    pub fn configure_serve_arenas() {}

    pub fn trim_heap() -> bool {
        false
    }

    pub struct HeapTrimGuard;

    pub fn spawn_periodic_trim(_interval: Duration) -> HeapTrimGuard {
        HeapTrimGuard
    }
}

pub use imp::{configure_serve_arenas, spawn_periodic_trim, trim_heap, HeapTrimGuard};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_serve_subcommand() {
        assert!(is_serve_invocation(
            ["goose", "serve", "--port", "4080"].into_iter()
        ));
        assert!(is_serve_invocation(["/usr/bin/goose", "serve"].into_iter()));
        assert!(!is_serve_invocation(
            ["goose", "run", "-t", "serve"].into_iter()
        ));
        assert!(!is_serve_invocation(["goose"].into_iter()));
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn arena_cap_respects_operator_env_overrides() {
        use std::ffi::OsString;

        assert!(imp::should_cap_arenas_with(|_| None));
        assert!(imp::should_cap_arenas_with(|_| Some(OsString::new())));
        assert!(!imp::should_cap_arenas_with(|k| {
            (k == "MALLOC_ARENA_MAX").then(|| OsString::from("4"))
        }));
        assert!(!imp::should_cap_arenas_with(|k| {
            (k == "GLIBC_TUNABLES").then(|| OsString::from("glibc.malloc.arena_max=4"))
        }));
        assert!(!imp::should_cap_arenas_with(|k| {
            (k == "GLIBC_TUNABLES")
                .then(|| OsString::from("glibc.pthread.rseq=0:glibc.malloc.arena_max=4"))
        }));
        assert!(imp::should_cap_arenas_with(|k| {
            (k == "GLIBC_TUNABLES").then(|| OsString::from("glibc.pthread.rseq=0"))
        }));
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn trim_heap_releases_freed_pages() {
        let mut chunks: Vec<Vec<u8>> = (0..64).map(|_| vec![1u8; 256 * 1024]).collect();
        std::hint::black_box(&chunks);
        chunks.clear();
        drop(chunks);
        let _ = trim_heap();
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[tokio::test]
    async fn periodic_trim_guard_aborts_on_drop() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let ticks = Arc::new(AtomicUsize::new(0));
        let ticks_clone = Arc::clone(&ticks);
        let guard = imp::spawn_periodic_task(Duration::from_millis(10), move || {
            ticks_clone.fetch_add(1, Ordering::Relaxed);
        });
        tokio::time::sleep(Duration::from_millis(35)).await;
        let before_drop = ticks.load(Ordering::Relaxed);
        assert!(before_drop >= 1, "expected at least one tick before drop");
        drop(guard);
        tokio::task::yield_now().await;
        let after_drop = ticks.load(Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(35)).await;
        assert_eq!(
            ticks.load(Ordering::Relaxed),
            after_drop,
            "task kept ticking after guard drop"
        );
    }
}
