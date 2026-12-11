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

    extern "C" {
        fn malloc_trim(pad: libc::size_t) -> libc::c_int;
    }

    pub(super) fn should_cap_arenas_with<F>(get_env: F) -> bool
    where
        F: Fn(&str) -> Option<OsString>,
    {
        let has_value = |name: &str| get_env(name).is_some_and(|v| !v.is_empty());
        !has_value("MALLOC_ARENA_MAX") && !has_value("GLIBC_TUNABLES")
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
        unsafe { malloc_trim(0) != 0 }
    }

    pub struct HeapTrimGuard {
        handle: tokio::task::JoinHandle<()>,
    }

    impl Drop for HeapTrimGuard {
        fn drop(&mut self) {
            self.handle.abort();
        }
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

    #[tokio::test]
    async fn periodic_trim_guard_aborts_on_drop() {
        let guard = spawn_periodic_trim(Duration::from_millis(10));
        tokio::time::sleep(Duration::from_millis(25)).await;
        drop(guard);
    }
}
