//! Keep the C library from holding on to the memory of large buffers.

/// Buffers of at least this size, such as frames, get a mapping of their own, which goes when
/// they do. By default glibc raises the limit to the largest buffer freed so far, and then puts
/// frames where they stay in memory below whatever was allocated after them.
#[cfg(target_env = "gnu")]
const OWN_MAPPING_BYTES: libc::c_int = 4 << 20;

/// Call once, before starting threads. Not for the client: it copies whole pictures to decode
/// into, and with fast scrolling at 4K, new memory for each of them made that take a third longer.
/// [`trim`] when idle is enough there.
pub fn init() {
    // SAFETY: only sets parameters of the allocator.
    #[cfg(target_env = "gnu")]
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, OWN_MAPPING_BYTES);
        // What smaller buffers leave free at the end of a heap: enough to not ask the system for
        // the same memory again with every frame.
        libc::mallopt(libc::M_TRIM_THRESHOLD, 2 * OWN_MAPPING_BYTES);
    }
}

/// Call once, before starting threads. All of them then share one heap. By default glibc gives them
/// several, and each keeps the room of the largest pictures decoded there: [`trim`] does not
/// reach the end of any but the first. For a client that stays through many connections.
pub fn share() {
    // SAFETY: only sets a parameter of the allocator.
    #[cfg(target_env = "gnu")]
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, 1);
    }
}

/// Return the memory of freed buffers to the system. Takes a few milliseconds.
pub fn trim() {
    // SAFETY: no preconditions.
    #[cfg(target_env = "gnu")]
    unsafe {
        libc::malloc_trim(0);
    }
}
