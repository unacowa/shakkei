//! Limits on connections that have not authenticated yet.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

/// Limits on peers that have not authenticated yet.
#[derive(Debug, Clone, Copy)]
pub struct AuthLimits {
    /// How long a peer has, from accepting its connection, to finish the QUIC handshake,
    /// open the control stream and send its preamble and `AuthRequest`. Keep-alives would
    /// otherwise hold an idle unauthenticated connection open forever.
    pub timeout: Duration,
    /// Most connections that may be waiting to authenticate at once, so unauthenticated
    /// peers cannot pile up connections (and their buffers) without limit; a new one
    /// evicts the oldest. Once half are taken, peers must also prove they own their source
    /// address (a QUIC Retry), so packets with forged sources cannot fill the rest.
    pub max_pending: usize,
    /// Most of those that may come from one source (an IPv4 address or an IPv6 /64); more
    /// are refused. Only the first from a source is admitted without a Retry, so forged
    /// packets cannot use up another address's share.
    pub max_pending_per_source: usize,
}

impl Default for AuthLimits {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(10),
            max_pending: 32,
            max_pending_per_source: 8,
        }
    }
}

/// Where an unauthenticated connection comes from, for [`AuthLimits::max_pending_per_source`].
/// An IPv6 host usually has a whole /64 to pick addresses from.
fn auth_source(addr: SocketAddr) -> IpAddr {
    match addr.ip().to_canonical() {
        IpAddr::V6(ip) => {
            let prefix = u128::from(ip) & !((1u128 << 64) - 1);
            IpAddr::V6(prefix.into())
        }
        v4 => v4,
    }
}

/// Connections waiting to authenticate, oldest first, and how many come from each source.
#[derive(Default)]
pub(super) struct PendingCounts {
    next_id: u64,
    entries: std::collections::BTreeMap<u64, PendingEntry>,
    by_source: HashMap<IpAddr, usize>,
}

struct PendingEntry {
    source: IpAddr,
    /// Dropped to evict the connection (see [`PendingAuth::evicted`]).
    _evict: tokio::sync::oneshot::Sender<()>,
}

impl PendingCounts {
    /// Forget entry `id`; it no longer counts against any limit.
    fn remove(&mut self, id: u64) -> Option<PendingEntry> {
        let entry = self.entries.remove(&id)?;
        if let Some(n) = self.by_source.get_mut(&entry.source) {
            *n -= 1;
            if *n == 0 {
                self.by_source.remove(&entry.source);
            }
        }
        Some(entry)
    }
}

/// What to do with a new connection, from [`PendingAuth::admit`].
pub(super) enum Admission {
    Admit(PendingAuth),
    /// Ask the peer to prove its address first.
    Retry,
    Refuse,
}

/// Counts a connection as waiting to authenticate until dropped.
pub(super) struct PendingAuth {
    counts: Arc<std::sync::Mutex<PendingCounts>>,
    id: u64,
    evicted: Option<tokio::sync::oneshot::Receiver<()>>,
}

impl PendingAuth {
    /// When all slots are taken, the oldest connection is evicted to make room: an honest
    /// client authenticates within a round trip or two, so keeping it out would take a
    /// stream of new handshakes rather than a few slow ones.
    pub(super) fn admit(
        counts: &Arc<std::sync::Mutex<PendingCounts>>,
        limits: &AuthLimits,
        incoming: &quinn::Incoming,
    ) -> Admission {
        let source = auth_source(incoming.remote_address());
        let mut c = counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let from_source = c.by_source.get(&source).copied().unwrap_or(0);
        // Without a Retry, the source address may be forged: such a peer could otherwise
        // use up another address's share, or fill the slots without being reachable.
        if !incoming.remote_address_validated()
            && (from_source > 0 || c.entries.len() >= limits.max_pending / 2)
        {
            return Admission::Retry;
        }
        if from_source >= limits.max_pending_per_source {
            return Admission::Refuse;
        }
        while c.entries.len() >= limits.max_pending.max(1) {
            // The oldest of the sources holding the most, so that one source cannot push
            // out an honest client from another, and many sources holding one each are
            // evicted oldest first.
            let Some(&most) = c.by_source.values().max() else {
                break;
            };
            let Some(oldest) = c
                .entries
                .iter()
                .find_map(|(&id, e)| (c.by_source.get(&e.source) == Some(&most)).then_some(id))
            else {
                break;
            };
            c.remove(oldest);
        }
        let id = c.next_id;
        c.next_id += 1;
        let (evict, evicted) = tokio::sync::oneshot::channel();
        c.entries.insert(
            id,
            PendingEntry {
                source,
                _evict: evict,
            },
        );
        *c.by_source.entry(source).or_default() += 1;
        Admission::Admit(Self {
            counts: Arc::clone(counts),
            id,
            evicted: Some(evicted),
        })
    }

    /// Resolves when the connection is evicted to make room for a newer one.
    pub(super) fn evicted(&mut self) -> impl std::future::Future<Output = ()> + use<> {
        let rx = self.evicted.take();
        async move {
            match rx {
                Some(rx) => {
                    let _ = rx.await;
                }
                None => std::future::pending().await,
            }
        }
    }
}

impl Drop for PendingAuth {
    fn drop(&mut self) {
        self.counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unauthenticated_peers_are_counted_by_address_or_ipv6_64() {
        let src = |s: &str| auth_source(s.parse().unwrap());
        assert_eq!(src("192.0.2.1:1"), src("192.0.2.1:2"));
        assert_ne!(src("192.0.2.1:1"), src("192.0.2.2:1"));
        // Over a dual-stack socket an IPv4 peer arrives as an IPv4-mapped address.
        assert_eq!(src("[::ffff:192.0.2.1]:1"), src("192.0.2.1:1"));
        assert_eq!(src("[2001:db8:1:2::1]:1"), src("[2001:db8:1:2:ffff::9]:1"));
        assert_ne!(src("[2001:db8:1:2::1]:1"), src("[2001:db8:1:3::1]:1"));
    }
}
