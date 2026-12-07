//! Free ports for tests (test-only).
//!
//! A test that needs a port nothing listens on — to hand to a child process, or to check that nothing is there — must
//! not take it by binding 127.0.0.1:0 and dropping the listener: that port comes from the OS ephemeral range, which
//! every bind(:0) and outgoing connection on the machine draws from, so another test or process can hold it by the
//! time the test uses it (AC-ETDI-1.0.386 follow-up to .1657, 2026-11-28).
//!
//! Ports here come from 21000-28999: below every OS ephemeral range (macOS 49152, Linux 32768), so nothing gets them
//! by binding :0, and clear of the fixed ports tests and services use (8xxx, 9xxx, 18xxx-19xxx, 29xxx). One counter per
//! test process hands each port out once; it starts at an offset from the process id so two test runs at once (other
//! worktrees) start in different places; a port with a listener on 127.0.0.1 or ::1 is skipped.

use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

const FIRST: u32 = 21_000;
const COUNT: u32 = 8_000;

static NEXT: AtomicU32 = AtomicU32::new(u32::MAX);

fn listening(port: u16) -> bool {
    [SocketAddr::from((Ipv4Addr::LOCALHOST, port)), SocketAddr::from((Ipv6Addr::LOCALHOST, port))]
        .iter()
        .any(|addr| TcpStream::connect_timeout(addr, Duration::from_millis(50)).is_ok())
}

/// A port no other caller in this test process has been given, outside the OS ephemeral range, with no listener on
/// 127.0.0.1 or ::1 when handed out.
pub fn free_port() -> u16 {
    let _ = NEXT.compare_exchange(u32::MAX, (std::process::id() % 80) * 100, Ordering::SeqCst, Ordering::SeqCst);
    for _ in 0..COUNT {
        let port = (FIRST + NEXT.fetch_add(1, Ordering::SeqCst) % COUNT) as u16;
        if !listening(port) {
            return port;
        }
    }
    panic!("no free test port in {FIRST}-{}", FIRST + COUNT - 1);
}
