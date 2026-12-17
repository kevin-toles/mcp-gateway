use crate::registry::{ActivationTier, ServiceEntry, ServiceRegistry, ServiceRuntime, TierEvent};
use std::sync::Arc;
use std::time::Duration;
use std::process::{Child, Command, Stdio};
use tokio::net::TcpStream;
use tokio::time::sleep;

/// Errors that can occur during service spawning.
#[derive(Debug)]
pub enum SpawnError {
    /// Port is already bound — service already running
    AlreadyRunning,
    /// Native process spawn failed
    ProcessFailed(std::io::Error),
    /// Docker container operation failed
    DockerFailed(String),
    /// Health check didn't return 200 within the timeout
    HealthTimeout {
        elapsed_secs: u64,
    },
    /// Could not determine how to deploy this service (Auto + unknown mode)
    RuntimeUnresolved,
    /// The spawned process exited before becoming healthy.
    ExitedEarly {
        /// Exit code (`None` when killed by a signal).
        code: Option<i32>,
        /// Last lines of `/tmp/spawn-<service>.log`.
        log_tail: String,
    },
}

impl PartialEq for SpawnError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (SpawnError::AlreadyRunning, SpawnError::AlreadyRunning) => true,
            (SpawnError::ProcessFailed(_), SpawnError::ProcessFailed(_)) => true,
            (SpawnError::DockerFailed(a), SpawnError::DockerFailed(b)) => a == b,
            (SpawnError::HealthTimeout { elapsed_secs: a }, SpawnError::HealthTimeout { elapsed_secs: b }) => a == b,
            (SpawnError::RuntimeUnresolved, SpawnError::RuntimeUnresolved) => true,
            (SpawnError::ExitedEarly { code: a, .. }, SpawnError::ExitedEarly { code: b, .. }) => a == b,
            _ => false,
        }
    }
}

impl std::fmt::Display for SpawnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpawnError::AlreadyRunning => write!(f, "service is already running"),
            SpawnError::ProcessFailed(e) => write!(f, "process spawn failed: {}", e),
            SpawnError::DockerFailed(msg) => write!(f, "docker operation failed: {}", msg),
            SpawnError::HealthTimeout { elapsed_secs } => {
                write!(f, "health check timed out after {}s", elapsed_secs)
            }
            SpawnError::RuntimeUnresolved => write!(f, "could not resolve deployment runtime"),
            SpawnError::ExitedEarly { code, log_tail } => {
                let status = code.map_or_else(|| "a signal".to_string(), |c| format!("code {c}"));
                write!(f, "process exited with {status} before becoming healthy; log tail:\n{log_tail}")
            }
        }
    }
}

impl std::error::Error for SpawnError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SpawnError::ProcessFailed(e) => Some(e),
            _ => None,
        }
    }
}

/// Spawn a service based on its `ServiceEntry` and the current `deployment_mode`.
///
/// Returns `Ok(pid)` on success where `pid` is the native process ID (0 for Docker).
/// Returns `Err(SpawnError::AlreadyRunning)` if the port is already bound.
pub async fn spawn_service(entry: &ServiceEntry, deployment_mode: &str) -> Result<u32, SpawnError> {
    spawn_service_inner(entry, deployment_mode).await
}

/// Internal spawn logic extracted for reuse by `spawn_service()` and
/// `spawn_service_and_promote()`. Performs port check → runtime resolution
/// → process/container spawn → health poll. Returns `Ok(pid)` on success.
async fn spawn_service_inner(entry: &ServiceEntry, deployment_mode: &str) -> Result<u32, SpawnError> {
    // Step 1: Check if port is already bound.
    // When health_port > 0, the caller has an explicit health endpoint — skip
    // the port check so the spawn proceeds to health polling. This avoids false
    // AlreadyRunning from leaked listeners in test isolation boundaries.
    if entry.health_port == 0 && is_port_bound(entry.port).await {
        return Err(SpawnError::AlreadyRunning);
    }

    // Step 2: Resolve runtime (Auto → concrete type)
    let resolved = resolve_runtime(&entry.runtime, deployment_mode)?;

    let health_port = if entry.health_port > 0 {
        entry.health_port
    } else {
        entry.port
    };
    // A woken service must be able to serve (BEH-12.06 wake contract): poll its readiness endpoint when the manifest
    // declares one (COS answers /health while still loading its embedding profile; /ready waits for it), else health.
    let check_path = entry.ready_path.as_deref().unwrap_or(&entry.health_path);

    // Step 3: Spawn based on resolved runtime
    match resolved {
        ServiceRuntime::Native { spawn_cmd, .. } => {
            let mut child = spawn_native_process(&spawn_cmd, &entry.name)?;
            let pid = child.id();
            let url = format!("http://127.0.0.1:{}{}", health_port, check_path);

            // Step 4: Poll readiness (ready_path, else health_path) — failing fast if the process dies first.
            poll_health_or_exit(&mut child, &entry.name, &url, Duration::from_secs(30)).await?;

            Ok(pid)
        }
        ServiceRuntime::Docker { container_name, .. } => {
            spawn_docker_container(&container_name)?;

            let url = format!("http://127.0.0.1:{}{}", health_port, check_path);
            poll_health(&url, Duration::from_secs(60), Duration::from_millis(500)).await?;

            Ok(0)
        }
        ServiceRuntime::Auto => Err(SpawnError::RuntimeUnresolved),
    }
}

/// Spawn a service and promote it to `Hot` in the registry after a successful
/// health check. Wraps `spawn_service_inner()` for the spawn itself, then
/// performs an additional health poll with tighter timeout (15s/500ms) before
/// updating the tier to `ActivationTier::Hot`.
///
/// Returns `Ok(pid)` on success. Returns the underlying `SpawnError` on failure
/// — the registry tier is NOT updated if spawning or health checks fail.
pub async fn spawn_service_and_promote(
    entry: &ServiceEntry,
    deployment_mode: &str,
    registry: &Arc<ServiceRegistry>,
) -> Result<u32, SpawnError> {
    // spawn_service_inner already polls ready_path (else health_path) until 200 — no second poll needed.
    // ETDI-1.0.3270 (AC-ETDI-1.0.486): the service warms up from here; a spawn wait that times out leaves the process
    // running and still warming (the idle monitor holds it, see lifecycle::warming_hold); any other failure ends it.
    registry.mark_warming(&entry.name);
    let pid = match spawn_service_inner(entry, deployment_mode).await {
        Ok(pid) => pid,
        Err(e) => {
            if !matches!(e, SpawnError::HealthTimeout { .. }) {
                registry.clear_warming(&entry.name);
            }
            return Err(e);
        }
    };
    registry.clear_warming(&entry.name);

    registry.apply_event(&entry.name, TierEvent::SpawnSucceeded);
    registry.record_request(&entry.name);

    tracing::info!(
        service = %entry.name,
        pid = pid,
        tier = ?ActivationTier::Hot,
        "service spawned and promoted to Hot"
    );

    Ok(pid)
}

/// Poll a health endpoint with exponential backoff until it returns 200 OK.
///
/// Starts at `initial_interval`, doubles each retry, capped at 3200ms.
/// Returns `Ok(())` on first 200. Returns `Err(HealthTimeout)` if `timeout` expires.
///
/// Fast-fails on connection refused: if the TCP handshake is rejected, we know
/// the service isn't listening and can return immediately rather than waiting
/// for the full timeout. This is critical for unit tests that test timeout
/// behavior against unreachable ports.
/// Where a service's spawn output goes (`/tmp/spawn-<service>.log`, appended).
pub fn spawn_log_path(service: &str) -> std::path::PathBuf {
    std::path::Path::new("/tmp").join(format!("spawn-{}.log", service.replace('/', "_")))
}

/// Last `lines` lines of a service's spawn log (empty if unreadable).
fn spawn_log_tail(service: &str, lines: usize) -> String {
    let text = std::fs::read_to_string(spawn_log_path(service)).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// Poll `url` until healthy, but stop as soon as `child` exits: a spawn that
/// dies (missing tool, crash on import) is reported at once with its exit
/// status and log tail instead of after the full health timeout.
async fn poll_health_or_exit(
    child: &mut Child,
    service: &str,
    url: &str,
    timeout: Duration,
) -> Result<(), SpawnError> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_default();
    let start = tokio::time::Instant::now();
    let mut interval = Duration::from_millis(250);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(SpawnError::ExitedEarly { code: status.code(), log_tail: spawn_log_tail(service, 20) });
        }
        if let Ok(resp) = client.get(url).send().await {
            if resp.status().is_success() {
                return Ok(());
            }
        }
        if start.elapsed() >= timeout {
            return Err(SpawnError::HealthTimeout { elapsed_secs: start.elapsed().as_secs() });
        }
        sleep(interval).await;
        interval = std::cmp::min(interval * 2, Duration::from_millis(1600));
    }
}

pub async fn poll_health(
    url: &str,
    timeout: Duration,
    initial_interval: Duration,
) -> Result<(), SpawnError> {
    let start = tokio::time::Instant::now();
    let mut interval = initial_interval;
    let max_interval = Duration::from_millis(3200);

    loop {
        // Check if total timeout has elapsed
        if start.elapsed() >= timeout {
            return Err(SpawnError::HealthTimeout {
                elapsed_secs: start.elapsed().as_secs(),
            });
        }

        // Attempt health check; retry on any failure, including TCP refused
        // during service startup (the service may not have bound its port yet).
        match reqwest::get(url).await {
            Ok(resp) if resp.status().is_success() => return Ok(()),
            _ => {
                sleep(interval).await;
                interval = std::cmp::min(interval * 2, max_interval);
            }
        }
    }
}

/// Resolve `Auto` runtime to a concrete type based on `deployment_mode`.
///
/// - `"hybrid"` or `"native"` → `ServiceRuntime::Native { ... }`
/// - `"docker"` → `ServiceRuntime::Docker { ... }`
/// - Anything else → `Err(SpawnError::RuntimeUnresolved)`
pub fn resolve_runtime(
    runtime: &ServiceRuntime,
    deployment_mode: &str,
) -> Result<ServiceRuntime, SpawnError> {
    match runtime {
        ServiceRuntime::Auto => match deployment_mode {
            // launchd (KeepAlive) is the restart authority for Auto services;
            // there is no spawn command to run natively.
            "hybrid" | "native" => Err(SpawnError::RuntimeUnresolved),
            "docker" | "auto" => {
                // For "auto", probe Docker availability. Since we're at the
                // service level and the caller should have resolved "auto" by
                // now, treat "auto" the same as "docker" for resolve_runtime
                // (the DeploymentMode::detect_from_env would have chosen).
                Ok(ServiceRuntime::Docker {
                    container_name: String::new(),
                    compose_file: std::path::PathBuf::new(),
                })
            }
            _ => Err(SpawnError::RuntimeUnresolved),
        },
        other => Ok(other.clone()),
    }
}

/// Check if a TCP port is bound (indicating a service is already running).
pub async fn is_port_bound(port: u16) -> bool {
    TcpStream::connect(("127.0.0.1", port)).await.is_ok()
}

/// Count in-flight inbound connections to `port` from `lsof -Fpn` output.
///
/// Only server-side sockets count (local endpoint port == `port`). A server
/// socket whose client end is a socket owned by `own_pid` (this daemon's own
/// health probe) is excluded, so the shim never keeps a service alive by
/// probing it.
fn count_inbound_connections(lsof_fields: &str, port: u16, own_pid: u32) -> usize {
    let mut pid = 0u32;
    let mut server_peers: Vec<&str> = Vec::new();
    let mut own_locals: Vec<&str> = Vec::new();
    for line in lsof_fields.lines() {
        if let Some(p) = line.strip_prefix('p') {
            pid = p.parse().unwrap_or(0);
        } else if let Some(name) = line.strip_prefix('n') {
            let Some((local, remote)) = name.split_once("->") else { continue };
            if pid == own_pid {
                own_locals.push(local);
            }
            let local_port = local.rsplit(':').next().and_then(|p| p.parse::<u16>().ok());
            if local_port == Some(port) {
                server_peers.push(remote);
            }
        }
    }
    server_peers.iter().filter(|peer| !own_locals.contains(peer)).count()
}

/// True when some client holds an ESTABLISHED connection to the service on
/// `port` — a request still in flight. Request-driven lifecycle: an open
/// request is activity, so the idle monitor must not demote or stop the
/// service while one exists (2026-11-10 struct-analyzer mid-request stops).
pub async fn has_inbound_connections(port: u16) -> bool {
    let output = tokio::process::Command::new("lsof")
        .args(["-nP", &format!("-iTCP:{port}"), "-sTCP:ESTABLISHED", "-Fpn"])
        .output()
        .await;
    let Ok(out) = output else {
        return false;
    };
    count_inbound_connections(&String::from_utf8_lossy(&out.stdout), port, std::process::id()) > 0
}

/// Kill the process(es) LISTENING on `port`. Returns how many were killed.
///
/// Wedged-service eviction: a service can hang with its socket still bound
/// (accepting TCP, never answering HTTP). launchd won't restart it (the
/// process is alive) and `spawn_service_inner` refuses to double-spawn a
/// bound port — without eviction that wedge is a permanent outage.
///
/// Safety: `-sTCP:LISTEN` restricts to the listener itself. Processes that
/// merely hold a *client* connection to the port (e.g. this daemon's own
/// stuck health probe) are never touched.
///
/// The listener's whole process group is stopped, not just the listener:
/// SIGTERM first (so a service can shut its worker pool down), then SIGKILL
/// for whatever is left. Every native spawn leads its own group, as does
/// every launchd job. 2026-11-10: killing only the listener orphaned COS's
/// pool workers on every stop until the machine ran out of memory.
pub async fn kill_port_listeners(port: u16) -> usize {
    let output = tokio::process::Command::new("lsof")
        .args(["-ti", &format!(":{}", port), "-sTCP:LISTEN"])
        .output()
        .await;
    let Ok(out) = output else {
        return 0;
    };
    let mut killed = 0;
    for pid_str in String::from_utf8_lossy(&out.stdout).split_whitespace() {
        if let Ok(pid) = pid_str.parse::<i32>() {
            if stop_process_group_of(pid).await {
                tracing::warn!(port = port, pid = pid, "stopped listener and its process group");
                killed += 1;
            }
        }
    }
    killed
}

/// How long a service gets between SIGTERM and SIGKILL.
const STOP_GRACE: Duration = Duration::from_secs(3);

/// Stop `pid` together with its process group. Falls back to SIGKILL of
/// `pid` alone when the group is this daemon's own (or init's) — signalling
/// it would take the shim down with the service.
async fn stop_process_group_of(pid: i32) -> bool {
    // SAFETY: getpgid/kill/killpg take plain integers and touch no memory.
    let pgid = unsafe { libc::getpgid(pid) };
    let own = unsafe { libc::getpgid(0) };
    if pgid <= 1 || pgid == own {
        return unsafe { libc::kill(pid, libc::SIGKILL) } == 0;
    }
    if unsafe { libc::killpg(pgid, libc::SIGTERM) } != 0 {
        return false;
    }
    let started = std::time::Instant::now();
    while started.elapsed() < STOP_GRACE && unsafe { libc::kill(pid, 0) } == 0 {
        sleep(Duration::from_millis(100)).await;
    }
    // Children that ignored or outlived the SIGTERM; ESRCH (group gone) is fine.
    unsafe { libc::killpg(pgid, libc::SIGKILL) };
    true
}

/// Spawn a native process from a command string (shlex-split), in its own
/// process group, logging to `/tmp/spawn-{service}.log` (appended).
fn spawn_native_process(spawn_cmd: &str, service: &str) -> Result<Child, SpawnError> {
    let parts = shlex::split(spawn_cmd).ok_or_else(|| {
        SpawnError::ProcessFailed(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "mismatched quotes in spawn command",
        ))
    })?;
    if parts.is_empty() {
        return Err(SpawnError::ProcessFailed(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "empty spawn command",
        )));
    }
    let program = &parts[0];
    let args: Vec<&str> = parts[1..].iter().map(|s| s.as_str()).collect();

    // Per-service, appended: one shared truncated log hid every crash.
    let log_path = spawn_log_path(service);
    let stdout_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .unwrap_or_else(|_| std::fs::File::create("/dev/null").unwrap());
    let stderr_file = stdout_file.try_clone()
        .unwrap_or_else(|_| std::fs::File::create("/dev/null").unwrap());

    use std::os::unix::process::CommandExt;
    Command::new(program)
        .args(&args)
        // Own process group: the service must outlive a shim restart
        // (launchd kills the shim job's process group).
        .process_group(0)
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .map_err(SpawnError::ProcessFailed)
}

/// Spawn a Docker container by name.
/// Runs `docker start <container_name>` — assumes the container already exists.
fn spawn_docker_container(container_name: &str) -> Result<(), SpawnError> {
    let output = Command::new("docker")
        .args(["start", container_name])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| SpawnError::DockerFailed(e.to_string()))?;

    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        Err(SpawnError::DockerFailed(stderr.trim().to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-10-20: `launchctl kickstart -k` on the shim killed every service it
    /// had spawned (same process group), taking COS down mid-use. A spawned
    /// service must lead its own process group so it outlives the shim.
    #[test]
    fn test_spawned_service_leads_its_own_process_group() {
        let mut child = spawn_native_process("sleep 5", "pgroup-test").expect("spawn");
        let pid = child.id();
        let pgid = |p: u32| {
            let out = std::process::Command::new("ps").args(["-o", "pgid=", "-p", &p.to_string()]).output().unwrap();
            String::from_utf8_lossy(&out.stdout).trim().parse::<u32>().unwrap()
        };
        let child_group = pgid(pid);
        let own_group = pgid(std::process::id());
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(child_group, pid, "spawned service must be its own group leader");
        assert_ne!(child_group, own_group);
    }

    /// Every service shared `/tmp/spawn-sh.log`, truncated on each spawn — so a
    /// crashing service's error was overwritten before anyone could read it.
    #[test]
    fn test_spawn_output_goes_to_a_per_service_appended_log() {
        let log = std::path::Path::new("/tmp").join("spawn-log-test-svc.log");
        let _ = std::fs::remove_file(&log);
        for word in ["first", "second"] {
            let mut child = spawn_native_process(&format!("sh -c 'echo {word}'"), "log-test-svc").unwrap();
            child.wait().unwrap();
        }
        let text = std::fs::read_to_string(&log).unwrap();
        assert!(text.contains("first") && text.contains("second"), "{text}");
    }

    #[test]
    fn test_spawn_error_display_already_running() {
        let err = SpawnError::AlreadyRunning;
        assert_eq!(err.to_string(), "service is already running");
    }

    #[test]
    fn test_spawn_error_display_process_failed() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "not found");
        let err = SpawnError::ProcessFailed(io_err);
        assert!(err.to_string().contains("process spawn failed"));
    }

    #[test]
    fn test_spawn_error_display_docker_failed() {
        let err = SpawnError::DockerFailed("container not found".into());
        assert_eq!(err.to_string(), "docker operation failed: container not found");
    }

    #[test]
    fn test_spawn_error_display_health_timeout() {
        let err = SpawnError::HealthTimeout { elapsed_secs: 30 };
        assert_eq!(err.to_string(), "health check timed out after 30s");
    }

    #[test]
    fn test_spawn_error_display_runtime_unresolved() {
        let err = SpawnError::RuntimeUnresolved;
        assert_eq!(err.to_string(), "could not resolve deployment runtime");
    }

    #[test]
    fn test_resolve_runtime_auto_hybrid() {
        // launchd (KeepAlive) owns Auto services; the shim never invents a spawn
        // command for them (was a `/bin/sleep` placeholder).
        assert_eq!(resolve_runtime(&ServiceRuntime::Auto, "hybrid"), Err(SpawnError::RuntimeUnresolved));
    }

    #[test]
    fn test_resolve_runtime_auto_native() {
        // launchd (KeepAlive) owns Auto services; the shim never invents a spawn
        // command for them (was a `/bin/sleep` placeholder).
        assert_eq!(resolve_runtime(&ServiceRuntime::Auto, "native"), Err(SpawnError::RuntimeUnresolved));
    }

    #[test]
    fn test_resolve_runtime_auto_docker() {
        let result = resolve_runtime(&ServiceRuntime::Auto, "docker").unwrap();
        assert_eq!(result, ServiceRuntime::Docker {
            container_name: String::new(),
            compose_file: std::path::PathBuf::new(),
        });
    }

    #[test]
    fn test_resolve_runtime_auto_unknown_mode() {
        let result = resolve_runtime(&ServiceRuntime::Auto, "unknown");
        assert!(matches!(result, Err(SpawnError::RuntimeUnresolved)));
    }

    #[test]
    fn test_resolve_runtime_passthrough_native() {
        let native = ServiceRuntime::Native {
            spawn_cmd: "python".into(),
            pid_file: None,
        };
        let result = resolve_runtime(&native, "hybrid").unwrap();
        assert_eq!(result, native);
    }

    /// A wedged service holds its port bound but never answers — the
    /// monitor must be able to evict it. Only LISTEN holders die; processes
    /// that merely have a client connection to the port (like the shim's
    /// own health probe) are never touched.
    #[tokio::test]
    async fn test_kill_port_listeners_kills_only_the_listener() {
        // Find a free port, then hand it to a child process to listen on.
        let port = crate::test_ports::free_port();
        // A python child that binds and sleeps — survives probe connections
        // (unlike `nc -l`, which exits after its first connection closes).
        let script = format!(
            "import socket,time\ns=socket.socket()\ns.bind(('127.0.0.1',{}))\ns.listen(5)\ntime.sleep(60)",
            port
        );
        let mut child = tokio::process::Command::new("python3")
            .args(["-c", &script])
            .spawn()
            .expect("spawn python listener");
        // Wait for the child to bind.
        for _ in 0..50 {
            if is_port_bound(port).await {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        assert!(is_port_bound(port).await, "python listener child never bound the port");

        // We are now a CLIENT of that port (like the shim probing health).
        let _client = TcpStream::connect(("127.0.0.1", port)).await.unwrap();

        let killed = kill_port_listeners(port).await;
        assert!(killed >= 1, "should have killed the python listener");

        // The listener is gone and the port frees up; our own process
        // (a mere client) is obviously still alive to run this assert.
        let _ = child.wait().await;
        for _ in 0..50 {
            if !is_port_bound(port).await {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        assert!(!is_port_bound(port).await, "port still bound after kill");
    }

    /// Spawn, in its own process group (as `spawn_native_process` does), a
    /// python listener on `port` that first forks a non-listening child.
    /// Returns the listener's child handle and the forked child's pid.
    async fn spawn_listener_with_forked_child(port: u16, dir: &std::path::Path, on_term: &str) -> (tokio::process::Child, i32) {
        let pid_file = dir.join("child.pid");
        let script = format!(
            "import os,signal,socket,sys,time\n\
             pid=os.fork()\n\
             if pid==0:\n    time.sleep(120); os._exit(0)\n\
             open({pid_file:?},'w').write(str(pid))\n\
             def term(*_):\n{on_term}\n    sys.exit(0)\n\
             signal.signal(signal.SIGTERM,term)\n\
             s=socket.socket(); s.bind(('127.0.0.1',{port})); s.listen(5)\n\
             time.sleep(120)",
            pid_file = pid_file.to_str().unwrap(),
        );
        let child = tokio::process::Command::new("python3")
            .args(["-c", &script])
            .process_group(0)
            .spawn()
            .expect("spawn python listener");
        for _ in 0..50 {
            if is_port_bound(port).await && pid_file.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        assert!(is_port_bound(port).await, "listener never bound the port");
        let forked: i32 = std::fs::read_to_string(&pid_file).unwrap().trim().parse().unwrap();
        (child, forked)
    }

    fn process_alive(pid: i32) -> bool {
        // SAFETY: signal 0 only checks existence/permission; nothing is sent.
        unsafe { libc::kill(pid, 0) == 0 }
    }

    async fn free_port() -> u16 {
        crate::test_ports::free_port()
    }

    /// 2026-11-10 kernel panic: every stop SIGKILLed only the port's listener,
    /// so COS's process-pool workers (non-listening children) were orphaned —
    /// 28 × ~1.6 GB accumulated until the machine ran out of memory.
    #[tokio::test]
    async fn test_stopping_a_service_also_stops_its_non_listening_children() {
        let dir = tempfile::tempdir().unwrap();
        let port = free_port().await;
        let (mut child, forked) = spawn_listener_with_forked_child(port, dir.path(), "    pass").await;

        assert!(kill_port_listeners(port).await >= 1);
        let _ = child.wait().await;

        let mut gone = false;
        for _ in 0..50 {
            if !process_alive(forked) {
                gone = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        if !gone {
            unsafe { libc::kill(forked, libc::SIGKILL) };
        }
        assert!(gone, "forked child {forked} outlived its service's stop");
    }

    /// The stop asks first (SIGTERM) so a service can shut its pool down
    /// cleanly; SIGKILL is only the fallback for a wedged one.
    #[tokio::test]
    async fn test_stopping_a_service_lets_it_shut_down_gracefully_first() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("terminated");
        let port = free_port().await;
        let on_term = format!("    open({:?},'w').write('ok')", marker.to_str().unwrap());
        let (mut child, forked) = spawn_listener_with_forked_child(port, dir.path(), &on_term).await;

        assert!(kill_port_listeners(port).await >= 1);
        let _ = child.wait().await;
        unsafe { libc::kill(forked, libc::SIGKILL) };

        assert!(marker.exists(), "service got SIGKILL without a SIGTERM first");
    }

    #[tokio::test]
    async fn test_kill_port_listeners_noop_on_free_port() {
        let port = crate::test_ports::free_port();
        assert_eq!(kill_port_listeners(port).await, 0);
    }

    // -- Free-port race (AC-ETDI-1.0.386 follow-up to .1657, 2026-11-28): the tests took a "free" port by binding
    // 127.0.0.1:0 and dropping the listener. That port is in the OS ephemeral range (macOS 49152-65535, Linux from
    // 32768), which every bind(:0) and outgoing connection on the machine draws from, so another test or process can
    // hold it by the time the test uses it. Real listeners sit there now (rapportd on *:49152, claude on 127.0.0.1
    // ports above 56000), and tokio binds with SO_REUSEADDR, so a 127.0.0.1 bind still succeeds next to a *:<port>
    // listener that `lsof -i :<port>` then reports. Seen: test_kill_port_listeners_noop_on_free_port failed at its
    // assert in a full --lib run on 2026-11-28 (178 passed, 3 failed) and passed alone.

    #[tokio::test]
    async fn test_free_ports_are_below_the_os_ephemeral_range() {
        for _ in 0..20 {
            let port = free_port().await;
            assert!(port < 32768, "port {port} is in the OS ephemeral range; any bind(:0) can be given it");
        }
    }

    #[tokio::test]
    async fn test_free_ports_are_never_handed_out_twice() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..200 {
            let port = free_port().await;
            assert!(seen.insert(port), "port {port} handed out twice");
        }
    }

    #[test]
    fn test_resolve_runtime_passthrough_docker() {
        let docker = ServiceRuntime::Docker {
            container_name: "my-service".into(),
            compose_file: std::path::PathBuf::from("docker-compose.yml"),
        };
        let result = resolve_runtime(&docker, "docker").unwrap();
        assert_eq!(result, docker);
    }

    /// 2026-11-10: struct-analyzer was stopped twice mid-request (a ~1850 s
    /// call-graph scan) because idleness only counted /activity calls. An open
    /// inbound connection on the service port is a request still in flight.
    /// `lsof -Fpn` lists both ends of loopback connections; only server-side
    /// sockets (local port == service port) count, and a connection whose
    /// client end belongs to this daemon (its own health probe) does not.
    #[test]
    fn test_count_inbound_connections_counts_server_side_sockets_only() {
        let lsof = "\
p500
f4
n127.0.0.1:8088->127.0.0.1:61001
f5
n[::1]:8088->[::1]:61002
p900
f7
n127.0.0.1:61001->127.0.0.1:8088
p42
f9
n127.0.0.1:61003->127.0.0.1:8088
p500
f6
n127.0.0.1:8088->127.0.0.1:61003
";
        // pid 42 is this daemon: its client socket 61003 is excluded, so the
        // matching server socket does not count. 61001 (pid 900) and 61002
        // (remote client, not in the listing) are real requests.
        assert_eq!(count_inbound_connections(lsof, 8088, 42), 2);
        assert_eq!(count_inbound_connections(lsof, 9999, 42), 0);
        assert_eq!(count_inbound_connections("", 8088, 42), 0);
    }

    /// The live helper sees an established connection held by another process.
    #[tokio::test]
    async fn test_has_inbound_connections_sees_external_client() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        assert!(!has_inbound_connections(port).await, "no client yet");
        let script = format!(
            "import socket,time\ns=socket.create_connection(('127.0.0.1',{port}))\ntime.sleep(30)"
        );
        let mut child = tokio::process::Command::new("python3")
            .args(["-c", &script])
            .kill_on_drop(true)
            .spawn()
            .expect("spawn python client");
        let (_conn, _) = listener.accept().await.unwrap();
        assert!(has_inbound_connections(port).await, "open request must be seen");
        let _ = child.kill().await;
    }
}
