use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// Activation tier per HYBRID §4.6.1 4-tier model
#[derive(Debug, Clone, PartialEq)]
pub enum ActivationTier {
    Boot,  // First-start; single-use; scan → Warm when found running
    Cold,  // Idle past the Warm timeout; Native services are stopped (started on demand)
    Warm,  // Running but idle; demoted to Cold after the Warm timeout unless min_tier = Warm
    Hot,   // Running and in use
}

impl ActivationTier {
    pub fn is_active(&self) -> bool {
        matches!(self, ActivationTier::Hot)
    }

    pub fn can_auto_start(&self) -> bool {
        matches!(self, ActivationTier::Warm)
    }
}

/// How the service is deployed in the current mode
#[derive(Debug, Clone, PartialEq)]
pub enum ServiceRuntime {
    Docker {
        container_name: String,
        compose_file: PathBuf,
    },
    Native {
        spawn_cmd: String,
        pid_file: Option<PathBuf>,
    },
    Auto, // Detected from DEPLOYMENT_MODE at runtime
}

#[derive(Debug, Clone)]
pub enum HealthState {
    Healthy,
    Degraded { reason: String },
    Unreachable,
}

/// Failure threshold at which the registry demotes a service tier.
/// Hot → Warm at 5 consecutive failures per HYBRID §4.5 TODO annotation.
pub const FAILURE_DEMOTION_THRESHOLD: u32 = 5;

/// D-7: Circuit breaker opens after this many consecutive failures.
pub const CIRCUIT_OPEN_THRESHOLD: u32 = 10;

/// D-7: Seconds to wait in open state before allowing a half-open probe.
pub const CIRCUIT_HALF_OPEN_INTERVAL_SECS: u64 = 300;

#[derive(Debug, Clone)]
pub struct ServiceEntry {
    pub name: String,
    pub port: u16,
    pub health_port: u16, // 0 means use port
    pub tier: ActivationTier,
    pub runtime: ServiceRuntime,
    pub health_path: String,
    pub last_health: Option<HealthState>,
    pub failure_count: u32,
    /// Idle timeout config per HYBRID §4.6.3 transition rules
    pub hot_idle_timeout_secs: u64,  // default: 1800 (30min)
    pub warm_idle_timeout_secs: u64, // default: 600  (10min)
    pub last_request: Option<Instant>,
    /// Timestamps of recent requests for COLD→WARM auto-promotion (RS-4).
    /// Pruned to retain only entries within COLD_PROMOTION_WINDOW_SECS.
    pub request_timestamps: VecDeque<Instant>,
    /// D-7: When the circuit breaker opened (None = closed).
    pub circuit_open_since: Option<Instant>,
    /// D-7: Last time a half-open probe was attempted.
    pub last_half_open_probe: Option<Instant>,
    /// D-8: When consecutive failures started (None = no active failure streak).
    pub first_failure_at: Option<Instant>,
    /// D-3: Readiness endpoint path (None = use health_path for readiness too).
    pub ready_path: Option<String>,
    /// D-5: Total health checks performed against this service.
    pub health_checks_total: u64,
    /// D-5: Health checks that returned healthy.
    pub health_checks_passed: u64,
    /// Reducer: human-readable record of the last tier transition,
    /// e.g. "Boot→Cold (scan-found-ready)". None = no transition yet.
    pub last_transition_reason: Option<String>,
    /// Reducer: when the last tier transition happened.
    pub last_transition_at: Option<Instant>,
    /// Idle-demotion floor (manifest `min_tier`). `Warm` = "Hot→Warm only": the
    /// service idles to Warm but is never demoted to Cold (or stopped).
    /// `Cold` = no floor.
    pub min_tier: ActivationTier,
    /// DEV-MCP-023: how long an open inbound connection may block idle
    /// demotion before it is treated as stuck (manifest `max_request_secs`).
    pub max_request_secs: u64,
    /// DEV-MCP-023: when a monitor pass first saw an open inbound connection
    /// (None = none seen, or reset by a pass that saw none / by real activity).
    pub in_flight_since: Option<Instant>,
    /// DEV-MCP-023: how long an open inbound connection defers a health-failure
    /// stop or eviction (manifest `health_kill_grace_secs`; independent of
    /// `max_request_secs`).
    pub health_kill_grace_secs: u64,
    /// DEV-MCP-023: when a failing health pass first saw an open inbound
    /// connection (None = reset by a healthy pass or one with no open connection).
    pub health_grace_since: Option<Instant>,
    /// ETDI BEH-12.06 step 2: the service reports its own inbound requests (`/activity/{svc}?source=self`, the
    /// platform-lifecycle-client activity middleware), so the idle monitor does not apply the lsof open-connection
    /// rule to it. Cleared when the service goes Cold (stopped): a new process earns it with its first report.
    pub self_reports: bool,
    /// ETDI BEH-12.06 step 3: path of a llama-server-style Prometheus endpoint whose work counters the idle monitor
    /// reads as activity (manifest `activity_metrics_path`); None = not read.
    pub activity_metrics_path: Option<String>,
    /// The work counter seen on the previous read (None = no read yet; cleared when the service goes Cold).
    pub metrics_work_seen: Option<f64>,
    /// ETDI-1.0.3269/.3270 (AC-ETDI-1.0.486): when the shim spawned the service for a request and it has not yet
    /// answered its readiness check (None = not warming up).
    pub warming_since: Option<Instant>,
}

impl ServiceEntry {
    /// Returns the number of seconds since the last request, or `None` if
    /// no request has ever been recorded.
    pub fn last_request_elapsed_secs(&self) -> Option<f64> {
        self.last_request.map(|t| t.elapsed().as_secs_f64())
    }

    /// The single tier-mutation primitive. Every tier change — reducer
    /// events and the inline health-demotion path — goes through here so
    /// the transition record is never skipped.
    fn transition(&mut self, to: ActivationTier, reason: &str) {
        let from = std::mem::replace(&mut self.tier, to.clone());
        self.last_transition_reason = Some(format!("{:?}→{:?} ({})", from, to, reason));
        self.last_transition_at = Some(Instant::now());
        if self.tier == ActivationTier::Cold {
            self.self_reports = false;
            self.metrics_work_seen = None;
            self.warming_since = None;
        }
    }
}

/// Lifecycle events that can change a service's tier. The transition table
/// in [`ServiceRegistry::apply_event`] is the SOLE decision point for tier
/// changes — the five lifecycle code paths (startup scan, boot-cold monitor,
/// idle monitor, health monitor, activity endpoint) emit events instead of
/// writing tiers directly, which eliminates racing read-decide-write cycles
/// across independent writers (assessment finding #4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TierEvent {
    /// startup_scan / boot_to_cold found the service already healthy.
    ScanFoundReady,
    /// A request or activity report arrived (POST /activity/{service}).
    Activity,
    /// spawn_service_and_promote completed a successful spawn.
    SpawnSucceeded,
    /// Consecutive health failures crossed the demotion threshold.
    HealthDegraded,
    /// The idle monitor's timeout for the current tier elapsed.
    IdleTimeout,
    /// A Native service failed its health checks past the threshold; it is stopped and left Cold for the next
    /// real request, whether or not it was in use (request-driven lifecycle, ETDI-1.0.4317: never respawned).
    HealthFailedStopped,
    /// A startup-test probe started the service, verified it, and stopped it.
    ProbeStopped,
}

impl TierEvent {
    pub fn reason(&self) -> &'static str {
        match self {
            TierEvent::ScanFoundReady => "scan-found-ready",
            TierEvent::Activity => "request-activity",
            TierEvent::SpawnSucceeded => "spawn-succeeded",
            TierEvent::HealthDegraded => "health-degraded",
            TierEvent::IdleTimeout => "idle-timeout",
            TierEvent::HealthFailedStopped => "health-failed-stopped",
            TierEvent::ProbeStopped => "probe-stopped",
        }
    }
}

/// Thread-safe in-memory registry for all platform service entries.
/// Single source of truth for service lifecycle state in the shim.
pub struct ServiceRegistry {
    entries: Arc<RwLock<HashMap<String, ServiceEntry>>>,
}

impl ServiceRegistry {
    pub fn new() -> Self {
        ServiceRegistry {
            entries: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn register(&self, entry: ServiceEntry) {
        let mut entries = self.entries.write().unwrap();
        entries.insert(entry.name.clone(), entry);
    }

    pub fn get(&self, name: &str) -> Option<ServiceEntry> {
        self.entries.read().unwrap().get(name).cloned()
    }

    /// Single reducer for lifecycle tier transitions. Takes an event,
    /// computes the next tier from the transition table, and applies it
    /// atomically under the write lock (no read-decide-write races).
    ///
    /// Returns `Some((from, to))` when a transition happened, `None` when
    /// the event is a no-op for the current tier (or the service is unknown).
    ///
    /// Transition table (preserves the previously-scattered semantics):
    ///   Boot/Cold + ScanFoundReady   → Warm  (running, idle clock started — GAP-MCP-004;
    ///                                        Cold = a restored tier that is actually running)
    ///   Boot/Cold/Warm + Activity    → Hot
    ///   any-non-Hot + SpawnSucceeded → Hot
    ///   Hot  + HealthDegraded        → Warm
    ///   Hot  + IdleTimeout           → Warm
    ///   Warm + IdleTimeout           → Cold  (unless min_tier = Warm)
    ///   Hot/Warm + HealthFailedStopped → Cold (failed health; stopped, never respawned)
    ///   everything else              → no-op
    pub fn apply_event(
        &self,
        name: &str,
        event: TierEvent,
    ) -> Option<(ActivationTier, ActivationTier)> {
        use ActivationTier::*;
        let mut entries = self.entries.write().unwrap();
        let entry = entries.get_mut(name)?;
        let from = entry.tier.clone();
        let to = match (&from, event) {
            (Boot | Cold, TierEvent::ScanFoundReady) => Warm,
            (Boot | Cold | Warm, TierEvent::Activity) => Hot,
            (Boot | Cold | Warm, TierEvent::SpawnSucceeded) => Hot,
            (Hot, TierEvent::HealthDegraded) => Warm,
            (Hot, TierEvent::IdleTimeout) => Warm,
            (Warm, TierEvent::IdleTimeout) if entry.min_tier != Warm => Cold,
            (Hot | Warm, TierEvent::HealthFailedStopped) => Cold,
            (Hot | Warm, TierEvent::ProbeStopped) => Cold,
            _ => return None,
        };
        entry.transition(to.clone(), event.reason());
        tracing::info!(
            service = %name,
            from_tier = ?from,
            to_tier = ?to,
            reason = event.reason(),
            "tier transition"
        );
        Some((from, to))
    }

    /// Direct tier write for STATE RESTORE ONLY (persistence load, session
    /// cascade). Lifecycle transitions must go through [`Self::apply_event`].
    pub fn update_tier(&self, name: &str, tier: ActivationTier) {
        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            entry.tier = tier;
        }
    }

    /// Record a request timestamp for the given service.
    /// Updates `last_request` and appends `Instant::now()` to `request_timestamps`,
    /// pruning entries older than `COLD_PROMOTION_WINDOW_SECS` (600s).
    pub fn record_request(&self, name: &str) {
        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            let now = Instant::now();
            entry.last_request = Some(now);
            // Real activity restarts the open-request clock (DEV-MCP-023).
            entry.in_flight_since = None;
            let window = Duration::from_secs(super::lifecycle::COLD_PROMOTION_WINDOW_SECS);
            entry.request_timestamps.push_back(now);
            // Prune expired entries older than the promotion window
            while let Some(front) = entry.request_timestamps.front() {
                if now.duration_since(*front) > window {
                    entry.request_timestamps.pop_front();
                } else {
                    break;
                }
            }
        }
    }

    /// ETDI-1.0.3270: the shim is spawning the service for a request; it warms up until its readiness check passes.
    pub fn mark_warming(&self, name: &str) {
        if let Some(entry) = self.entries.write().unwrap().get_mut(name) {
            entry.warming_since = Some(Instant::now());
        }
    }

    /// ETDI-1.0.3270: the warm-up is over (ready, the spawn failed outright, or its window ran out).
    pub fn clear_warming(&self, name: &str) {
        if let Some(entry) = self.entries.write().unwrap().get_mut(name) {
            entry.warming_since = None;
        }
    }

    /// A self-report (ETDI BEH-12.06): activity as [`Self::record_request`], and the service is marked as one that
    /// reports its own requests.
    pub fn record_self_report(&self, name: &str) {
        self.record_request(name);
        if let Some(entry) = self.entries.write().unwrap().get_mut(name) {
            entry.self_reports = true;
        }
    }

    /// A read of the service's work counter (ETDI BEH-12.06 step 3). Work grown since the previous read is activity;
    /// the first read, or a smaller value (the process restarted), is only a baseline. A service read this way is a
    /// self-reporter: its counter, not an open connection, says whether it is working. Returns whether it was activity.
    pub fn note_metrics_work(&self, name: &str, work: f64) -> bool {
        let grew = {
            let mut entries = self.entries.write().unwrap();
            let Some(entry) = entries.get_mut(name) else { return false };
            entry.self_reports = true;
            entry.metrics_work_seen.replace(work).is_some_and(|previous| work > previous)
        };
        if grew {
            self.record_request(name);
        }
        grew
    }

    /// Record that a monitor pass saw an open inbound connection on `name`.
    /// Keeps the first time it was seen; returns that time (None = unknown service).
    pub fn mark_in_flight(&self, name: &str) -> Option<Instant> {
        let mut entries = self.entries.write().unwrap();
        let entry = entries.get_mut(name)?;
        Some(*entry.in_flight_since.get_or_insert_with(Instant::now))
    }

    /// Forget the open request on `name`; returns whether one was recorded.
    pub fn clear_in_flight(&self, name: &str) -> bool {
        let mut entries = self.entries.write().unwrap();
        entries
            .get_mut(name)
            .and_then(|entry| entry.in_flight_since.take())
            .is_some()
    }

    /// Record that a failing health pass saw an open inbound connection on
    /// `name`. Keeps the first time; returns it (None = unknown service).
    pub fn mark_health_grace(&self, name: &str) -> Option<Instant> {
        let mut entries = self.entries.write().unwrap();
        let entry = entries.get_mut(name)?;
        Some(*entry.health_grace_since.get_or_insert_with(Instant::now))
    }

    /// End the health grace on `name`; returns whether one was running.
    pub fn clear_health_grace(&self, name: &str) -> bool {
        let mut entries = self.entries.write().unwrap();
        entries
            .get_mut(name)
            .and_then(|entry| entry.health_grace_since.take())
            .is_some()
    }

    /// Requests recorded for `name` at or after `since`.
    pub fn requests_since(&self, name: &str, since: Instant) -> usize {
        self.entries
            .read()
            .unwrap()
            .get(name)
            .map_or(0, |e| e.request_timestamps.iter().filter(|&&t| t >= since).count())
    }

    /// Count request timestamps within the given sliding window.
    pub fn recent_request_count(&self, name: &str, window: Duration) -> usize {
        let entries = self.entries.read().unwrap();
        if let Some(entry) = entries.get(name) {
            let now = Instant::now();
            entry
                .request_timestamps
                .iter()
                .filter(|&&ts| now.duration_since(ts) <= window)
                .count()
        } else {
            0
        }
    }

    pub fn update_health(&self, name: &str, state: HealthState) {
        self.update_health_holding(name, state, false);
    }

    /// [`Self::update_health`], where `request_held` = a failing pass saw a request open within the health grace
    /// (ETDI-1.0.3259, AC-ETDI-1.0.486): the failure is counted, but the Hot→Warm threshold demotion is skipped, so
    /// the service keeps its tier between activity reports.
    pub fn update_health_holding(&self, name: &str, state: HealthState, request_held: bool) {
        // Record last_request when healthy so idle timers measure from
        // the most recent health-check success, not from registration.
        if matches!(state, HealthState::Healthy) {
            self.record_request(name);
        }

        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            // Reset failure count on healthy; apply threshold demotion on failure
            match &state {
                HealthState::Healthy => {
                    entry.failure_count = 0;
                    entry.circuit_open_since = None;
                    entry.last_half_open_probe = None;
                    entry.first_failure_at = None;
                }
                _ => {
                    if entry.first_failure_at.is_none() {
                        entry.first_failure_at = Some(Instant::now());
                    }
                    entry.failure_count += 1;
                    if entry.failure_count >= FAILURE_DEMOTION_THRESHOLD
                        && entry.tier == ActivationTier::Hot
                        && !request_held
                    {
                        // Same table row as apply_event(HealthDegraded);
                        // applied inline because we already hold the lock.
                        entry.transition(
                            ActivationTier::Warm,
                            TierEvent::HealthDegraded.reason(),
                        );
                    }
                    if entry.failure_count >= CIRCUIT_OPEN_THRESHOLD
                        && entry.circuit_open_since.is_none()
                    {
                        entry.circuit_open_since = Some(Instant::now());
                    }
                }
            }
            entry.last_health = Some(state);
        }
    }

    pub fn open_circuit(&self, name: &str) {
        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            entry.circuit_open_since = Some(Instant::now());
        }
    }

    pub fn close_circuit(&self, name: &str) {
        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            entry.circuit_open_since = None;
            entry.last_half_open_probe = None;
            entry.failure_count = 0;
        }
    }

    pub fn try_half_open_probe(&self, name: &str) -> bool {
        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            let now = Instant::now();
            if let Some(opened) = entry.circuit_open_since {
                if now.duration_since(opened).as_secs() < CIRCUIT_HALF_OPEN_INTERVAL_SECS {
                    return false;
                }
                if let Some(last_probe) = entry.last_half_open_probe {
                    if now.duration_since(last_probe).as_secs() < CIRCUIT_HALF_OPEN_INTERVAL_SECS {
                        return false;
                    }
                }
                entry.last_half_open_probe = Some(now);
                return true;
            }
        }
        false
    }

    /// ETDI-1.0.4133: a healthy pass on a service with no failure streak records `last_health = Healthy` and
    /// nothing else. Unlike [`Self::update_health`] it does not call `record_request` (a health check is not
    /// activity, so it must not hold a service Hot) and has no failure state to reset.
    pub fn note_healthy_pass(&self, name: &str) {
        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            entry.last_health = Some(HealthState::Healthy);
        }
    }

    pub fn increment_health_check(&self, name: &str, passed: bool) {
        let mut entries = self.entries.write().unwrap();
        if let Some(entry) = entries.get_mut(name) {
            entry.health_checks_total += 1;
            if passed {
                entry.health_checks_passed += 1;
            }
        }
    }

    pub fn all(&self) -> Vec<ServiceEntry> {
        self.entries.read().unwrap().values().cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.entries.read().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.read().unwrap().is_empty()
    }
}

impl Default for ServiceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entry(name: &str, port: u16, tier: ActivationTier) -> ServiceEntry {
        ServiceEntry {
            name: name.to_string(),
            port,
            health_port: 0,
            tier,
            runtime: ServiceRuntime::Auto,
            health_path: "/health".to_string(),
            last_health: None,
            failure_count: 0,
            hot_idle_timeout_secs: 1800,
            warm_idle_timeout_secs: 600,
            last_request: None,
            request_timestamps: VecDeque::new(),
            circuit_open_since: None,
            last_half_open_probe: None,
            first_failure_at: None,
            ready_path: None,
            health_checks_total: 0,
            health_checks_passed: 0,
            last_transition_reason: None,
            last_transition_at: None,
            min_tier: ActivationTier::Cold,
            max_request_secs: crate::lifecycle::DEFAULT_MAX_REQUEST_SECS,
            in_flight_since: None,
            health_kill_grace_secs: crate::lifecycle::DEFAULT_HEALTH_KILL_GRACE_SECS,
            health_grace_since: None,
            self_reports: false,
            activity_metrics_path: None,
            metrics_work_seen: None,
            warming_since: None,
        }
    }

    #[test]
    fn test_register_service() {
        let registry = ServiceRegistry::new();
        let entry = make_entry("llm-gateway", 8080, ActivationTier::Hot);
        registry.register(entry.clone());
        let got = registry.get("llm-gateway");
        assert!(got.is_some());
        assert_eq!(got.unwrap().port, 8080);
    }

    // DEV-MCP-023 — design: `in_flight_since` "resets on the first pass that
    // sees none"; real activity also restarts it, so an old connection seen
    // before a later reported request is never mistaken for one long request.
    #[test]
    fn test_in_flight_since_marks_once_and_clears() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Hot));
        let first = registry.mark_in_flight("svc").expect("registered");
        let again = registry.mark_in_flight("svc").expect("registered");
        assert_eq!(first, again, "marking keeps the first time an open request was seen");
        assert!(registry.clear_in_flight("svc"), "clear reports it was set");
        assert!(!registry.clear_in_flight("svc"), "second clear: nothing was set");
        assert!(registry.get("svc").unwrap().in_flight_since.is_none());
    }

    // ETDI BEH-12.06 step 2: a `source=self` report marks the service as a self-reporter and is activity; a stopped
    // (Cold) service loses the mark, so a new process earns it again with its own first report.
    #[test]
    fn test_a_self_report_marks_the_service_and_cold_clears_the_mark() {
        let registry = ServiceRegistry::new();
        let mut entry = make_entry("svc", 9000, ActivationTier::Hot);
        entry.last_request = None;
        registry.register(entry);
        registry.record_request("svc");
        assert!(!registry.get("svc").unwrap().self_reports, "a plain /activity report is not a self-report");
        registry.record_self_report("svc");
        let svc = registry.get("svc").unwrap();
        assert!(svc.self_reports && svc.last_request.is_some());
        registry.apply_event("svc", TierEvent::IdleTimeout);           // Hot → Warm
        assert!(registry.get("svc").unwrap().self_reports);
        registry.apply_event("svc", TierEvent::IdleTimeout);           // Warm → Cold (stopped)
        assert!(!registry.get("svc").unwrap().self_reports);
    }

    #[test]
    fn test_record_request_clears_in_flight_since() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Hot));
        registry.mark_in_flight("svc");
        registry.record_request("svc");
        assert!(registry.get("svc").unwrap().in_flight_since.is_none());
    }

    // DEV-MCP-023: the health grace timer keeps its first-seen time, clears on
    // request, and is separate from the idle monitor's in_flight_since.
    #[test]
    fn test_health_grace_marks_once_and_clears_independently() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Hot));
        let first = registry.mark_health_grace("svc").expect("registered");
        assert_eq!(registry.mark_health_grace("svc"), Some(first));
        assert!(registry.get("svc").unwrap().in_flight_since.is_none(), "separate from in_flight_since");
        assert!(registry.clear_health_grace("svc"));
        assert!(!registry.clear_health_grace("svc"));
        assert!(registry.get("svc").unwrap().health_grace_since.is_none());
    }

    #[test]
    fn test_get_missing() {
        let registry = ServiceRegistry::new();
        assert!(registry.get("nonexistent").is_none());
    }

    #[test]
    fn test_update_tier() {
        let registry = ServiceRegistry::new();
        let entry = make_entry("test-svc", 9000, ActivationTier::Cold);
        registry.register(entry);
        registry.update_tier("test-svc", ActivationTier::Hot);
        let got = registry.get("test-svc").unwrap();
        assert_eq!(got.tier, ActivationTier::Hot);
    }

    #[test]
    fn test_update_health() {
        let registry = ServiceRegistry::new();
        let entry = make_entry("test-svc", 9000, ActivationTier::Hot);
        registry.register(entry);
        registry.update_health("test-svc", HealthState::Degraded {
            reason: "timeout".into(),
        });
        let got = registry.get("test-svc").unwrap();
        match got.last_health.unwrap() {
            HealthState::Degraded { reason } => assert_eq!(reason, "timeout"),
            _ => panic!("expected Degraded"),
        }
    }

    #[test]
    fn test_increment_failure_count() {
        let registry = ServiceRegistry::new();
        let mut entry = make_entry("test-svc", 9000, ActivationTier::Hot);
        entry.failure_count = 0;
        registry.register(entry);

        // Each non-Healthy update increments failure_count
        registry.update_health("test-svc", HealthState::Unreachable);
        registry.update_health("test-svc", HealthState::Unreachable);
        let got = registry.get("test-svc").unwrap();
        assert_eq!(got.failure_count, 2);
    }

    #[test]
    fn test_reset_failures_on_healthy() {
        let registry = ServiceRegistry::new();
        let mut entry = make_entry("test-svc", 9000, ActivationTier::Hot);
        entry.failure_count = 3;
        registry.register(entry);

        registry.update_health("test-svc", HealthState::Healthy);
        let got = registry.get("test-svc").unwrap();
        assert_eq!(got.failure_count, 0);
    }

    #[test]
    fn test_failure_threshold_demotes() {
        let registry = ServiceRegistry::new();
        let mut entry = make_entry("test-svc", 9000, ActivationTier::Hot);
        entry.failure_count = 0;
        registry.register(entry);

        // 5 failures triggers demotion Hot → Warm
        for _ in 0..5 {
            registry.update_health("test-svc", HealthState::Unreachable);
        }
        let got = registry.get("test-svc").unwrap();
        assert_eq!(got.tier, ActivationTier::Warm);
        assert_eq!(got.failure_count, 5);
    }

    #[test]
    fn test_all_services() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc-a", 8001, ActivationTier::Hot));
        registry.register(make_entry("svc-b", 8002, ActivationTier::Warm));
        registry.register(make_entry("svc-c", 8003, ActivationTier::Cold));
        assert_eq!(registry.all().len(), 3);
    }

    #[test]
    fn test_concurrent_access() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("shared", 9000, ActivationTier::Hot));

        let mut handles = vec![];
        for i in 0..10 {
            let reg_ref = &registry as *const ServiceRegistry;
            unsafe {
                let reg = &*reg_ref;
                handles.push(std::thread::spawn(move || {
                    if i % 2 == 0 {
                        reg.update_health("shared", HealthState::Unreachable);
                    } else {
                        let _ = reg.get("shared");
                    }
                }));
            }
        }
        for h in handles {
            h.join().unwrap();
        }
        // No crash = no data race
        let final_count = registry.get("shared").unwrap().failure_count;
        assert!(final_count <= 10);
    }

    // ── Tier-transition reducer (single writer, finding #4) ──────────────

    #[test]
    fn reducer_scan_promotes_boot_to_warm_only() {
        // GAP-MCP-004: a service found running at boot is Warm (running, idle clock
        // started) so it idles to Cold and is stopped unless used — never a running
        // "Cold" that the idle monitor skips forever.
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Boot));
        assert_eq!(
            registry.apply_event("svc", TierEvent::ScanFoundReady),
            Some((ActivationTier::Boot, ActivationTier::Warm))
        );
        // Second scan is a no-op — service is no longer Boot.
        assert_eq!(registry.apply_event("svc", TierEvent::ScanFoundReady), None);
        assert_eq!(registry.get("svc").unwrap().tier, ActivationTier::Warm);
    }

    #[test]
    fn reducer_scan_found_running_cold_becomes_warm() {
        // A restored Cold entry whose service is actually running.
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Cold));
        assert_eq!(
            registry.apply_event("svc", TierEvent::ScanFoundReady),
            Some((ActivationTier::Cold, ActivationTier::Warm))
        );
    }

    #[test]
    fn reducer_idle_timeout_stops_at_min_tier_floor() {
        let registry = ServiceRegistry::new();
        let mut entry = make_entry("svc", 9000, ActivationTier::Hot);
        entry.min_tier = ActivationTier::Warm;
        registry.register(entry);
        assert_eq!(
            registry.apply_event("svc", TierEvent::IdleTimeout),
            Some((ActivationTier::Hot, ActivationTier::Warm))
        );
        // Hot→Warm only: Warm is the floor.
        assert_eq!(registry.apply_event("svc", TierEvent::IdleTimeout), None);
        assert_eq!(registry.get("svc").unwrap().tier, ActivationTier::Warm);
    }

    #[test]
    fn reducer_activity_promotes_non_hot_to_hot() {
        let registry = ServiceRegistry::new();
        for (name, tier) in [
            ("b", ActivationTier::Boot),
            ("c", ActivationTier::Cold),
            ("w", ActivationTier::Warm),
        ] {
            registry.register(make_entry(name, 9000, tier.clone()));
            let result = registry.apply_event(name, TierEvent::Activity);
            assert_eq!(result, Some((tier, ActivationTier::Hot)));
        }
        // Already Hot → no-op.
        assert_eq!(registry.apply_event("b", TierEvent::Activity), None);
    }

    #[test]
    fn reducer_health_degraded_demotes_hot_only() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("hot", 9000, ActivationTier::Hot));
        registry.register(make_entry("cold", 9001, ActivationTier::Cold));
        assert_eq!(
            registry.apply_event("hot", TierEvent::HealthDegraded),
            Some((ActivationTier::Hot, ActivationTier::Warm))
        );
        // Cold service can't be demoted by health failures.
        assert_eq!(registry.apply_event("cold", TierEvent::HealthDegraded), None);
    }

    #[test]
    fn reducer_idle_timeout_steps_hot_warm_cold() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Hot));
        assert_eq!(
            registry.apply_event("svc", TierEvent::IdleTimeout),
            Some((ActivationTier::Hot, ActivationTier::Warm))
        );
        assert_eq!(
            registry.apply_event("svc", TierEvent::IdleTimeout),
            Some((ActivationTier::Warm, ActivationTier::Cold))
        );
        // Cold is terminal for idle timeouts.
        assert_eq!(registry.apply_event("svc", TierEvent::IdleTimeout), None);
    }

    #[test]
    fn reducer_records_transition_reason_and_time() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Boot));
        registry.apply_event("svc", TierEvent::ScanFoundReady);
        let entry = registry.get("svc").unwrap();
        assert_eq!(
            entry.last_transition_reason.as_deref(),
            Some("Boot→Warm (scan-found-ready)")
        );
        assert!(entry.last_transition_at.is_some());
    }

    #[test]
    fn reducer_unknown_service_is_noop() {
        let registry = ServiceRegistry::new();
        assert_eq!(registry.apply_event("ghost", TierEvent::Activity), None);
    }

    #[test]
    fn inline_health_demotion_records_reason() {
        let registry = ServiceRegistry::new();
        registry.register(make_entry("svc", 9000, ActivationTier::Hot));
        for _ in 0..FAILURE_DEMOTION_THRESHOLD {
            registry.update_health("svc", HealthState::Unreachable);
        }
        let entry = registry.get("svc").unwrap();
        assert_eq!(entry.tier, ActivationTier::Warm);
        assert_eq!(
            entry.last_transition_reason.as_deref(),
            Some("Hot→Warm (health-degraded)")
        );
    }
}
