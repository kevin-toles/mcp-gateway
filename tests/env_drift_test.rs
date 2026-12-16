// ETDI-1.0.3143 (AC-ETDI-1.0.767): HWC must check a native service's environment
// against its declared requirements before it starts the service.
//
// Each native Python service's spawn line from config/services.toml runs here
// against a scratch POC_ROOT. Each service folder gets:
//   - a pyproject declaring one absent package and one out-of-range package;
//   - a scratch venv (python3 -m venv, which uses the bundled pip wheel and
//     fetches nothing), whose `uvicorn` is a fake that only writes a marker.
// No live venv, service folder, port or spawn log is touched:
//   - entries are renamed `scratch-<name>`, so logs go to /tmp/spawn-scratch-*.log;
//   - health_port is a free port, so the live service's port is never checked
//     or bound.
// Before the fix, the spawn line skips every check once .venv/bin/python
// exists, so the fake service starts.

use std::path::{Path, PathBuf};
use std::process::Command;

use serial_test::serial;
use shim_mcp_gateway::manifest::load_manifest;
use shim_mcp_gateway::platform_services::seed_platform_services;
use shim_mcp_gateway::registry::{ServiceRegistry, ServiceRuntime};
use shim_mcp_gateway::spawn::{spawn_service, SpawnError};

const ABSENT: &str = "hwc-scratch-absent-pkg";

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// The folder a spawn line `cd`s into, relative to ${POC_ROOT}.
fn service_dir(raw_spawn: &str) -> Option<String> {
    let rest = raw_spawn.strip_prefix("cd ${POC_ROOT}/")?;
    Some(rest.split(|c: char| c == ' ' || c == '&').next()?.to_string())
}

struct Scratch {
    root: tempfile::TempDir,
    venv: PathBuf,
}

/// Scratch POC_ROOT: `mcp-gateway/config/services.toml` is this checkout's manifest
/// (after `edit`), `mcp-gateway/scripts` links to this checkout's scripts, plus one real
/// scratch venv with a fake `uvicorn`.
fn scratch_root_with(edit: impl Fn(String) -> String) -> Scratch {
    let root = tempfile::tempdir().unwrap();
    let gw = root.path().join("mcp-gateway");
    std::fs::create_dir_all(gw.join("config")).unwrap();
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = std::fs::read_to_string(here.join("config/services.toml")).unwrap();
    std::fs::write(gw.join("config/services.toml"), edit(manifest)).unwrap();
    std::os::unix::fs::symlink(here.join("scripts"), gw.join("scripts")).unwrap();
    let venv = root.path().join("scratch-venv");
    let status = Command::new("python3").args(["-m", "venv"]).arg(&venv).status().unwrap();
    assert!(status.success(), "scratch venv creation failed");
    let fake = venv.join("bin/uvicorn");
    std::fs::write(&fake, "#!/bin/sh\necho started > \"$PWD/started\"\nexit 0\n").unwrap();
    std::fs::set_permissions(&fake, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    Scratch { root, venv }
}

fn scratch_root() -> Scratch {
    scratch_root_with(|m| m)
}

fn scratch_service(s: &Scratch, dir: &str, deps: &[&str]) -> PathBuf {
    let path = s.root.path().join(dir);
    std::fs::create_dir_all(&path).unwrap();
    let list = deps.iter().map(|d| format!("\"{}\"", d.replace('"', "\\\""))).collect::<Vec<_>>().join(", ");
    std::fs::write(
        path.join("pyproject.toml"),
        format!("[project]\nname = \"scratch-{dir}\"\nversion = \"0\"\ndependencies = [{list}]\n"),
    )
    .unwrap();
    std::os::unix::fs::symlink(&s.venv, path.join(".venv")).unwrap();
    path
}

/// Native services whose spawn line runs a project venv.
fn venv_services() -> Vec<(String, String)> {
    load_manifest()
        .services
        .iter()
        .filter(|(_, svc)| svc.is_native() && svc.spawn.contains(".venv/bin/"))
        .map(|(name, svc)| (name.clone(), service_dir(&svc.spawn).expect("spawn starts with cd ${POC_ROOT}/<dir>")))
        .collect()
}

async fn spawn_scratch(registry: &ServiceRegistry, name: &str) -> Result<u32, SpawnError> {
    let mut entry = registry.get(name).expect("seeded");
    assert!(matches!(entry.runtime, ServiceRuntime::Native { .. }));
    entry.name = format!("scratch-{name}");
    entry.health_port = free_port();
    let _ = std::fs::remove_file(shim_mcp_gateway::spawn::spawn_log_path(&entry.name));
    spawn_service(&entry, "hybrid").await
}

fn seeded(s: &Scratch) -> ServiceRegistry {
    std::env::set_var("POC_ROOT", s.root.path());
    // Before the fix a missing venv runs `pip install -e .`: keep pip off the network.
    std::env::set_var("PIP_NO_INDEX", "1");
    std::env::set_var("PIP_INDEX_URL", "http://127.0.0.1:1/simple");
    std::env::set_var("PIP_CONFIG_FILE", "/dev/null");
    let registry = ServiceRegistry::new();
    seed_platform_services(&registry);
    registry
}

#[tokio::test]
#[serial]
async fn test_spawn_refuses_a_venv_missing_a_declared_package_and_names_it() {
    let s = scratch_root();
    let services = venv_services();
    assert_eq!(services.len(), 4, "native venv services: {services:?}");
    let dirs: Vec<(String, PathBuf)> = services
        .iter()
        .map(|(name, dir)| (name.clone(), scratch_service(&s, dir, &[ABSENT, "pip>=1"])))
        .collect();
    let registry = seeded(&s);

    for (name, dir) in &dirs {
        let started = std::time::Instant::now();
        let err = spawn_scratch(&registry, name).await.expect_err("drifted venv must not start");
        assert!(started.elapsed() < std::time::Duration::from_secs(10), "{name}: took {:?}", started.elapsed());
        match err {
            SpawnError::ExitedEarly { code, log_tail } => {
                assert_eq!(code, Some(78), "{name}: refusal exits EX_CONFIG; log:\n{log_tail}");
                assert!(log_tail.contains(ABSENT), "{name}: must name the missing package; log:\n{log_tail}");
            }
            other => panic!("{name}: expected a refusal, got {other:?}"),
        }
        assert!(!dir.join("started").exists(), "{name}: the service started despite the drift");
    }
}

#[tokio::test]
#[serial]
async fn test_spawn_refuses_an_out_of_range_package_and_names_it_with_its_version() {
    let s = scratch_root();
    let services = venv_services();
    let (name, dir) = &services[0];
    let dir = scratch_service(&s, dir, &["pip<1"]);
    let registry = seeded(&s);

    let err = spawn_scratch(&registry, name).await.expect_err("out-of-range venv must not start");
    match err {
        SpawnError::ExitedEarly { code, log_tail } => {
            assert_eq!(code, Some(78), "{name}: log:\n{log_tail}");
            assert!(log_tail.contains("pip") && log_tail.contains("<1"), "{name}: must name pip and its range; log:\n{log_tail}");
        }
        other => panic!("{name}: expected a refusal, got {other:?}"),
    }
    assert!(!dir.join("started").exists(), "{name}: the service started despite the drift");
}

#[tokio::test]
#[serial]
async fn test_spawn_starts_a_venv_that_satisfies_its_declared_requirements() {
    let s = scratch_root();
    let services = venv_services();
    let (name, dir) = &services[0];
    // A marker that does not apply here is not a requirement of this environment.
    let dir = scratch_service(&s, dir, &["pip>=1", "hwc-scratch-absent-pkg; sys_platform == \"win32\""]);
    let registry = seeded(&s);

    // The fake uvicorn exits 0 after writing its marker: reaching it is the pass.
    let _ = spawn_scratch(&registry, name).await;
    assert!(dir.join("started").exists(), "{name}: a satisfied venv must start; log:\n{}",
        std::fs::read_to_string(shim_mcp_gateway::spawn::spawn_log_path(&format!("scratch-{name}"))).unwrap_or_default());
}

#[tokio::test]
#[serial]
async fn test_spawn_refuses_a_missing_venv_without_creating_or_installing() {
    let s = scratch_root();
    let services = venv_services();
    let (name, dir) = &services[0];
    let dir = scratch_service(&s, dir, &["pip>=1"]);
    std::fs::remove_file(dir.join(".venv")).unwrap();
    let registry = seeded(&s);

    let err = spawn_scratch(&registry, name).await.expect_err("a missing venv must not start");
    match err {
        SpawnError::ExitedEarly { code, log_tail } => {
            assert_eq!(code, Some(78), "{name}: log:\n{log_tail}");
            assert!(log_tail.contains(".venv"), "{name}: must say the venv is missing; log:\n{log_tail}");
        }
        other => panic!("{name}: expected a refusal, got {other:?}"),
    }
    assert!(!Path::new(&dir.join(".venv")).exists(), "{name}: spawn created a venv without the user's yes");
}

#[tokio::test]
#[serial]
async fn test_env_drift_flag_reports_the_drift_and_lets_the_service_start() {
    // v0.909 ruling (1): a service whose manifest entry says env_drift = "flag" starts despite drift,
    // with the drift named in its spawn log (the landing's fallback while a live drift awaits its fix).
    let s = scratch_root_with(|m| m.replacen("[services.ai-agents]\n", "[services.ai-agents]\nenv_drift = \"flag\"\n", 1));
    let dir = scratch_service(&s, "ai-agents", &[ABSENT, "pip>=1"]);
    let registry = seeded(&s);

    let _ = spawn_scratch(&registry, "ai-agents").await;
    let log = std::fs::read_to_string(shim_mcp_gateway::spawn::spawn_log_path("scratch-ai-agents")).unwrap_or_default();
    assert!(dir.join("started").exists(), "flagged drift must not stop the service; log:\n{log}");
    assert!(log.contains(ABSENT), "flag mode must still name the drifted package; log:\n{log}");
}
