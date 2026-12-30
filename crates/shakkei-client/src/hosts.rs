//! Client settings, connection URIs and SSH bootstrapping.

use std::fs;
use std::net::{SocketAddr, ToSocketAddrs};
use std::path::PathBuf;
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use shakkei_proto::{config, PortRange};

/// Maximum render scale cap for remote HiDPI windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderScaleCap {
    #[default]
    Uncapped,
    Scale200,
    Scale150,
    Scale100,
}

impl RenderScaleCap {
    pub fn as_max_factor(self) -> Option<f64> {
        match self {
            Self::Uncapped => None,
            Self::Scale200 => Some(2.0),
            Self::Scale150 => Some(1.5),
            Self::Scale100 => Some(1.0),
        }
    }

    pub fn apply(self, raw_scale: f64) -> f64 {
        let s = if raw_scale.is_finite() && raw_scale >= 1.0 {
            raw_scale
        } else {
            1.0
        };
        match self.as_max_factor() {
            Some(cap) => s.min(cap).max(1.0),
            None => s.min(4.0),
        }
    }

    pub fn parse_cli(s: &str) -> Result<Self> {
        let norm = s.trim().to_ascii_lowercase();
        match norm.as_str() {
            "uncapped" | "none" | "auto" | "0" => Ok(Self::Uncapped),
            "2" | "2.0" | "2x" | "2.0x" | "200%" => Ok(Self::Scale200),
            "1.5" | "1.5x" | "150%" => Ok(Self::Scale150),
            "1" | "1.0" | "1x" | "1.0x" | "100%" => Ok(Self::Scale100),
            _ => bail!("invalid --max-scale '{s}': expected uncapped, 2.0, 1.5, or 1.0"),
        }
    }
}

fn default_max_video_quality() -> u8 {
    90
}

/// Convert a bandwidth limit in decimal MB/s (`0` = unlimited) to bytes per second.
pub fn mbs_to_bps(mbs: u32) -> u64 {
    u64::from(mbs).saturating_mul(1_000_000)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClientSettings {
    #[serde(default)]
    pub max_scale: RenderScaleCap,
    /// Have the server downscale frames that integer-scale apps render above a fractional
    /// display scale (e.g. 2x for a 120% display) before streaming them.
    #[serde(default = "default_true")]
    pub downscale_hidpi: bool,
    /// Upper bound for adaptive video DCT quality (`22..=95`).
    #[serde(default = "default_max_video_quality")]
    pub max_video_quality: u8,
    /// Streaming bandwidth limit in decimal MB/s (`0` = unlimited).
    #[serde(default)]
    pub streaming_limit_mbs: u32,
    /// Separate file-transfer bandwidth limit in decimal MB/s (`0` = unlimited).
    #[serde(default)]
    pub transfer_limit_mbs: u32,
}

impl Default for ClientSettings {
    fn default() -> Self {
        Self {
            max_scale: RenderScaleCap::default(),
            downscale_hidpi: true,
            max_video_quality: default_max_video_quality(),
            streaming_limit_mbs: 0,
            transfer_limit_mbs: 0,
        }
    }
}

impl ClientSettings {
    pub fn stream_limits(&self) -> shakkei_proto::StreamLimits {
        shakkei_proto::StreamLimits {
            max_video_quality: self.max_video_quality,
            streaming_bps: mbs_to_bps(self.streaming_limit_mbs),
            transfer_bps: mbs_to_bps(self.transfer_limit_mbs),
        }
        .sanitized()
    }
}

fn default_true() -> bool {
    true
}

pub fn settings_config_path() -> PathBuf {
    config::dir().map_or_else(
        || PathBuf::from("shakkei-settings.json"),
        |dir| dir.join("settings.json"),
    )
}

pub fn load_client_settings() -> ClientSettings {
    let path = settings_config_path();
    let Ok(data) = fs::read_to_string(path) else {
        return ClientSettings::default();
    };
    serde_json::from_str(&data).unwrap_or_default()
}

/// Extract the hostname portion of `user@host` (or `host`).
pub fn ssh_hostname(ssh_target: &str) -> &str {
    match ssh_target.rsplit_once('@') {
        Some((_, host)) => host,
        None => ssh_target,
    }
}

/// Start (or attach to) the user's server on `ssh_target` and return its connect URI. With
/// `ports`, the server must listen on one of them; otherwise it may use any free port.
pub fn ssh_bootstrap(
    ssh_target: &str,
    server_bin: Option<&str>,
    ports: Option<PortRange>,
) -> Result<String> {
    let host_part = ssh_hostname(ssh_target);
    let connect_host = if host_part == "localhost" || host_part == "127.0.0.1" {
        "127.0.0.1"
    } else {
        host_part
    };

    let bin = server_bin
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("shakkei-server");

    let listen = match ports {
        Some(ports) => format!("0.0.0.0:{ports}"),
        None => "0.0.0.0".to_string(),
    };
    // Bind the token to this process's TLS certificate. The fingerprint is not secret.
    let client_fp = &crate::quic::client_identity()?.fingerprint;
    let remote_cmd = build_attach_command(bin, &listen, connect_host, client_fp);

    let output = Command::new("ssh")
        .arg(ssh_target)
        .arg(remote_cmd)
        .output()
        .with_context(|| format!("failed to invoke ssh to {ssh_target}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "ssh attach to {ssh_target} failed ({}): {}",
            output.status,
            stderr.trim()
        );
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let uri = stdout
        .lines()
        .rev()
        .find(|line| line.trim().starts_with("shakkei://"))
        .map(|l| l.trim().to_string())
        .context("remote attach command did not output a shakkei:// URI")?;

    Ok(uri)
}

fn build_attach_command(bin: &str, listen: &str, connect_host: &str, client_fp: &str) -> String {
    format!(
        "{} attach --listen {} --host {} --client-fp {client_fp}",
        shell_escape(bin),
        shell_escape(listen),
        shell_escape(connect_host),
    )
}

/// Environment variable a connect URI can be passed in instead of `--uri`.
pub const URI_ENV: &str = "SHAKKEI_URI";
/// Environment variable the session token is passed in alongside `--server`/`--fingerprint`.
pub const TOKEN_ENV: &str = "SHAKKEI_TOKEN";

/// Read a secret from the environment and remove it, so processes this one starts (terminals,
/// `ssh`) don't inherit it. Unlike a process's arguments, its environment is readable only
/// by its own user. Call it before any threads start, since it changes the environment.
pub fn take_env_secret(key: &str) -> Option<String> {
    let value = std::env::var(key).ok();
    std::env::remove_var(key);
    value
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// The connect URI given by `--uri` or the environment.
///
/// A URI carries a session token, and any local user can read a process's arguments, so on
/// the command line only `--uri -` is accepted, which reads the URI from stdin.
pub fn resolve_uri(arg: Option<&str>, env_uri: Option<String>) -> Result<Option<String>> {
    match arg {
        Some("-") => {
            let mut line = String::new();
            std::io::stdin()
                .read_line(&mut line)
                .context("failed to read the connect URI from stdin")?;
            let uri = line.trim();
            if uri.is_empty() {
                bail!("no connect URI on stdin");
            }
            Ok(Some(uri.to_string()))
        }
        Some(_) => bail!(
            "refusing a connect URI on the command line, where other local users can read its \
             session token; pass `--uri -` and write the URI to stdin, or set {URI_ENV}"
        ),
        None => Ok(env_uri),
    }
}

/// Parse `shakkei://host:port?fp=...&token=...`, resolving hostnames if needed.
pub fn parse_uri(uri: &str) -> Result<(SocketAddr, String, String)> {
    let rest = uri
        .strip_prefix("shakkei://")
        .context("URI must start with shakkei://")?;
    let (addr_str, query) = rest
        .split_once('?')
        .context("URI must include ?fp=...&token=...")?;

    let addr: SocketAddr = if let Ok(sa) = addr_str.parse::<SocketAddr>() {
        sa
    } else {
        addr_str
            .to_socket_addrs()
            .with_context(|| format!("failed to resolve server address '{addr_str}'"))?
            .next()
            .with_context(|| format!("no addresses resolved for '{addr_str}'"))?
    };

    let mut fp = None;
    let mut token = None;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            match k {
                "fp" => fp = Some(v.to_string()),
                "token" => token = Some(v.to_string()),
                _ => {}
            }
        }
    }

    match (fp, token) {
        (Some(fp), Some(token)) => Ok((addr, fp, token)),
        _ => bail!("URI missing fp or token query parameter"),
    }
}

fn shell_escape(s: &str) -> String {
    if s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-' | ':' | '~'))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_settings_default_missing_keys() {
        // Settings saved before `downscale_hidpi` existed turn it on.
        let old: ClientSettings = serde_json::from_str(r#"{"max_scale":"scale150"}"#).unwrap();
        assert_eq!(old.max_scale, RenderScaleCap::Scale150);
        assert!(old.downscale_hidpi);
        let empty: ClientSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, ClientSettings::default());
        assert!(ClientSettings::default().downscale_hidpi);

        let off = ClientSettings {
            downscale_hidpi: false,
            ..ClientSettings::default()
        };
        let json = serde_json::to_string(&off).unwrap();
        assert_eq!(serde_json::from_str::<ClientSettings>(&json).unwrap(), off);
        assert_eq!(mbs_to_bps(0), 0);
        assert_eq!(mbs_to_bps(25), 25_000_000);
    }

    #[test]
    fn resolve_uri_refuses_a_uri_in_the_arguments() {
        let uri = "shakkei://127.0.0.1:7443?fp=ab&token=secret";
        let err = resolve_uri(Some(uri), None).unwrap_err().to_string();
        assert!(!err.contains("secret"), "error echoes the token: {err}");
        assert_eq!(
            resolve_uri(None, Some(uri.to_string())).unwrap().as_deref(),
            Some(uri)
        );
        assert_eq!(resolve_uri(None, None).unwrap(), None);
    }

    #[test]
    fn render_scale_cap_apply_and_cli_parsing() {
        assert_eq!(RenderScaleCap::Uncapped.apply(1.5), 1.5);
        assert_eq!(RenderScaleCap::Uncapped.apply(3.0), 3.0);
        assert_eq!(RenderScaleCap::Uncapped.apply(0.5), 1.0);
        assert_eq!(RenderScaleCap::Scale200.apply(2.5), 2.0);
        assert_eq!(RenderScaleCap::Scale200.apply(1.25), 1.25);
        assert_eq!(RenderScaleCap::Scale150.apply(2.0), 1.5);
        assert_eq!(RenderScaleCap::Scale100.apply(2.0), 1.0);

        assert_eq!(
            RenderScaleCap::parse_cli("uncapped").unwrap(),
            RenderScaleCap::Uncapped
        );
        assert_eq!(
            RenderScaleCap::parse_cli("2.0x").unwrap(),
            RenderScaleCap::Scale200
        );
        assert_eq!(
            RenderScaleCap::parse_cli("1.5").unwrap(),
            RenderScaleCap::Scale150
        );
        assert_eq!(
            RenderScaleCap::parse_cli("100%").unwrap(),
            RenderScaleCap::Scale100
        );
        assert!(RenderScaleCap::parse_cli("3.5").is_err());
    }

    #[test]
    fn attach_command_quotes_what_the_shell_would_read() {
        assert_eq!(
            build_attach_command("shakkei-server", "0.0.0.0:7443", "h", "ab"),
            "shakkei-server attach --listen 0.0.0.0:7443 --host h --client-fp ab"
        );
        assert!(build_attach_command("/a b/s", "0.0.0.0", "h", "ab").starts_with("'/a b/s' attach"));
    }
}
