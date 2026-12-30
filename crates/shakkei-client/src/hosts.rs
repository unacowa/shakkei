//! Connection URIs and SSH bootstrapping.

use std::net::{SocketAddr, ToSocketAddrs};
use std::process::Command;

use anyhow::{bail, Context, Result};
use shakkei_proto::config::RenderScaleCap;
use shakkei_proto::PortRange;

/// The value of `--max-scale`.
pub fn parse_max_scale(s: &str) -> Result<RenderScaleCap> {
    RenderScaleCap::from_name(s)
        .with_context(|| format!("invalid --max-scale '{s}': expected uncapped, 2.0, 1.5, or 1.0"))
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
    fn the_largest_scale_is_applied_and_read_from_the_arguments() {
        assert_eq!(RenderScaleCap::Uncapped.apply(1.5), 1.5);
        assert_eq!(RenderScaleCap::Uncapped.apply(3.0), 3.0);
        assert_eq!(RenderScaleCap::Uncapped.apply(0.5), 1.0);
        assert_eq!(RenderScaleCap::Scale200.apply(2.5), 2.0);
        assert_eq!(RenderScaleCap::Scale200.apply(1.25), 1.25);
        assert_eq!(RenderScaleCap::Scale150.apply(2.0), 1.5);
        assert_eq!(RenderScaleCap::Scale100.apply(2.0), 1.0);

        assert_eq!(
            parse_max_scale("uncapped").unwrap(),
            RenderScaleCap::Uncapped
        );
        assert_eq!(parse_max_scale("2.0x").unwrap(), RenderScaleCap::Scale200);
        assert_eq!(parse_max_scale("1.5").unwrap(), RenderScaleCap::Scale150);
        assert_eq!(parse_max_scale("100%").unwrap(), RenderScaleCap::Scale100);
        assert!(parse_max_scale("3.5").is_err());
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
