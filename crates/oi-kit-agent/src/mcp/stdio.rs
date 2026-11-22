// Modified by Jonathan Mohrbacher, 2026: a failed start kills the child's process group and stops waiting for stderr (see mcp_startup_timeout.rs).
use std::collections::HashMap;

use rmcp::transport::ConfigureCommandExt;
use tokio::process::Command;

use super::ExtensionHost;
use crate::extension::{ExtensionError, ExtensionResult, ProcessExit};
use crate::mcp::client::{ConnectContext, McpClient};
use crate::mcp::container::Container;
use crate::mcp::malware_check;
use crate::mcp::startup_timeout::{FailedStartKill, StartupStderr};
use crate::subprocess::spawn_long_lived_mcp_subprocess;

pub(super) async fn connect<C: super::ExtensionSpec>(
    host: &dyn ExtensionHost<C>,
    cmd: &str,
    args: &[String],
    envs: HashMap<String, String>,
    container: Option<&Container>,
    mut ctx: ConnectContext,
) -> ExtensionResult<McpClient> {
    malware_check::deny_if_malicious_cmd_args(cmd, args).await?;

    let mut command = match container {
        Some(container) => {
            ctx.docker_container = Some(container.id().to_string());
            tracing::info!(
                container = %container.id(),
                cmd = %cmd,
                "Starting stdio extension inside Docker container"
            );
            docker_exec(container, envs, cmd, args)
        }
        None => Command::new(host.resolve_command(cmd)).configure(|command| {
            command.args(args).envs(envs);
        }),
    };
    if let Some(path) = host.search_path() {
        command.env("PATH", path);
    }
    spawn(command, ctx).await
}

pub fn docker_exec(
    container: &Container,
    envs: HashMap<String, String>,
    program: &str,
    args: &[String],
) -> Command {
    Command::new("docker").configure(|command| {
        command.arg("exec").arg("-i");
        for (key, value) in envs {
            command.arg("-e").arg(format!("{}={}", key, value));
        }
        command.arg(container.id()).arg(program).args(args);
    })
}

pub async fn spawn(mut command: Command, ctx: ConnectContext) -> ExtensionResult<McpClient> {
    if ctx.working_dir.is_dir() {
        tracing::info!(
            "Setting MCP process working directory: {:?}",
            ctx.working_dir
        );
        command.current_dir(&ctx.working_dir);
    } else {
        tracing::warn!(
            "Working directory doesn't exist or isn't a directory: {:?}",
            ctx.working_dir
        );
    }

    let (transport, stderr) = spawn_long_lived_mcp_subprocess(command).await?;
    let failed_start_kill = FailedStartKill::new(transport.id());
    let stderr = stderr.ok_or_else(|| {
        ExtensionError::SetupError("failed to attach child process stderr".to_owned())
    })?;
    let stderr = StartupStderr::capture(stderr);

    match McpClient::connect(transport, ctx).await {
        Ok(client) => {
            failed_start_kill.disarm();
            Ok(client)
        }
        Err(error) => {
            drop(failed_start_kill);
            Err(ProcessExit::new(stderr.collect().await, error).into())
        }
    }
}

#[cfg(test)]
#[path = "stdio_startup_tests.rs"]
mod startup_tests;
