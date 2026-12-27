use std::{path::Path, process::Command};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const SERVER_CONFIG: &str = "config/server.json";
    println!("cargo:rerun-if-changed={SERVER_CONFIG}");

    let document: serde_json::Value = serde_json::from_slice(&std::fs::read(SERVER_CONFIG)?)?;
    let defaults = document
        .get("bundled_defaults")
        .filter(|value| value.is_object())
        .ok_or("config/server.json must contain a bundled_defaults object")?;
    let output = std::path::PathBuf::from(std::env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
    std::fs::write(
        output.join("bundled-server-defaults.json"),
        serde_json::to_vec(defaults)?,
    )?;
    if std::env::var_os("CARGO_FEATURE_MASTER").is_some() {
        build_dashboard(&output)?;
    }
    Ok(())
}

fn build_dashboard(output: &Path) -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-env-changed=RUNE_DASHBOARD_DIST");
    // Docker and cross-platform releases build the dashboard once on the host.
    let dist = if let Some(path) = std::env::var_os("RUNE_DASHBOARD_DIST") {
        println!("cargo:rerun-if-changed={}", Path::new(&path).display());
        std::fs::canonicalize(path)?
    } else {
        println!("cargo:rerun-if-changed=public/logo.svg");
        for input in [
            "package.json",
            "bun.lock",
            "index.html",
            "vite.config.ts",
            "tsconfig.json",
            "src",
        ] {
            println!("cargo:rerun-if-changed=dashboard/{input}");
        }
        let dist = output.join("dashboard");
        for args in [
            &["install", "--frozen-lockfile"][..],
            &[
                "run",
                "build",
                "--outDir",
                dist.to_str().ok_or("invalid dashboard output path")?,
            ],
        ] {
            let status = Command::new("bun")
                .current_dir("dashboard")
                .args(args)
                .status()
                .map_err(|e| {
                    format!("Master builds require Bun and Node.js. Cannot start bun: {e}")
                })?;
            if !status.success() {
                return Err(format!("Dashboard build failed: bun {}", args.join(" ")).into());
            }
        }
        dist
    };
    for asset in ["index.html", "activity.js", "activity.css"] {
        if !dist.join(asset).is_file() {
            return Err(format!("Missing dashboard asset: {}", dist.join(asset).display()).into());
        }
    }
    println!("cargo:rustc-env=RUNE_DASHBOARD_DIST={}", dist.display());
    Ok(())
}
