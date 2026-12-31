fn main() -> Result<(), Box<dyn std::error::Error>> {
    const SERVER_CONFIG: &str = "../../config/server.json";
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
    Ok(())
}
