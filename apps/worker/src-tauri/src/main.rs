// No console window beside the app on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;

fn main() -> anyhow::Result<()> {
    // ONNX and LiteRT models run in a second copy of this program, which must not open a window.
    if let Some(done) = rune_infer::worker::run_helper() {
        return done;
    }
    app::run()
}
