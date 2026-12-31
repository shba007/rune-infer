//! The window and tray around the worker.
use std::sync::Arc;

use rune_infer::worker::Desktop;
use serde::Serialize;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, State, WindowEvent, Wry};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_updater::UpdaterExt;

/// Start at sign-in without a window.
const HIDDEN: &str = "--hidden";

struct Shared {
    /// Why the worker could not be prepared, when it could not.
    worker: Result<Arc<Desktop>, String>,
    /// Why it is not listening, when it should be.
    problem: std::sync::Mutex<Option<String>>,
    pause_item: MenuItem<Wry>,
}

impl Shared {
    fn worker(&self) -> Result<Arc<Desktop>, String> {
        self.worker.clone()
    }

    fn set_problem(&self, problem: Option<String>) {
        *self
            .problem
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = problem;
    }
}

#[derive(Serialize)]
struct Reply {
    status: u16,
    body: String,
}

#[derive(Serialize)]
struct Status {
    version: String,
    address: Option<String>,
    paused: bool,
    problem: Option<String>,
    autostart: bool,
    master: Option<String>,
    updates: bool,
}

#[tauri::command]
async fn api(
    shared: State<'_, Shared>,
    method: String,
    path: String,
    body: Option<String>,
) -> Result<Reply, String> {
    let (status, body) = shared
        .worker()?
        .call(&method, &path, body)
        .await
        .map_err(|error| error.to_string())?;
    Ok(Reply { status, body })
}

#[tauri::command]
async fn status(app: AppHandle, shared: State<'_, Shared>) -> Result<Status, String> {
    let worker = shared.worker()?;
    let problem = shared
        .problem
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone();
    Ok(Status {
        version: app.package_info().version.to_string(),
        address: worker
            .address()
            .ok()
            .map(|address| format!("http://{}:{}", address.host, address.port)),
        paused: worker.paused(),
        problem,
        autostart: app.autolaunch().is_enabled().unwrap_or(false),
        master: worker.master(),
        updates: updates(&app),
    })
}

#[tauri::command]
async fn set_paused(app: AppHandle, paused: bool) -> Result<(), String> {
    pause(&app, paused).await
}

#[tauri::command]
fn set_autostart(app: AppHandle, enabled: bool) -> Result<(), String> {
    let autostart = app.autolaunch();
    if enabled {
        autostart.enable()
    } else {
        autostart.disable()
    }
    .map_err(|error| error.to_string())
}

/// Saves the master to connect to, or forgets it, and restarts the app to use the change.
#[tauri::command]
async fn connect(app: AppHandle, master: String, key: String) -> Result<(), String> {
    let worker = app.state::<Shared>().worker()?;
    worker
        .connect(&master, &key)
        .map_err(|error| error.to_string())?;
    worker.shut_down().await;
    app.restart()
}

#[tauri::command]
fn open_settings(shared: State<'_, Shared>) -> Result<(), String> {
    let program = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(program)
        .arg(shared.worker()?.home())
        .spawn()
        .map(drop)
        .map_err(|error| error.to_string())
}

/// The system's folder window, for the pages' folder settings. Async, so it does not block the window.
#[tauri::command]
async fn pick_folder(app: AppHandle, start: String) -> Result<Option<String>, String> {
    let mut dialog = app.dialog().file().set_directory(start);
    if let Some(window) = app.get_webview_window("main") {
        dialog = dialog.set_parent(&window);
    }
    dialog
        .blocking_pick_folder()
        .map(|folder| folder.into_path().map(|path| path.display().to_string()))
        .transpose()
        .map_err(|error| error.to_string())
}

/// Only a release build names where updates come from and who must have signed them.
fn updates(app: &AppHandle) -> bool {
    app.config().plugins.0.contains_key("updater")
}

#[tauri::command]
async fn check_update(app: AppHandle) -> Result<Option<String>, String> {
    let updater = app.updater().map_err(|error| error.to_string())?;
    let update = updater.check().await.map_err(|error| error.to_string())?;
    Ok(update.map(|update| update.version))
}

#[tauri::command]
async fn install_update(app: AppHandle) -> Result<(), String> {
    let updater = app.updater().map_err(|error| error.to_string())?;
    let Some(update) = updater.check().await.map_err(|error| error.to_string())? else {
        return Err("This is the newest version".into());
    };
    // Downloaded first, so that the worker keeps serving until the file is verified.
    let file = update
        .download(|_, _| {}, || {})
        .await
        .map_err(|error| error.to_string())?;
    if let Ok(worker) = app.state::<Shared>().worker() {
        worker.shut_down().await;
    }
    update.install(file).map_err(|error| error.to_string())?;
    app.restart()
}

async fn pause(app: &AppHandle, paused: bool) -> Result<(), String> {
    let shared = app.state::<Shared>();
    let worker = shared.worker()?;
    let done = if paused {
        worker.pause().await
    } else {
        worker.resume().await
    }
    .map_err(|error| error.to_string());
    shared.set_problem(done.clone().err());
    let _ = shared
        .pause_item
        .set_text(if worker.paused() { "Resume" } else { "Pause" });
    done
}

fn show(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn quit(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        if let Ok(worker) = app.state::<Shared>().worker() {
            worker.shut_down().await;
        }
        app.exit(0);
    });
}

pub fn run() -> anyhow::Result<()> {
    let context = tauri::generate_context!();
    let has_updates = context.config().plugins.0.contains_key("updater");
    let mut builder = tauri::Builder::default()
        // First, so that a second launch only brings this one forward.
        .plugin(tauri_plugin_single_instance::init(|app, _, _| show(app)))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            Some(vec![HIDDEN]),
        ));
    if has_updates {
        builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    }
    builder
        .invoke_handler(tauri::generate_handler![
            api,
            status,
            set_paused,
            set_autostart,
            connect,
            open_settings,
            pick_folder,
            check_update,
            install_update
        ])
        .setup(|app| {
            let worker = tauri::async_runtime::block_on(async { Desktop::open() })
                .map(Arc::new)
                .map_err(|error| format!("{error:#}"));
            let paused = worker.as_ref().is_ok_and(|worker| worker.paused());
            // The old worker's entry is gone, so the app takes its place. The switch on Overview
            // shows whether this worked.
            if worker
                .as_ref()
                .is_ok_and(|worker| worker.replaced_sign_in())
            {
                let _ = app.autolaunch().enable();
            }

            let open = MenuItem::with_id(app, "open", "Open", true, None::<&str>)?;
            let label = if paused { "Resume" } else { "Pause" };
            let pause_item = MenuItem::with_id(app, "pause", label, true, None::<&str>)?;
            let exit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&open, &pause_item, &exit])?;
            let mut tray = TrayIconBuilder::new()
                .tooltip("Rune Infer")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => show(app),
                    "quit" => quit(app.clone()),
                    "pause" => {
                        let app = app.clone();
                        tauri::async_runtime::spawn(async move {
                            let paused = app
                                .state::<Shared>()
                                .worker()
                                .is_ok_and(|worker| worker.paused());
                            let _ = pause(&app, !paused).await;
                        });
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show(tray.app_handle());
                    }
                });
            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }
            tray.build(app)?;

            app.manage(Shared {
                worker,
                problem: Default::default(),
                pause_item,
            });
            if !paused {
                let app = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    let _ = pause(&app, false).await;
                });
            }
            if !std::env::args().any(|argument| argument == HIDDEN) {
                show(app.handle());
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            // Closing hides to the tray, so that a running request is not cut off.
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .run(context)?;
    Ok(())
}
