// No console window in release builds on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::Serialize;
use vodstudio_core::criteria::Criteria;

#[derive(Serialize)]
struct AppInfo {
    version: &'static str,
    presets: Vec<String>,
}

#[tauri::command]
fn app_info() -> AppInfo {
    AppInfo {
        version: vodstudio_core::VERSION,
        presets: Criteria::builtin_presets().into_iter().map(|c| c.name).collect(),
    }
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![app_info])
        .run(tauri::generate_context!())
        .expect("error while running VODStudio");
}
