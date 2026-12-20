use std::fs;
use std::io::Write;
use std::panic;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use sysinfo::System;
use tauri::Manager;

use crate::app::settings::load_settings;
use crate::integrations::secrets;

const LOG_TOKEN_SERVICE: &str = "io.github.CyberTimon.RapidRAW.github-logs";
const FAILURE_LOG_INTERVAL: Duration = Duration::from_secs(60);

pub fn setup_logging(app_handle: &tauri::AppHandle) {
    let log_dir = match app_handle.path().app_log_dir() {
        Ok(dir) => dir,
        Err(e) => {
            eprintln!("Failed to get app log directory: {}", e);
            return;
        }
    };

    if let Err(e) = fs::create_dir_all(&log_dir) {
        eprintln!("Failed to create log directory at {:?}: {}", log_dir, e);
    }

    let log_file_path = log_dir.join("app.log");
    let previous_log = fs::read(&log_file_path).unwrap_or_default();

    let log_file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&log_file_path)
        .ok();

    let var = std::env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string());
    let level: log::LevelFilter = var.parse().unwrap_or(log::LevelFilter::Info);

    let mut dispatch = fern::Dispatch::new()
        .format(|out, message, record| {
            out.finish(format_args!(
                "{} [{}] {}",
                chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
                record.level(),
                message
            ))
        })
        .level(level.max(log::LevelFilter::Warn))
        .filter(move |metadata| {
            !crate::decode::raw_processing::swallow_prefix_log(metadata)
                && metadata.level() <= level
        })
        .chain(fern::Output::call(|record| {
            let _ = writeln!(std::io::stderr(), "{}", record.args());
        }));

    if let Some(file) = log_file {
        dispatch = dispatch.chain(file);
    } else {
        eprintln!(
            "Failed to open log file at {:?}. Logging to console only.",
            log_file_path
        );
    }

    if let Err(e) = dispatch.apply() {
        eprintln!("Failed to apply logger configuration: {}", e);
    }

    panic::set_hook(Box::new(|info| {
        if crate::decode::raw_processing::is_reading_prefix() {
            return;
        }
        let message = if let Some(s) = info.payload().downcast_ref::<&'static str>() {
            s.to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            format!("{:?}", info.payload())
        };
        let location = info.location().map_or_else(
            || "at an unknown location".to_string(),
            |loc| format!("at {}:{}:{}", loc.file(), loc.line(), loc.column()),
        );
        log::error!("PANIC! {} - {}", location, message.trim());
        send_failure_log();
    }));

    log::info!(
        "Logger initialized successfully. Log file at: {:?}",
        log_file_path
    );

    let app_handle = app_handle.clone();
    tauri::async_runtime::spawn(async move { send_log(app_handle, previous_log).await });
}

pub fn send_failure_log() {
    static LAST_SENT: Mutex<Option<Instant>> = Mutex::new(None);

    let Some(app_handle) = crate::render::gpu::context::app_handle() else {
        return;
    };
    let mut last_sent = LAST_SENT.lock().unwrap_or_else(|e| e.into_inner());
    if last_sent.is_some_and(|at| at.elapsed() < FAILURE_LOG_INTERVAL) {
        return;
    }
    *last_sent = Some(Instant::now());
    tauri::async_runtime::spawn(async move {
        match read_log(app_handle) {
            Ok(log) => send_log(app_handle.clone(), log).await,
            Err(e) => log::warn!("Could not read the log to send it: {e}"),
        }
    });
}

async fn send_log(app_handle: tauri::AppHandle, log: Vec<u8>) {
    let repository = load_settings(app_handle)
        .ok()
        .filter(|settings| settings.log_computer == System::host_name().ok())
        .and_then(|settings| settings.log_repository)
        .filter(|repository| !repository.is_empty());
    let Some(repository) = repository.filter(|_| !log.is_empty()) else {
        return;
    };
    let Some(token) = secrets::load(LOG_TOKEN_SERVICE) else {
        log::warn!("The log was not sent: no GitHub token is stored");
        return;
    };
    match upload_log(&repository, &token, &log).await {
        Ok(()) => log::info!("Log sent to {repository}"),
        Err(e) => log::warn!("The log was not sent to {repository}: {e}"),
    }
}

async fn upload_log(repository: &str, token: &str, log: &[u8]) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .user_agent("RapidRAW")
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())?;
    let url = format!("https://api.github.com/repos/{repository}");
    let details: Value = client
        .get(&url)
        .bearer_auth(token)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    if details["private"] != true {
        return Err(format!("{repository} is not a private repository"));
    }
    let name = chrono::Local::now()
        .format("%Y-%m-%d_%H-%M-%S")
        .to_string();
    client
        .put(format!("{url}/contents/{name}.log"))
        .bearer_auth(token)
        .json(&json!({
            "message": format!("Log {name}"),
            "content": STANDARD.encode(log),
        }))
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn read_log(app_handle: &tauri::AppHandle) -> Result<Vec<u8>, String> {
    fs::read(get_log_file_path(app_handle.clone())?).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn connect_log_repository(
    repository: String,
    token: String,
    app_handle: tauri::AppHandle,
) -> Result<String, String> {
    let computer = System::host_name().map_err(|e| e.to_string())?;
    if repository.is_empty() {
        secrets::save(LOG_TOKEN_SERVICE, "");
        return Ok(computer);
    }
    let token = if token.is_empty() {
        secrets::load(LOG_TOKEN_SERVICE).ok_or("a GitHub token is needed")?
    } else {
        token
    };
    upload_log(&repository, &token, &read_log(&app_handle)?).await?;
    if !secrets::save(LOG_TOKEN_SERVICE, &token) {
        return Err("the GitHub token could not be stored".to_string());
    }
    Ok(computer)
}

#[tauri::command]
pub fn get_log_file_path(app_handle: tauri::AppHandle) -> Result<String, String> {
    let log_dir = app_handle.path().app_log_dir().map_err(|e| e.to_string())?;
    let log_file_path = log_dir.join("app.log");
    Ok(log_file_path.to_string_lossy().to_string())
}

#[tauri::command]
pub fn frontend_log(level: String, message: String) -> Result<(), String> {
    let trimmed = message.trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    let log_line = |line: &str| match level.to_lowercase().as_str() {
        "error" => log::error!("[frontend] {}", line),
        "warn" => log::warn!("[frontend] {}", line),
        "debug" => log::debug!("[frontend] {}", line),
        "trace" => log::trace!("[frontend] {}", line),
        _ => log::info!("[frontend] {}", line),
    };

    for line in trimmed
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        log_line(line);
    }

    Ok(())
}
