use std::future::Future;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const STALL_LIMIT: Duration = Duration::from_secs(180);

const CHECK_EVERY: Duration = Duration::from_secs(1);

static LAST_STEP: Mutex<Option<(String, Instant)>> = Mutex::new(None);

pub fn step(what: impl Into<String>) {
    let what = what.into();
    log::info!("AI step: {what}");
    *LAST_STEP.lock().unwrap_or_else(|e| e.into_inner()) = Some((what, Instant::now()));
}

pub fn still_working() {
    if let Some((_, at)) = LAST_STEP.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        *at = Instant::now();
    }
}

fn last_step() -> (String, Duration) {
    LAST_STEP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or_else(Default::default, |(what, at)| (what.clone(), at.elapsed()))
}

pub async fn watched<T, F>(what: &str, limit: Duration, job: F) -> Result<T, String>
where
    T: Send + 'static,
    F: Future<Output = Result<T, String>> + Send + 'static,
{
    step(what);
    let mut task = tokio::task::spawn_blocking(move || tauri::async_runtime::block_on(job));
    loop {
        match tokio::time::timeout(CHECK_EVERY.min(limit), &mut task).await {
            Ok(Ok(result)) => return result,
            Ok(Err(e)) => {
                let (step, _) = last_step();
                log::error!("{what} stopped unexpectedly (last step: {step}): {e}");
                return Err(format!(
                    "it stopped unexpectedly (last step: {step}). The log file has the details."
                ));
            }
            Err(_) => {
                let (step, idle) = last_step();
                if idle >= limit {
                    log::error!("{what} given up, idle for {idle:?} (last step: {step})");
                    crate::app::logging::send_failure_log();
                    return Err(format!(
                        "no progress for {} seconds (last step: {step}). Restart the app, \
                         and turn off GPU Acceleration if it happens again.",
                        idle.as_secs()
                    ));
                }
            }
        }
    }
}
