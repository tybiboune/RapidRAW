//! DxO PhotoLab as a denoiser.
//!
//! DxO's DeepPRIME denoisers are the best there are, and DxO offers no way to call them from another
//! program. What it does have is a window, so this drives an installed PhotoLab through Windows UI
//! Automation (see `dxo_driver.ps1`): it opens the photo, applies a preset with the denoiser and exports a linear DNG next to
//! the photo as `<name>_DxO.dng`. From then on the DNG is what RapiderRaw develops instead of the original
//! raw, so the denoising is under every edit and nothing is denoised twice. PhotoLab's DNGs are large, so
//! each is compressed again as exact JPEG XL before it is first opened (see `merge::dng_recompress`).
//!
//! Needs the user's own licensed PhotoLab; nothing of DxO's is copied or bypassed.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Serialize;

// only the Windows side drives PhotoLab, and only it reads the script
#[cfg(target_os = "windows")]
const DRIVER_SCRIPT: &str = include_str!("dxo_driver.ps1");
const SUFFIX: &str = "_DxO";

/// The DNGs PhotoLab is writing right now. Nothing may open them before it is done: reading a file locks it
/// (see `read_file_mapped`), and a DNG locked while PhotoLab writes it is left without its header.
static EXPORTING: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);

/// Whether PhotoLab is still writing this file.
pub fn is_exporting(path: &Path) -> bool {
    EXPORTING
        .lock()
        .ok()
        .and_then(|set| set.as_ref().map(|s| s.contains(path)))
        .unwrap_or(false)
}

/// Marks a DNG as being written for as long as it lives.
#[cfg(target_os = "windows")]
struct Exporting(PathBuf);

#[cfg(target_os = "windows")]
impl Exporting {
    fn start(path: PathBuf) -> Self {
        if let Ok(mut set) = EXPORTING.lock() {
            set.get_or_insert_with(HashSet::new).insert(path.clone());
        }
        Exporting(path)
    }
}

#[cfg(target_os = "windows")]
impl Drop for Exporting {
    fn drop(&mut self) {
        if let Ok(mut set) = EXPORTING.lock()
            && let Some(s) = set.as_mut()
        {
            s.remove(&self.0);
        }
    }
}

/// Whether a file starts like a TIFF, as every DNG does. A DNG whose export failed can have its pixels but
/// no header.
fn looks_like_dng(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut head))
        .is_ok()
        && (head == *b"II*\0" || head == *b"MM\0*")
}

/// The denoiser for a photo: the most advanced one that exists for its sensor. DeepPRIME XD3 is for
/// Fujifilm X-Trans sensors only; every other camera is Bayer and gets DeepPRIME XD/XD2s.
pub fn method_for(photo: &Path) -> &'static str {
    let is_fuji = photo
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("raf"));
    if is_fuji {
        "DeepPRIME XD3 X-Trans"
    } else {
        "DeepPRIME XD/XD2s"
    }
}

/// Where the denoised DNG of a photo lives: next to it.
pub fn denoised_path(photo: &Path) -> PathBuf {
    let stem = photo
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    photo.with_file_name(format!("{stem}{SUFFIX}.dng"))
}

/// Whether a file is itself a DNG made here by PhotoLab.
pub fn is_denoised_output(path: &Path) -> bool {
    let is_dng = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dng"));
    is_dng
        && path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .is_some_and(|stem| stem.ends_with(SUFFIX))
}

/// The denoised DNG of a photo, if there is one that is still good: made after the photo was last changed.
pub fn existing_denoised(photo: &Path) -> Option<PathBuf> {
    let dng = denoised_path(photo);
    let dng_meta = dng.metadata().ok()?;
    if dng_meta.len() == 0 || is_exporting(&dng) || !looks_like_dng(&dng) {
        return None;
    }
    let photo_modified = photo.metadata().ok()?.modified().ok()?;
    (dng_meta.modified().ok()? >= photo_modified).then_some(dng)
}

/// PhotoLab's program, newest installed version.
#[cfg(target_os = "windows")]
pub fn find_photolab() -> Option<PathBuf> {
    let roots = [
        std::env::var_os("ProgramFiles"),
        std::env::var_os("ProgramFiles(x86)"),
    ];
    let mut found: Vec<PathBuf> = Vec::new();
    for root in roots.into_iter().flatten() {
        let Ok(entries) = std::fs::read_dir(Path::new(&root).join("DxO")) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let exe = entry.path().join("DxO.PhotoLab.exe");
            if name.starts_with("dxo photolab") && exe.is_file() {
                found.push(exe);
            }
        }
    }
    // "DxO PhotoLab 8" sorts after "DxO PhotoLab 7" and (as text) before "DxO PhotoLab 10": compare numbers
    found.sort_by_key(|exe| {
        exe.parent()
            .and_then(|dir| dir.file_name())
            .map(|name| {
                name.to_string_lossy()
                    .chars()
                    .filter(char::is_ascii_digit)
                    .collect::<String>()
                    .parse::<u32>()
                    .unwrap_or(0)
            })
            .unwrap_or(0)
    });
    found.pop()
}

/// Whether PhotoLab is open already.
#[cfg(target_os = "windows")]
fn photolab_running() -> bool {
    let Ok(mut sys) = sysinfo::System::new() else {
        return false;
    };
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::All,
        true,
        sysinfo::ProcessRefreshKind::nothing(),
    );
    sys.processes().values().any(|p| {
        p.name()
            .to_string_lossy()
            .eq_ignore_ascii_case("DxO.PhotoLab.exe")
    })
}

#[cfg(not(target_os = "windows"))]
pub fn find_photolab() -> Option<PathBuf> {
    None
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DxoStatus {
    pub available: bool,
    pub photolab_path: Option<String>,
    pub method: Option<&'static str>,
    /// the denoised DNG that is in use for this photo, if any
    pub denoised_path: Option<String>,
}

#[tauri::command]
pub fn get_dxo_status(path: String) -> DxoStatus {
    let source = crate::library::sidecars::parse_virtual_path(&path).0;
    let photolab = find_photolab();
    DxoStatus {
        // a DNG that PhotoLab denoised is not denoised again
        available: photolab.is_some() && !is_denoised_output(&source),
        photolab_path: photolab.map(|p| p.to_string_lossy().into_owned()),
        method: Some(method_for(&source)),
        denoised_path: existing_denoised(&source).map(|p| p.to_string_lossy().into_owned()),
    }
}

#[cfg(target_os = "windows")]
/// The PhotoLab preset that turns on DeepPRIME XD2s and nothing else, as PhotoLab names it in its menu.
const PRESET_NAME: &str = "RapiderRaw - DeepPRIME XD2s";
#[cfg(target_os = "windows")]
const PRESET: &str = include_str!("dxo_denoise.preset");

#[cfg(target_os = "windows")]
/// Adds RapiderRaw's preset to PhotoLab's own presets and returns its name, or None when it cannot be used:
/// the driver then picks the denoiser by hand. Fujifilm photos have another denoiser, so it is not for them.
fn add_preset(local_data: &Path, photolab: &Path, photo: &Path) -> Option<&'static str> {
    if method_for(photo) != "DeepPRIME XD/XD2s" {
        return None;
    }
    // "DxO PhotoLab 8": PhotoLab keeps the presets of each version in a folder named like its program folder
    let version = photolab.parent()?.file_name()?;
    let presets = local_data.join("DxO").join(version).join("Presets");
    // PhotoLab fills this folder itself the first time it starts
    if !presets.is_dir() {
        return None;
    }
    let file = presets.join(format!("{PRESET_NAME}.preset"));
    if std::fs::read(&file).is_ok_and(|current| current == PRESET.as_bytes()) {
        return Some(PRESET_NAME);
    }
    match std::fs::write(&file, PRESET) {
        Ok(()) => Some(PRESET_NAME),
        Err(e) => {
            log::warn!(
                "Could not add the PhotoLab preset '{}': {e}",
                file.display()
            );
            None
        }
    }
}

/// The driver of the last run, while it closes PhotoLab. That takes about half a minute and the DNG is there
/// already, so nobody waits for it, except a next run: a PhotoLab that is closing does not open a photo.
#[cfg(target_os = "windows")]
static CLOSING: std::sync::Mutex<Option<std::thread::JoinHandle<()>>> = std::sync::Mutex::new(None);

/// Reads the driver's output up to the line that tells how the run ended: nothing when it worked, the reason
/// when it failed. None if the driver ended without telling. The driver can still be running afterwards.
#[cfg(target_os = "windows")]
fn read_driver_result(output: impl std::io::Read) -> Option<Result<(), String>> {
    use std::io::BufRead;
    // the paths in it are not always UTF-8, so the lines are read as bytes
    for line in std::io::BufReader::new(output).split(b'\n') {
        let line = line.ok()?;
        let line = String::from_utf8_lossy(&line);
        let line = line.trim();
        if line.starts_with("ok ") {
            return Some(Ok(()));
        }
        if let Some(reason) = line.strip_prefix("error ") {
            return Some(Err(reason.to_string()));
        }
    }
    None
}

/// Makes PhotoLab's DNG smaller without changing a pixel. When that fails the DNG stays as PhotoLab wrote
/// it, which is just as good to work on.
#[cfg(target_os = "windows")]
fn compress(dng: &Path) {
    let started = std::time::Instant::now();
    match crate::merge::dng_recompress::recompress_file(dng) {
        Ok(Some((before, after))) => log::info!(
            "Compressed '{}' as JPEG XL from {:.1} to {:.1} MB in {:.0}s",
            dng.display(),
            before as f64 / 1e6,
            after as f64 / 1e6,
            started.elapsed().as_secs_f32()
        ),
        Ok(None) => {}
        Err(e) => log::warn!("The denoised DNG stays as PhotoLab wrote it: {e}"),
    }
}

/// Denoises a photo with PhotoLab and returns the path of the DNG. It takes a minute or more: PhotoLab's
/// window is used while it runs. PhotoLab is still closing when this returns.
#[cfg(target_os = "windows")]
#[tauri::command]
pub async fn run_dxo_denoise(path: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let source = crate::library::sidecars::parse_virtual_path(&path).0;
        let photolab =
            find_photolab().ok_or_else(|| "DxO PhotoLab is not installed".to_string())?;
        let output = denoised_path(&source);

        let closing = CLOSING.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(closing) = closing {
            let _ = closing.join();
        }
        let exporting = Exporting::start(output.clone());

        // a PhotoLab that starts up now may show its DxO Hub window, which the driver then closes
        let fresh_start = !photolab_running();

        // PhotoLab reads its presets when it starts
        let preset = std::env::var_os("LOCALAPPDATA")
            .and_then(|dir| add_preset(Path::new(&dir), &photolab, &source));

        // PhotoLab opens the photo given to it, starting up first if it is not running
        std::process::Command::new(&photolab)
            .arg(&source)
            .spawn()
            .map_err(|e| format!("Could not start PhotoLab: {e}"))?;

        let script = std::env::temp_dir().join("rapiderraw_dxo_driver.ps1");
        // a byte-order mark, so that PowerShell 5 reads the script as UTF-8
        let mut text = String::from('\u{feff}');
        text.push_str(DRIVER_SCRIPT);
        std::fs::write(&script, text).map_err(|e| format!("Could not write the driver: {e}"))?;

        let started = std::time::Instant::now();
        let mut driver = std::process::Command::new("powershell.exe");
        driver
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
            ])
            .arg(&script)
            .arg("-Photo")
            .arg(&source)
            .arg("-Method")
            .arg(method_for(&source))
            .arg("-Output")
            .arg(&output);
        if let Some(preset) = preset {
            driver.arg("-Preset").arg(preset);
        }
        if fresh_start {
            driver.arg("-FreshStart");
        }
        let mut driver = driver
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("Could not run PowerShell: {e}"))?;
        let result = driver.stdout.take().and_then(read_driver_result);
        // PhotoLab is done with the DNG. It stays marked as being written until it is compressed: nothing opens
        // it before, and it does not count as a result
        if matches!(result, Some(Ok(()))) && looks_like_dng(&output) {
            compress(&output);
        }
        drop(exporting);

        let failure = match result {
            Some(Err(reason)) => Some(reason),
            Some(Ok(())) if existing_denoised(&source).is_some() => None,
            Some(Ok(())) => Some("PhotoLab gave no result: the DNG is missing".to_string()),
            None => {
                let mut errors = Vec::new();
                if let Some(mut stderr) = driver.stderr.take() {
                    let _ = std::io::Read::read_to_end(&mut stderr, &mut errors);
                }
                Some(format!(
                    "PhotoLab gave no result: {}",
                    String::from_utf8_lossy(&errors).trim()
                ))
            }
        };
        // the driver goes on to close PhotoLab
        let closing = std::thread::spawn(move || {
            let _ = driver.wait();
            let _ = std::fs::remove_file(&script);
        });
        *CLOSING.lock().unwrap_or_else(|e| e.into_inner()) = Some(closing);

        if let Some(reason) = failure {
            log::warn!(
                "DxO denoise of '{}' failed after {:.0}s: {reason}",
                source.display(),
                started.elapsed().as_secs_f32()
            );
            return Err(reason);
        }
        log::info!(
            "Denoised '{}' with {} in {:.0}s",
            source.display(),
            method_for(&source),
            started.elapsed().as_secs_f32()
        );
        Ok(output.to_string_lossy().into_owned())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(not(target_os = "windows"))]
#[tauri::command]
pub async fn run_dxo_denoise(_path: String) -> Result<String, String> {
    Err("DxO PhotoLab denoising is only available on Windows".to_string())
}

/// Goes back to developing the original raw: removes the denoised DNG.
#[tauri::command]
pub fn remove_dxo_denoise(path: String) -> Result<(), String> {
    let source = crate::library::sidecars::parse_virtual_path(&path).0;
    let dng = denoised_path(&source);
    if dng.exists() {
        std::fs::remove_file(&dng).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_denoised_file_sits_next_to_the_photo() {
        assert_eq!(
            denoised_path(Path::new("D:/shoot/DSC_0982.NEF")),
            PathBuf::from("D:/shoot/DSC_0982_DxO.dng")
        );
    }

    #[test]
    fn a_denoised_file_is_told_from_a_photo() {
        assert!(is_denoised_output(Path::new("D:/shoot/DSC_0982_DxO.dng")));
        assert!(!is_denoised_output(Path::new("D:/shoot/DSC_0982.dng")));
        assert!(!is_denoised_output(Path::new("D:/shoot/DSC_0982_DxO.NEF")));
    }

    #[test]
    fn each_sensor_gets_the_most_advanced_denoiser_it_has() {
        assert_eq!(method_for(Path::new("a.NEF")), "DeepPRIME XD/XD2s");
        assert_eq!(method_for(Path::new("a.cr3")), "DeepPRIME XD/XD2s");
        assert_eq!(method_for(Path::new("a.RAF")), "DeepPRIME XD3 X-Trans");
    }

    #[test]
    fn only_a_denoised_file_made_after_the_photo_counts() {
        let dir = std::env::temp_dir().join("rapiderraw_dxo_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let photo = dir.join("a.nef");
        std::fs::write(&photo, b"raw").unwrap();
        assert!(existing_denoised(&photo).is_none());
        std::fs::write(denoised_path(&photo), b"").unwrap();
        assert!(
            existing_denoised(&photo).is_none(),
            "an empty file is no result"
        );
        std::fs::write(denoised_path(&photo), b"II*\0").unwrap();
        assert!(existing_denoised(&photo).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn the_preset_is_added_to_the_version_of_photolab_in_use() {
        let dir = tempfile::tempdir().unwrap();
        let photolab = Path::new("Programs/DxO PhotoLab 8/DxO.PhotoLab.exe");
        let photo = Path::new("a.NEF");
        // PhotoLab never started: its folder is not made in its place
        assert_eq!(add_preset(dir.path(), photolab, photo), None);

        let presets = dir.path().join("DxO/DxO PhotoLab 8/Presets");
        std::fs::create_dir_all(&presets).unwrap();
        assert_eq!(add_preset(dir.path(), photolab, Path::new("a.RAF")), None);
        assert_eq!(add_preset(dir.path(), photolab, photo), Some(PRESET_NAME));
        let file = presets.join(format!("{PRESET_NAME}.preset"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), PRESET);
        assert!(PRESET.contains(&format!("DisplayName = \"{PRESET_NAME}\"")));

        // one that was changed is put right
        std::fs::write(&file, "changed").unwrap();
        add_preset(dir.path(), photolab, photo);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), PRESET);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn the_result_is_read_while_photolab_is_still_closing() {
        let mut driver = std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command"])
            .arg("Write-Output 'ok C:\\a_DxO.dng'; Start-Sleep 20")
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let result = read_driver_result(driver.stdout.take().unwrap());
        let still_running = driver.try_wait().unwrap().is_none();
        let _ = driver.kill();
        let _ = driver.wait();
        assert_eq!(result, Some(Ok(())));
        assert!(still_running);

        assert_eq!(
            read_driver_result(&b"\r\nerror no \x82xport\r\n"[..]),
            Some(Err("no \u{fffd}xport".to_string()))
        );
        assert_eq!(read_driver_result(&b"something else\r\n"[..]), None);
    }
}
