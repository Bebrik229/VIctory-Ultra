//! The F1 settings menu, ported from trustno1-coder/VIctory-NVIDIA (GPL-3.0),
//! `host/menu.rs` at 64d4931, with this fork's settings. F1 shows and hides it
//! while our window has the focus (or `VICTORY_KEYS` presses it); Up/Down pick
//! a setting, Left/Right change it, Enter runs the line picked (save and
//! restart, save, reset, close), Esc closes. While it is shown the title sees
//! no keyboard, stand-in pad or mouse look (`crate::SETTINGS_MENU_OPEN`, read
//! by the input module); a pad still works.
//!
//! The settings are read once at start, so a change is saved at once (as well
//! as by the save lines) to the file `VICTORY_MENU_FILE` names, else
//! `%LOCALAPPDATA%\victory\victory-hybrid-settings.txt`, and takes effect at
//! the next start: `scripts\run-nvidia-fast.ps1` applies that file over its own
//! defaults at every start. "SAVE AND RESTART NOW" starts the launcher again
//! (`VICTORY_MENU_PLAY`, with `VICTORY_MENU_ARGS`) and ends this run.
//! `VICTORY_MENU_CONSOLE` is the launcher's `-Console`; the others are the
//! switches themselves.
//!
//! In every build, as the stats panel is. Drawn as that panel is: white text
//! on a black box, copied onto the swap chain's buffer, in the middle of the
//! picture.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DOWN, VK_ESCAPE, VK_F1, VK_LEFT, VK_RETURN, VK_RIGHT, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{colours, glyph};
use super::{Host, HostList, transition};

const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 9);
const COLUMNS: u32 = 60;
/// Lines of the box: a title, a help line, a blank, the settings shown, a
/// blank, what the line picked does (`ABOUT`, else blank), a note and the
/// repository's link.
const ROWS: usize = 20;
const LINES: u32 = ROWS as u32 + 9;
/// The setting that turns MFG Unlocker on, and what is said of it while it is picked.
const MFG: &str = "VICTORY_MFG_UNLOCKER";
const ABOUT_MFG: [&str; 3] = [
    "A MOD, NOT OURS: DLSS FRAME GEN ON RTX 20 AND 30 CARDS.",
    "ON: LOADED AT THE NEXT START WHEN ITS DLL IS GIVEN.",
    "NVIDIA DOES NOT SUPPORT IT. IF THE GAME FAILS, TURN IT OFF.",
];
/// The last line of the box: where this build comes from.
const REPO: &str = "GITHUB.COM/BEBRIK229/VICTORY-NVIDIA-HYBRID";
const RIM: u32 = 4;
const UPLOADS: usize = 4;

/// A setting: the variable, its name in the menu, the values it takes
/// (`""`: not set, the build's own default), and whether a change applies at once.
struct Item {
    var: &'static str,
    label: &'static str,
    values: &'static [(&'static str, &'static str)],
    live: bool,
}

const UNSET_ON: &[(&str, &str)] = &[("", "OFF"), ("1", "ON")];
const STAGES: &[(&str, &str)] = &[("2", "2"), ("1", "1"), ("0", "0 OFF")];

/// The first value of each is what `run-nvidia-fast.ps1` starts with.
#[rustfmt::skip]
const ITEMS: &[Item] = &[
    // Upscaler (Native / DLSS / FSR 3.1) & Frame Generation (DLSS MFG 2X-6X / FSR 3 FG), completely separate.
    Item { var: "VICTORY_MENU_UPSCALER", label: "UPSCALER", values: &[("native", "NATIVE (OFF)"), ("dlss", "DLSS"), ("fsr", "FSR 3.1")], live: false },
    Item { var: "VICTORY_MENU_UPSCALE_MODE", label: "UPSCALE MODE", values: &[("quality", "QUALITY"), ("balanced", "BALANCED"), ("performance", "PERFORMANCE"), ("ultraperformance", "ULTRA PERF"), ("dlaa", "NATIVE AA (DLAA)")], live: false },
    Item { var: "VICTORY_DLSS_PRESET", label: "DLSS MODEL", values: &[("", "DEFAULT"), ("k", "K"), ("j", "J"), ("m", "M"), ("l", "L")], live: false },
    Item { var: "VICTORY_MENU_FRAMEGEN", label: "FRAME GENERATION", values: &[("0", "OFF"), ("2", "2X"), ("3", "3X"), ("4", "4X"), ("5", "5X"), ("6", "6X (MOST)")], live: false },
    Item { var: "VICTORY_MENU_FG_TYPE", label: "FRAME GEN TYPE", values: &[("auto", "AUTO"), ("dlss", "DLSS (RTX 40/50)"), ("fsr", "FSR 3")], live: false },
    Item { var: MFG, label: "MFG UNLOCKER (MOD, RTX 20/30)", values: UNSET_ON, live: false },
    // The launcher's own choices.
    Item { var: "VICTORY_MENU_CONSOLE", label: "CONSOLE", values: &[("series-s", "SERIES S"), ("series-x", "SERIES X")], live: false },
    Item { var: "VICTORY_OUTPUT", label: "OUTPUT", values: &[("1920x1080", "1920X1080"), ("2560x1440", "2560X1440"), ("3840x2160", "3840X2160")], live: false },
    Item { var: "VICTORY_RENDER_SCALE", label: "RENDER SCALE", values: &[("1", "1.0 (NATIVE)"), ("0.75", "0.75"), ("0.67", "0.67"), ("0.5", "0.5")], live: false },
    Item { var: "VICTORY_FRAME_INTERVAL_MS", label: "FRAME RATE CAP", values: &[("0", "NONE"), ("8.333", "120"), ("16.667", "60"), ("off", "30 (THE GAME)")], live: false },
    Item { var: "VICTORY_FPS_LINE", label: "FPS AT THE TOP", values: &[("", "OFF"), ("1", "ON")], live: true },
    Item { var: "VICTORY_PANEL", label: "STATS PANEL (F3)", values: &[("0", "OFF"), ("1", "ON")], live: true },
    Item { var: "VICTORY_FULLSCREEN", label: "FULLSCREEN (NO BORDER)", values: UNSET_ON, live: false },
    Item { var: "VICTORY_MOUSE_CAPTURE", label: "MOUSE CAPTURE", values: UNSET_ON, live: false },
    Item { var: "VICTORY_IME_ENGLISH", label: "ENGLISH KEYBOARD", values: UNSET_ON, live: false },
    // The layer's switches.
    Item { var: "VICTORY_AMBIENT", label: "LIGHT ESTIMATE", values: &[("0.6", "0.6"), ("0.8", "0.8"), ("1", "1"), ("0.5", "0.5"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_AMBIENT_AIR", label: "FOG CAP", values: &[("1.0", "1.0"), ("1.5", "1.5"), ("2", "2"), ("0", "NONE")], live: false },
    Item { var: "VICTORY_EARLY_DEPTH", label: "EARLY DEPTH TEST", values: &[("", "ON"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_TEXTURE_NO_WAIT", label: "TEXTURE NO WAIT", values: &[("1", "ON"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_RELAY", label: "RELAY (SPEED, TRIANGLES)", values: STAGES, live: false },
    Item { var: "VICTORY_CARD_STEPS", label: "CARD STEPS", values: STAGES, live: false },
    Item { var: "VICTORY_INDIRECT_BATCH", label: "INDIRECT BATCH", values: STAGES, live: false },
    Item { var: "VICTORY_CARD_BUFFERS_MIN_KB", label: "CARD COMPARES FROM (KB)", values: &[("64", "64"), ("1024", "1024")], live: false },
    Item { var: "VICTORY_PORT_CONSTANTS", label: "CONSTANTS HEAP IN PLACE", values: &[("0", "OFF"), ("1", "ON (SLOWER HERE)")], live: false },
];
/// The lines after the settings.
const ACTIONS: [&str; 4] =
    ["SAVE AND RESTART NOW", "SAVE FOR NEXT START", "RESET ALL TO LAUNCHER DEFAULTS", "CLOSE"];

fn get(var: &str) -> String {
    std::env::var(var).unwrap_or_default()
}

/// Where the menu saves: the file `VICTORY_MENU_FILE` names (the launcher sets
/// it); else `victory-hybrid-settings.txt` in `%LOCALAPPDATA%\victory`, the one
/// the launcher reads by default. Not trustno1's `victory-settings.txt`, so the
/// two forks never take each other's switches.
fn settings_file() -> Option<std::path::PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    set("VICTORY_MENU_FILE")
        .or_else(|| set("LOCALAPPDATA").map(|base| base.join("victory").join("victory-hybrid-settings.txt")))
}

/// Starts `command_line` in a console window of its own, with that console's input and output.
/// (`std::process::Command` always hands its child this process's standard handles: the restarted
/// launcher then wrote into the old launcher's pipe and log, not its own window, and kept the old
/// launcher waiting on that pipe.)
fn new_console(command_line: &str) -> std::io::Result<()> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{CREATE_NEW_CONSOLE, CreateProcessW, PROCESS_INFORMATION, STARTUPINFOW};
    let mut line: Vec<u16> = command_line.encode_utf16().chain(Some(0)).collect();
    // SAFETY: plain structs, zero is their empty value.
    let mut startup: STARTUPINFOW = unsafe { std::mem::zeroed() };
    startup.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    let mut process: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `line` is a writable, terminated UTF-16 string; no handles inherited; this
    // process's environment and folder.
    let made = unsafe {
        CreateProcessW(
            std::ptr::null(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            CREATE_NEW_CONSOLE,
            std::ptr::null(),
            std::ptr::null(),
            &startup,
            &mut process,
        )
    };
    if made == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the two handles CreateProcessW gave, closed once.
    unsafe {
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
    }
    Ok(())
}

/// The PowerShell command that starts the launcher `play` again with `args`, a
/// few seconds on. The new console first drops every menu variable it inherited
/// from this run: the launcher keeps a variable already set over its default,
/// so a setting reset in the menu would otherwise stay as it was. A launcher
/// that fails keeps its window until Enter.
fn restart_command(play: &str, args: &str) -> String {
    let play = play.replace('\'', "''");
    let vars = ITEMS.iter().map(|i| format!("Env:{}", i.var)).collect::<Vec<_>>().join(",");
    format!(
        "Start-Sleep 3; Remove-Item {vars} -ErrorAction SilentlyContinue; & '{play}' {args}; if ($LASTEXITCODE) {{ Read-Host 'The start failed (see above). Press Enter to close this window' }}"
    )
}

/// Whether a change of `item` shows at once. Frame generation does when this
/// run started with Streamline frame generation ready.
fn live(item: &Item) -> bool {
    item.live || (item.var == "VICTORY_MENU_FRAMEGEN" && crate::streamline::framegen_live())
}

/// Whether the frame-rate line is shown at the top while the menu is closed
/// (`VICTORY_FPS_LINE=1`; off by default; the menu changes it).
fn fps_line_on() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| AtomicBool::new(std::env::var_os("VICTORY_FPS_LINE").is_some_and(|v| v == "1")))
}

/// That line: the frames rendered a second and, while frame generation shows more, those shown.
fn fps_line() -> Option<String> {
    if !fps_line_on().load(Ordering::Relaxed) {
        return None;
    }
    // The stats panel has that corner (F3), and says the same.
    if super::panel::shown().load(Ordering::Relaxed) {
        return None;
    }
    let fps = f64::from(super::METER_FPS_TENTHS.load(Ordering::Relaxed)) / 10.0;
    if fps <= 0.0 {
        return None;
    }
    Some(match crate::streamline::shown_per_frame() {
        1 => format!("FPS: {fps:.1}"),
        per => format!("FPS: {fps:.1}  FG: {:.1}", fps * f64::from(per)),
    })
}

/// The index of `value` among the item's values (an unknown value: shown as
/// itself, at the end).
fn index_of(item: &Item, value: &str) -> Option<usize> {
    item.values.iter().position(|(v, _)| *v == value)
}

/// What the menu shows for `value`: its label, an unknown value as itself,
/// and a value the launcher did not set (a start without the launcher) as
/// "NOT SET" rather than a blank.
fn shown_value(item: &Item, value: &str) -> String {
    match index_of(item, value) {
        Some(i) => item.values[i].1.to_owned(),
        None if value.is_empty() => "NOT SET".to_owned(),
        None => value.to_ascii_uppercase(),
    }
}

/// Keys pressed, gathered on a thread of their own every 10 ms: a frame
/// lasts 50 ms and more, and a short press would fall between two frames.
/// The keys `VICTORY_KEYS` holds (`crate::SCRIPTED_KEYS`) count too, with or
/// without focus.
fn keys() -> &'static Mutex<Vec<u16>> {
    static KEYS: OnceLock<Mutex<Vec<u16>>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let _ = std::thread::Builder::new().name("settings menu keys".into()).spawn(|| {
            const WATCHED: [u16; 7] = [VK_F1, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN, VK_ESCAPE];
            let mut was = [false; WATCHED.len()];
            loop {
                std::thread::sleep(Duration::from_millis(10));
                let mut process = 0;
                // SAFETY: plain queries; room for the answer.
                unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
                let ours = process == std::process::id();
                let scripted = crate::SCRIPTED_KEYS.get().map(|f| f()).unwrap_or_default();
                for (i, &vk) in WATCHED.iter().enumerate() {
                    // SAFETY: a plain query.
                    let down = (ours && unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                        || scripted.contains(&(vk as u8));
                    if down && !was[i] {
                        keys().lock().unwrap_or_else(|e| e.into_inner()).push(vk);
                    }
                    was[i] = down;
                }
            }
        });
        Mutex::new(Vec::new())
    })
}

/// The box's size in pixels.
const fn size(scale: u32) -> (u32, u32) {
    ((COLUMNS * CELL.0 + 2 * RIM) * scale, (LINES * CELL.1 + 2 * RIM) * scale)
}

fn lit(lines: &[String], x: u32, y: u32) -> bool {
    let (Some(x), Some(y)) = (x.checked_sub(RIM), y.checked_sub(RIM)) else {
        return false;
    };
    if x % CELL.0 >= GLYPH.0 || y % CELL.1 >= GLYPH.1 || x / CELL.0 >= COLUMNS {
        return false;
    }
    let Some(&c) = lines.get((y / CELL.1) as usize).and_then(|l| l.as_bytes().get((x / CELL.0) as usize)) else {
        return false;
    };
    (glyph(c.to_ascii_uppercase())[(y % CELL.1) as usize] >> (GLYPH.0 - 1 - x % CELL.0)) & 1 != 0
}

fn painted(lines: &[String], scale: u32, colours: [&[u8]; 2], pitch: usize) -> Vec<u8> {
    let (width, height) = size(scale);
    let bytes = colours[0].len();
    let mut out = vec![0; pitch * height as usize];
    for y in 0..height / scale {
        let top = pitch * (y * scale) as usize;
        for x in 0..width / scale {
            let colour = colours[usize::from(lit(lines, x, y))];
            for i in 0..scale {
                let at = top + (x * scale + i) as usize * bytes;
                out[at..at + bytes].copy_from_slice(colour);
            }
        }
        for i in 1..scale as usize {
            out.copy_within(top..top + pitch, top + i * pitch);
        }
    }
    out
}

struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    /// The card's buffer was copied into before (it is in the copy-source state;
    /// at first it is in the common state, promoted by the first copy).
    used: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Buffers> {
        let (width, height) = size(scale);
        let pitch = (width * colours(format)?[0].len() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        Some(Buffers { format, scale, pitch, uploads, card: card?, turn: 0, fresh: false, used: false })
    }

    fn write(&mut self, lines: &[String]) {
        let Some(colours) = colours(self.format) else { return };
        let picture = painted(lines, self.scale, colours, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read frames ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }
}

/// The menu of a presenter.
pub(super) struct Menu {
    /// The values chosen, by item (as at start until changed).
    values: Vec<String>,
    /// The values at start.
    started: Vec<String>,
    /// The line picked: an item, or an action after them.
    at: usize,
    note: String,
    changed: bool,
    /// What the buffer holds: the frame-rate line, or (none) the menu's lines.
    painted: Option<String>,
    buffers: Option<Buffers>,
    failed: bool,
}

impl Menu {
    pub(super) fn new() -> Menu {
        // Start the key thread now: F1 must be seen while the menu is closed.
        let _ = keys();
        // `VICTORY_MENU_OPEN=1`: shown from the start (to look at it in a run nobody presses keys in).
        if std::env::var_os("VICTORY_MENU_OPEN").is_some_and(|v| v == "1") {
            crate::SETTINGS_MENU_OPEN.store(true, Ordering::Relaxed);
        }
        let values: Vec<String> = ITEMS.iter().map(|i| get(i.var)).collect();
        Menu { started: values.clone(), values, at: 0, note: String::new(), changed: true, painted: None, buffers: None, failed: false }
    }

    fn open() -> bool {
        crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
    }

    fn lines(&self) -> Vec<String> {
        let total = ITEMS.len() + ACTIONS.len();
        let first = self.at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
        let mut out = vec![
            "SETTINGS                       F1 OR ESC CLOSES".to_owned(),
            "UP/DOWN PICK  LEFT/RIGHT CHANGE  ENTER DOES IT".to_owned(),
            String::new(),
        ];
        for row in first..(first + ROWS).min(total) {
            let cursor = if row == self.at { '>' } else { ' ' };
            let line = if let Some(item) = ITEMS.get(row) {
                let value = &self.values[row];
                let shown = shown_value(item, value);
                let mark = if *value != self.started[row] { if live(item) { " *LIVE" } else { " *" } } else if live(item) { " LIVE" } else { "" };
                format!("{cursor} {:<27} < {shown} >{mark}", item.label)
            } else {
                format!("{cursor} {}", ACTIONS[row - ITEMS.len()])
            };
            out.push(line.chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        let about = if ITEMS.get(self.at).is_some_and(|i| i.var == MFG) {
            ABOUT_MFG
        } else {
            [""; 3]
        };
        out.extend(about.iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { "* = CHANGED: APPLIES AT THE NEXT START UNLESS LIVE".to_owned() } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// Changes item `i` by `step` (+1 / -1) through its values.
    fn change(&mut self, i: usize, step: isize) {
        let item = &ITEMS[i];
        let n = item.values.len() as isize;
        let now = index_of(item, &self.values[i]).map_or(-1, |x| x as isize);
        let next = if now < 0 { if step > 0 { 0 } else { n - 1 } } else { (now + step).rem_euclid(n) };
        self.values[i] = item.values[next as usize].0.to_owned();
        if live(item) {
            self.apply_live(i);
        }
        self.note.clear();
    }

    /// A setting the build reads at each use: changed in this run's environment at once.
    fn apply_live(&self, i: usize) {
        let (var, value) = (ITEMS[i].var, &self.values[i]);
        // SAFETY: the variables changed here are read by this build with
        // std::env::var at each use; Windows' environment block is locked by
        // the process heap's routines, and std holds its own lock.
        unsafe {
            if value.is_empty() {
                std::env::remove_var(var);
            } else {
                std::env::set_var(var, value);
            }
        }
        match var {
            "VICTORY_FPS_LINE" => fps_line_on().store(value == "1", Ordering::Relaxed),
            "VICTORY_PANEL" => super::panel::shown().store(value == "1", Ordering::Relaxed),
            "VICTORY_MENU_FRAMEGEN" => crate::streamline::set_framegen(value.parse().unwrap_or(0)),
            _ => {}
        }
    }

    /// Writes the changed values over those in the settings file.
    fn save(&mut self) -> bool {
        let Some(path) = settings_file() else {
            self.note = "NO FOLDER FOR THE SETTINGS FILE".to_owned();
            return false;
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut kept: Vec<(String, String)> = std::fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())))
            .filter(|(k, _)| k.starts_with("VICTORY_"))
            .collect();
        for (i, item) in ITEMS.iter().enumerate() {
            if self.values[i] == self.started[i] {
                continue;
            }
            kept.retain(|(k, _)| k != item.var);
            kept.push((item.var.to_owned(), self.values[i].clone()));
        }
        let mut text = String::from(
            "# Saved by the F1 menu; run-nvidia-fast.ps1 applies it over its defaults at every start (an empty value: unset).\r\n",
        );
        for (k, v) in &kept {
            text.push_str(&format!("{k}={v}\r\n"));
        }
        match std::fs::write(&path, text) {
            Ok(()) => {
                tracing::info!(path = %path.display(), "settings menu: saved");
                self.started = self.values.clone();
                self.note = if std::env::var_os("VICTORY_MENU_FILE").is_some() {
                    "SAVED. APPLIES AT THE NEXT START"
                } else {
                    // Started some other way (not through the launcher): the file it reads.
                    "SAVED. THE LAUNCHER APPLIES IT AT THE NEXT START"
                }
                .to_owned();
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: not saved");
                self.note = "COULD NOT SAVE THE SETTINGS FILE".to_owned();
                false
            }
        }
    }

    /// Starts the launcher again in a new console (or relaunches `victory.exe`
    /// directly when started without the launcher), and ends this run.
    fn restart(&mut self) {
        if let Some(play) = std::env::var_os("VICTORY_MENU_PLAY").filter(|p| !p.is_empty()) {
            let command = restart_command(&play.to_string_lossy(), &get("VICTORY_MENU_ARGS"));
            match new_console(&format!("powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"{}\"", command.replace('"', "\\\""))) {
                Ok(()) => {
                    tracing::info!(command, "settings menu: restarting via launcher");
                    crate::pipeline::save_pipeline_cache();
                    // SAFETY: this process, with caches saved.
                    unsafe {
                        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
                        TerminateProcess(GetCurrentProcess(), 0);
                    }
                    std::process::exit(0);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "settings menu: restart failed");
                    self.note = "SAVED, BUT THE RESTART FAILED".to_owned();
                }
            }
            return;
        }
        let Ok(exe) = std::env::current_exe() else {
            self.note = "SAVED. START THE LAUNCHER AGAIN YOURSELF".to_owned();
            return;
        };
        let val = |var: &str| {
            ITEMS
                .iter()
                .position(|i| i.var == var)
                .map(|idx| self.values[idx].as_str())
                .unwrap_or("")
        };
        let console = match val("VICTORY_MENU_CONSOLE") {
            "series-s" => "series-s",
            "series-x" => "series-x",
            _ => "",
        };
        let mut args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
        if !console.is_empty() {
            for i in 0..args.len() {
                if args[i] == "--console" && i + 1 < args.len() {
                    args[i + 1] = console.into();
                } else if args[i].to_string_lossy().starts_with("--console=") {
                    args[i] = format!("--console={console}").into();
                }
            }
        }
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(&args).env("VICTORY_PREVIOUS_PID", std::process::id().to_string());
        for (item, v) in ITEMS.iter().zip(&self.values) {
            if v.is_empty() {
                cmd.env_remove(item.var);
            } else {
                cmd.env(item.var, v);
            }
        }
        let upscaler = val("VICTORY_MENU_UPSCALER");
        let mode = match val("VICTORY_MENU_UPSCALE_MODE") {
            "" => "quality",
            m => m,
        };
        let fg_n = val("VICTORY_MENU_FRAMEGEN").parse::<u32>().unwrap_or(0);
        let fg_type = val("VICTORY_MENU_FG_TYPE");
        cmd.env_remove("VICTORY_MENU_DLSS");
        if matches!(upscaler, "dlss" | "fsr") || fg_n >= 2 {
            cmd.env_remove("VICTORY_UPSCALER")
                .env_remove("VICTORY_RENDER_SCALE")
                .env_remove("VICTORY_FFX_SCALE")
                .env_remove("VICTORY_FSR")
                .env_remove("VICTORY_FSR_4K")
                .env_remove("VICTORY_DLSS_4K");
            match upscaler {
                "dlss" => {
                    cmd.env("VICTORY_DLSS", "1")
                        .env("VICTORY_DLSS_MODE", mode)
                        .env_remove("VICTORY_HOST_FSR")
                        .env_remove("VICTORY_UPSCALE_MODE")
                        .env_remove("VICTORY_NATIVE_FG");
                }
                "fsr" => {
                    cmd.env("VICTORY_HOST_FSR", "1")
                        .env("VICTORY_UPSCALE_MODE", mode)
                        .env_remove("VICTORY_DLSS")
                        .env_remove("VICTORY_DLSS_MODE")
                        .env_remove("VICTORY_NATIVE_FG");
                }
                _ => {
                    cmd.env("VICTORY_NATIVE_FG", "1")
                        .env_remove("VICTORY_DLSS")
                        .env_remove("VICTORY_DLSS_MODE")
                        .env_remove("VICTORY_HOST_FSR")
                        .env_remove("VICTORY_UPSCALE_MODE");
                }
            }
            if fg_type != "fsr" {
                cmd.env("VICTORY_FRAMEGEN", "1")
                    .env("VICTORY_FRAMEGEN_X", fg_n.to_string());
            } else {
                cmd.env_remove("VICTORY_FRAMEGEN")
                    .env("VICTORY_FRAMEGEN_X", fg_n.to_string());
            }
            if fg_type != "dlss" {
                cmd.env("VICTORY_FSR_FRAMEGEN", "1");
            } else {
                cmd.env_remove("VICTORY_FSR_FRAMEGEN");
            }
            cmd.env("VICTORY_TEXTURE_ROOM_PERCENT", if fg_n >= 2 { "80" } else { "86" });
        } else {
            cmd.env_remove("VICTORY_DLSS")
                .env_remove("VICTORY_DLSS_MODE")
                .env_remove("VICTORY_HOST_FSR")
                .env_remove("VICTORY_UPSCALE_MODE")
                .env_remove("VICTORY_NATIVE_FG")
                .env_remove("VICTORY_FRAMEGEN")
                .env_remove("VICTORY_FRAMEGEN_X")
                .env_remove("VICTORY_FSR_FRAMEGEN");
        }
        match cmd.spawn() {
            Ok(_) => {
                tracing::info!("settings menu: restarting executable directly");
                crate::pipeline::save_pipeline_cache();
                // SAFETY: terminates this process after saving caches.
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
                    TerminateProcess(GetCurrentProcess(), 0);
                }
                std::process::exit(0);
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: direct restart failed");
                self.note = "SAVED, BUT THE RESTART FAILED".to_owned();
            }
        }
    }

    /// Removes the settings file: the launcher's own settings at the next start.
    fn reset(&mut self) {
        if let Some(path) = settings_file() {
            let _ = std::fs::remove_file(path);
        }
        self.note = "RESET. LAUNCHER DEFAULTS AT THE NEXT START".to_owned();
    }

    /// Changes a setting and saves it at once: many players changed settings and closed the
    /// menu without the save lines, and lost them. The save lines stay (and restart).
    fn change_and_save(&mut self, i: usize, step: isize) {
        self.change(i, step);
        if self.save() && live(&ITEMS[i]) {
            self.note = "SAVED. ON NOW".to_owned();
        }
    }

    /// A frame was presented: the keys pressed since the last one.
    pub(super) fn frame(&mut self) {
        let pressed = std::mem::take(&mut *keys().lock().unwrap_or_else(|e| e.into_inner()));
        if pressed.is_empty() {
            return;
        }
        let total = ITEMS.len() + ACTIONS.len();
        for vk in pressed {
            let open = Self::open();
            if vk == VK_F1 || (open && vk == VK_ESCAPE) {
                let now = !open && vk == VK_F1;
                crate::SETTINGS_MENU_OPEN.store(now, Ordering::Relaxed);
                if now != open {
                    if now {
                        tracing::info!("settings menu: shown");
                    } else {
                        tracing::info!("settings menu: closed");
                    }
                }
                self.note.clear();
                self.changed = true;
                continue;
            }
            if !open {
                continue;
            }
            match vk {
                VK_UP => self.at = (self.at + total - 1) % total,
                VK_DOWN => self.at = (self.at + 1) % total,
                VK_LEFT if self.at < ITEMS.len() => self.change_and_save(self.at, -1),
                VK_RIGHT if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
                VK_RETURN if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
                VK_RETURN => match self.at - ITEMS.len() {
                    0 => {
                        if self.save() {
                            self.restart();
                        }
                    }
                    1 => {
                        self.save();
                    }
                    2 => self.reset(),
                    _ => {
                        crate::SETTINGS_MENU_OPEN.store(false, Ordering::Relaxed);
                        tracing::info!("settings menu: closed");
                    }
                },
                _ => {}
            }
            self.changed = true;
        }
    }

    /// Records the copy of the box onto `back` (in the copy-destination state).
    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) {
        if self.failed {
            return;
        }
        // Closed: the frame-rate line in the top left corner, if it is wanted and there is a rate.
        let open = Self::open();
        let line = if open { None } else { fps_line() };
        if !open && line.is_none() {
            return;
        }
        // Our own copies are not part of a recorded frame (the recorder is in diagnostics builds).
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = (height / 540).max(1);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        if self.painted != line {
            self.painted = line.clone();
            self.changed = true;
        }
        let lines = if self.changed { Some(line.as_ref().map_or_else(|| self.lines(), |l| vec![l.clone()])) } else { None };
        let Some(buffers) = &mut self.buffers else { return };
        if let Some(lines) = lines {
            self.changed = false;
            buffers.write(&lines);
        }
        // The whole box in the middle, or of it the first line's part in the corner.
        let (w, h) = match &line {
            Some(l) => ((l.len() as u32 * CELL.0 + 2 * RIM) * scale, (CELL.1 + 2 * RIM) * scale),
            None => size(scale),
        };
        let (w, h) = (w.min(width), h.min(height));
        let (x, y) = if line.is_some() { (0, 0) } else { ((width - w) / 2, (height - h) / 2) };
        let list = &list.list;
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut buffers.fresh) {
                if std::mem::replace(&mut buffers.used, true) {
                    list.ResourceBarrier(&[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                list.ResourceBarrier(&[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffers.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: size(scale).0, Height: size(scale).1, Depth: 1, RowPitch: buffers.pitch },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX { left: 0, top: 0, front: 0, right: w, bottom: h, back: 1 };
            list.CopyTextureRegion(&to, x, y, 0, &from, Some(&part));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at_defaults() -> Menu {
        let values: Vec<String> = ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect();
        Menu { started: values.clone(), values, at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false }
    }

    #[test]
    fn a_change_is_saved_at_once_however_the_game_was_started() {
        let file = std::env::temp_dir().join(format!("victory-menu-test-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&file);
        // SAFETY: no other test in this crate reads this one.
        unsafe { std::env::set_var("VICTORY_MENU_FILE", &file) };
        let mut menu = at_defaults();
        let ambient = ITEMS.iter().position(|i| i.var == "VICTORY_AMBIENT").expect("in the menu");
        menu.change_and_save(ambient, 1);
        let text = std::fs::read_to_string(&file).expect("saved without a save line");
        assert!(text.contains("VICTORY_AMBIENT=0.8"), "{text}");
        assert_eq!(menu.note, "SAVED. APPLIES AT THE NEXT START");
        // Every note fits the box and has its letters.
        for note in [
            menu.note.as_str(),
            "SAVED. ON NOW",
            "SAVED. THE LAUNCHER APPLIES IT AT THE NEXT START",
            "NO FOLDER FOR THE SETTINGS FILE",
            "COULD NOT SAVE THE SETTINGS FILE",
            "SAVED. START THE LAUNCHER AGAIN YOURSELF",
            "SAVED, BUT THE RESTART FAILED",
            "RESET. LAUNCHER DEFAULTS AT THE NEXT START",
        ] {
            assert!(note.len() <= COLUMNS as usize, "{note}");
            assert!(note.bytes().all(|c| glyph(c) != glyph(b'#')), "{note}");
        }
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn every_line_fits_and_every_character_has_a_picture() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false };
        menu.started = menu.values.clone();
        for values in [menu.values.clone(), at_defaults().values] {
            menu.values = values;
            for at in 0..ITEMS.len() + ACTIONS.len() {
                menu.at = at;
                for line in menu.lines() {
                    assert!(line.len() <= COLUMNS as usize, "{line}");
                    for c in line.bytes() {
                        assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                    }
                }
            }
        }
    }

    #[test]
    fn the_link_is_always_right_under_the_note() {
        let mut menu = at_defaults();
        for note in ["", "SAVED"] {
            menu.note = note.to_owned();
            for at in 0..ITEMS.len() + ACTIONS.len() {
                menu.at = at;
                let lines = menu.lines();
                assert_eq!(lines.len(), LINES as usize);
                let n = lines.len();
                assert!(lines[n - 2].starts_with("* = CHANGED") || lines[n - 2] == note, "{}", lines[n - 2]);
                assert_eq!(lines[n - 1], REPO);
            }
        }
    }

    #[test]
    fn values_cycle_both_ways() {
        let mut menu = at_defaults();
        let n = ITEMS[0].values.len();
        for _ in 0..n {
            menu.change(0, 1);
        }
        assert_eq!(menu.values[0], ITEMS[0].values[0].0);
        menu.change(0, -1);
        assert_eq!(menu.values[0], ITEMS[0].values[n - 1].0);
    }

    #[test]
    fn the_restart_clears_every_menu_variable_first() {
        let command = restart_command("C:\\a'b\\run.ps1", "-Scale 1");
        for item in ITEMS {
            assert!(command.contains(&format!("Env:{}", item.var)), "{}: {command}", item.var);
        }
        assert!(command.contains("'C:\\a''b\\run.ps1'"), "{command}");
        assert!(command.contains("-Scale 1"), "{command}");
        let cleared = command.find("Remove-Item").expect("clears");
        let started = command.find("& '").expect("starts");
        assert!(cleared < started, "{command}");
    }
}
