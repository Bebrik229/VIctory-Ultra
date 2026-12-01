//! D3D12 direct command queue priority (`VICTORY_QUEUE_HIGH=1`, opt-in so Direct
//! never starves `VICTORY_RELAY_COPY=1` Copy-queue readbacks) and WDDM process
//! GPU scheduler class (`VICTORY_GPU_PRIO`, default class 4;
//! provenance: Marvisak/VIctory#3921 25ac4c695, 101Leafy, GPL-3.0-or-later).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_QUEUE_PRIORITY_HIGH, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
};

pub(crate) fn drawing_queue() -> i32 {
    let high = std::env::var("VICTORY_QUEUE_HIGH").as_deref() == Ok("1");
    tracing::info!(high, "the drawing queue's priority");
    if high {
        D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
    } else {
        D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0
    }
}

/// Sets the process's class in the card's scheduler once when opted in via `VICTORY_GPU_PRIO=high|above`.
pub(crate) fn process_class() {
    // D3DKMT_SCHEDULINGPRIORITYCLASS: 2 normal, 3 above normal, 4 high (opt-in).
    let class = match std::env::var("VICTORY_GPU_PRIO").as_deref() {
        Ok("high") | Ok("4") => 4,
        Ok("above") | Ok("3") => 3,
        _ => return,
    };
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    type SetClass = unsafe extern "system" fn(*mut core::ffi::c_void, i32) -> i32;
    // SAFETY: `gdi32.dll` is loaded in every graphics process; signature matches WDDM export.
    let status = unsafe {
        let gdi = LoadLibraryA(c"gdi32.dll".as_ptr().cast());
        match GetProcAddress(gdi, c"D3DKMTSetProcessSchedulingPriorityClass".as_ptr().cast()) {
            Some(f) => {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, SetClass>(f)(
                    GetCurrentProcess(),
                    class,
                )
            }
            None => -1,
        }
    };
    tracing::info!(
        class,
        status = format_args!("{status:#x}"),
        "the process's class in the card's scheduler"
    );
}
