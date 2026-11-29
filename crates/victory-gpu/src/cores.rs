//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// Full group-0 CPU set record: `(id, efficiency_class, core_index, logical_processor_index)`.
fn cpu_set_records() -> Vec<(u32, u8, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.CoreIndex, set.LogicalProcessorIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster) and its core (which two of them may share).
fn cpu_sets() -> Vec<(u32, u8, u8)> {
    cpu_set_records().into_iter().map(|(id, eff, core, _)| (id, eff, core)).collect()
}

/// The bytes of the last-level cache each processor set of group 0 shares,
/// and that cache's processors (a mask: which cache it is), by set id (none
/// known: empty).
fn l3_of_sets() -> Vec<(u32, u32, u64)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GetSystemCpuSetInformation, RelationCache, SYSTEM_CPU_SET_INFORMATION,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // The largest cache of each logical processor of group 0, by its index.
    let mut by_processor = [(0u32, 0u64); 64];
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()) };
        if info.Size == 0 {
            break;
        }
        if info.Relationship == RelationCache {
            // SAFETY: a cache record (asked for), with at least its first group mask.
            let cache = unsafe { &info.Anonymous.Cache };
            let mask = unsafe { cache.Anonymous.GroupMask };
            if mask.Group == 0 {
                for (p, largest) in by_processor.iter_mut().enumerate() {
                    if mask.Mask >> p & 1 != 0 && cache.CacheSize > largest.0 {
                        *largest = (cache.CacheSize, mask.Mask as u64);
                    }
                }
            }
        }
        at += info.Size as usize;
    }
    // Processor indices to set ids.
    let mut bytes = 0u32;
    // SAFETY: as for `cpu_sets`.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sizes = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 && let Some(&(size, cache)) = by_processor.get(set.LogicalProcessorIndex as usize) {
            sizes.push((set.Id, size, cache));
        }
        at += info.Size as usize;
    }
    sizes
}

/// Whether the cores of the largest last-level cache count as the fast
/// ones where all cores are of one class (`VICTORY_CACHE_CORES=0`: not).
/// On a processor with two core complexes of which one has the stacked cache
/// (Ryzen 7900X3D, 7950X3D, 9900X3D, 9950X3D) every core reports the same
/// efficiency class, so nothing was asked for: our threads ran on either
/// complex. Their work (compares, hashes, copies of tens of megabytes a
/// frame) is the kind the larger cache serves. Nothing changes on a processor
/// whose caches are all alike, or with two kinds of cores.
fn cache_cores() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CACHE_CORES") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CACHE_CORES").is_none_or(|v| v != "0"))
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_by_class(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets on the largest last-level cache (`l3`: bytes by set id), if
/// another one is smaller and the largest serves at least eight sets.
fn fast_by_cache(sets: &[(u32, u8, u8)], l3: &[(u32, u32, u64)]) -> Vec<u32> {
    let size = |id: u32| l3.iter().find(|s| s.0 == id).map_or(0, |s| s.1);
    let sizes: Vec<u32> = sets.iter().map(|s| size(s.0)).collect();
    let (Some(&most), Some(&least)) = (sizes.iter().max(), sizes.iter().min()) else {
        return Vec::new();
    };
    if least == 0 || least == most {
        return Vec::new();
    }
    let fast: Vec<u32> = sets.iter().filter(|s| size(s.0) == most).map(|s| s.0).collect();
    if fast.len() < 8 { Vec::new() } else { fast }
}

/// `VICTORY_SPLIT_CCDS` (g6-vt3): on a processor of one core class whose
/// last-level caches are alike, two or more of them (Ryzen 5900X, 5950X,
/// 7900X, 7950X: two complexes of 6 or 8 cores), where nothing above picks
/// cores: 1: our threads that ask keep to the first cache's cores; 2: and
/// every thread that does not ask (the title's, the driver's) to the
/// others'. The title is written for about seven cores and our threads
/// share tens of megabytes a frame, so each side keeps a cache of its own
/// and nobody's work is moved between complexes. 0 (the default): nothing.
/// With `VICTORY_AB` the switch flips between off and the level asked (2 if
/// none). Not with `VICTORY_LANE_CORE`, whose core may be on either side.
fn split() -> u32 {
    static LEVEL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let level = *LEVEL.get_or_init(|| std::env::var("VICTORY_SPLIT_CCDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPLIT_CCDS") {
        return if on { if level == 0 { 2 } else { level } } else { 0 };
    }
    level
}

/// The sets of the first last-level cache and those of all the others,
/// where there are two or more caches alike of at least six sets each.
fn halves(sets: &[(u32, u8, u8)], l3: &[(u32, u32, u64)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let cache = |id: u32| l3.iter().find(|s| s.0 == id).map(|s| (s.1, s.2));
    let mut caches: Vec<(u32, u64)> = sets.iter().filter_map(|s| cache(s.0)).collect();
    caches.sort_unstable_by_key(|c| c.1);
    caches.dedup();
    if caches.len() < 2 || caches.iter().any(|c| c.0 == 0 || c.0 != caches[0].0) {
        return None;
    }
    let first = caches[0].1;
    let (ours, title): (Vec<u32>, Vec<u32>) =
        sets.iter().map(|s| s.0).partition(|&id| cache(id).is_some_and(|c| c.1 == first));
    (ours.len() >= 6 && title.len() >= 6).then_some((ours, title))
}

/// The processor caches, read once.
fn l3() -> &'static [(u32, u32, u64)] {
    static L3: std::sync::OnceLock<Vec<(u32, u32, u64)>> = std::sync::OnceLock::new();
    L3.get_or_init(l3_of_sets)
}

/// Primary logical processor of each distinct physical core when SMT is
/// present on a homogeneous single-CCD CPU (e.g. 6C/12T Ryzen 5 5600 or
/// 8C/16T Ryzen 7 7800X3D with unified 96 MB 3D V-Cache). Returns empty if
/// every set already sits on a distinct physical core (no SMT siblings).
fn fast_by_physical(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let mut seen_cores = Vec::new();
    let mut primary = Vec::new();
    for &(id, _, core) in sets {
        if !seen_cores.contains(&core) {
            seen_cores.push(core);
            primary.push(id);
        }
    }
    if primary.len() < 2 || primary.len() == sets.len() {
        Vec::new()
    } else {
        primary
    }
}

fn physical_core_count_from(sets: &[(u32, u8, u8)]) -> usize {
    let mut cores: Vec<u8> = sets.iter().map(|s| s.2).collect();
    cores.sort_unstable();
    cores.dedup();
    cores.len()
}

/// Number of distinct physical cores in group 0 (e.g. 8 on 7800X3D).
pub(crate) fn physical_core_count() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| physical_core_count_from(&cpu_sets()).max(1))
}

/// The fast sets: those of the fastest class if there are slower ones, else
/// those of the largest cache ([`cache_cores`]), else the first cache's
/// ([`split`]), else all sets when [`lane_core`] reserves one physical core
/// for `victory-submit` while keeping BOTH SMT threads open on all remaining
/// physical cores (preventing SMT starvation on 8C/16T 7800X3D).
/// `now`: as things are at this moment (else whether there could be any, for
/// threads to ask at all).
fn fast_sets_with_lane(sets: &[(u32, u8, u8)], now: bool, lane_on: bool) -> Vec<u32> {
    let by_class = fast_by_class(sets);
    if !by_class.is_empty() {
        return by_class;
    }
    if !now || cache_cores() {
        let by_cache = fast_by_cache(sets, l3());
        if !by_cache.is_empty() {
            return by_cache;
        }
    }
    if !now || split() >= 1 {
        if let Some((ours, _)) = halves(sets, l3()) {
            return ours;
        }
    }
    if (!now || lane_on) && one_core(sets).is_some() {
        return sets.iter().map(|s| s.0).collect();
    }
    Vec::new()
}

fn fast_sets(sets: &[(u32, u8, u8)], now: bool) -> Vec<u32> {
    fast_sets_with_lane(sets, now, if now { lane_core() } else { true })
}

fn fast_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    fast_sets(sets, true)
}

/// Primary `(cpu_set_id, logical_processor_index)` for each distinct physical
/// core eligible for title main threads: prefers the fastest class or largest
/// cache when heterogeneous, keeps strictly one primary logical processor per
/// physical core for `SetThreadIdealProcessorEx`, and excludes `victory-submit`'s
/// reserved core when `reserve_lane` (`VICTORY_LANE_CORE`) is enabled.
fn title_physical_cores_from(
    records: &[(u32, u8, u8, u8)],
    l3: &[(u32, u32, u64)],
    reserve_lane: bool,
) -> Vec<(u32, u8)> {
    let sets: Vec<(u32, u8, u8)> = records.iter().map(|&(id, eff, core, _)| (id, eff, core)).collect();
    let preferred: Vec<u32> = {
        let by_class = fast_by_class(&sets);
        if !by_class.is_empty() {
            by_class
        } else {
            let by_cache = fast_by_cache(&sets, l3);
            if !by_cache.is_empty() {
                by_cache
            } else {
                sets.iter().map(|s| s.0).collect()
            }
        }
    };
    let reserved_own = if reserve_lane {
        one_core(&sets).map(|(own, _)| own).unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut seen_cores = Vec::new();
    let mut out = Vec::new();
    for &(id, _, core, lp) in records {
        if !preferred.contains(&id) || reserved_own.contains(&id) {
            continue;
        }
        if !seen_cores.contains(&core) {
            seen_cores.push(core);
            out.push((id, lp));
        }
    }
    out
}

/// All CPU set IDs (including SMT sibling threads!) on the physical cores
/// eligible for title and helper threads, excluding only `victory-submit`'s
/// reserved core when `reserve_lane` is enabled. Keeping both SMT threads in
/// the allowed CPU-set mask prevents `AboveNormal` worker bursts from starving
/// title threads on 8C/16T X3D CPUs while `SetThreadIdealProcessorEx` still
/// spreads title threads across distinct physical cores.
fn title_all_cpu_sets_from(
    records: &[(u32, u8, u8, u8)],
    l3: &[(u32, u32, u64)],
    reserve_lane: bool,
) -> Vec<u32> {
    let sets: Vec<(u32, u8, u8)> = records.iter().map(|&(id, eff, core, _)| (id, eff, core)).collect();
    let preferred: Vec<u32> = {
        let by_class = fast_by_class(&sets);
        if !by_class.is_empty() {
            by_class
        } else {
            let by_cache = fast_by_cache(&sets, l3);
            if !by_cache.is_empty() {
                by_cache
            } else {
                sets.iter().map(|s| s.0).collect()
            }
        }
    };
    let reserved_own = if reserve_lane {
        one_core(&sets).map(|(own, _)| own).unwrap_or_default()
    } else {
        Vec::new()
    };
    records
        .iter()
        .filter(|&&(id, _, _, _)| preferred.contains(&id) && !reserved_own.contains(&id))
        .map(|&(id, _, _, _)| id)
        .collect()
}

/// SMT sibling logical processor indices (second thread of each eligible
/// physical core, falling back to primary if non-SMT) so `victory-list-*`
/// workers pair onto the SMT sibling of each physical core (`LP 1,3,5,7,9,11,13`
/// on 7800X3D) while title threads prefer the primary LPs (`LP 0,2,4,6,8,10,12`),
/// sharing each Zen 4 core's 1 MB L2 + unified 96 MB 3D V-Cache.
fn worker_smt_lps_from(
    records: &[(u32, u8, u8, u8)],
    l3: &[(u32, u32, u64)],
    reserve_lane: bool,
) -> Vec<u8> {
    let allowed = title_all_cpu_sets_from(records, l3, reserve_lane);
    let mut by_core: Vec<(u8, Vec<u8>)> = Vec::new();
    for &(id, _, core, lp) in records {
        if !allowed.contains(&id) {
            continue;
        }
        match by_core.iter_mut().find(|(c, _)| *c == core) {
            Some((_, lps)) => lps.push(lp),
            None => by_core.push((core, vec![lp])),
        }
    }
    by_core
        .into_iter()
        .map(|(_, lps)| lps.get(1).copied().unwrap_or(lps[0]))
        .collect()
}

/// Cached `(cpu_set_id, logical_processor_index)` for each distinct physical
/// core available to title threads (one primary thread per physical core for
/// ideal-processor steering, respecting `VICTORY_LANE_CORE`).
pub fn title_physical_cores() -> &'static [(u32, u8)] {
    static CORES: std::sync::OnceLock<Vec<(u32, u8)>> = std::sync::OnceLock::new();
    CORES.get_or_init(|| {
        let records = cpu_set_records();
        let l3 = if cache_cores() { l3_of_sets() } else { Vec::new() };
        title_physical_cores_from(&records, &l3, lane_core())
    })
}

/// Cached CPU set IDs (both SMT threads of every non-reserved title/helper
/// physical core; zero heap allocation per guest affinity call).
pub fn title_cpu_set_ids() -> &'static [u32] {
    static IDS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        let records = cpu_set_records();
        let l3 = if cache_cores() { l3_of_sets() } else { Vec::new() };
        title_all_cpu_sets_from(&records, &l3, lane_core())
    })
}

/// Steers background worker `slot` (`victory-list-*`) to prefer the SMT sibling
/// logical processor of physical core `slot % cores` (`LP 1,3,5,7,9,11,13` on
/// 7800X3D), pairing cleanly with title threads on `LP 0,2,4,6,8,10,12`.
pub(crate) fn steer_worker_smt_sibling(slot: usize) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadIdealProcessor};
    static LPS: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let lps = LPS.get_or_init(|| {
        let records = cpu_set_records();
        let l3 = if cache_cores() { l3_of_sets() } else { Vec::new() };
        worker_smt_lps_from(&records, &l3, lane_core())
    });
    if lps.is_empty() {
        return;
    }
    let lp = u32::from(lps[slot % lps.len()]);
    // SAFETY: current thread handle and valid group-0 processor index.
    unsafe {
        let _ = SetThreadIdealProcessor(GetCurrentThread(), lp);
    }
}

/// The sets of one fast core of the last, and all the others, for
/// [`lane_core`]; `None` with fewer than six fast cores.
fn one_core(sets: &[(u32, u8, u8)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let best = sets.iter().map(|c| c.1).max()?;
    let mut cores: Vec<u8> = sets.iter().filter(|c| c.1 == best).map(|c| c.2).collect();
    cores.sort_unstable();
    cores.dedup();
    let core = *cores.last().filter(|_| cores.len() >= 6)?;
    let of = |own: bool| sets.iter().filter(|c| (c.2 == core) == own).map(|c| c.0).collect();
    Some((of(true), of(false)))
}

/// Whether the submitting thread has a fast core to itself, as far as this
/// process goes (`VICTORY_LANE_CORE=1`; default ON when >= 8 physical cores
/// exist so 7 console cores map to 7 physical cores + 1 dedicated submit core):
/// nothing else of it runs on the core's two threads.
fn lane_core() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LANE_CORE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_LANE_CORE").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => physical_core_count() >= 8,
    })
}

/// Threads that asked: a handle of each, and whether it is the submitting one.
static ASKED: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());

/// What the threads of the process, and those that asked, are told now
/// ([`lane_core`], which may have changed).
pub(crate) fn settle() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets, SetThreadSelectedCpuSets};
    if stage() == 0 {
        return;
    }
    let sets = cpu_sets();
    let fast = fast_of(&sets);
    let one = one_core(&sets).filter(|_| lane_core());
    // [`split`] 2: what does not ask goes to the other caches' cores.
    let title_half = (one.is_none() && split() >= 2 && fast_by_class(&sets).is_empty() && !fast.is_empty())
        .then(|| halves(&sets, l3()).map(|h| h.1))
        .flatten()
        .unwrap_or_default();
    let others: &[u32] = one.as_ref().map_or(&title_half, |o| &o.1);
    let null = std::ptr::null::<u32>();
    // SAFETY: our own process and the system's own set ids (none: all).
    unsafe {
        let at = if others.is_empty() { null } else { others.as_ptr() };
        SetProcessDefaultCpuSets(GetCurrentProcess(), at, others.len() as u32);
    }
    let helpers: Vec<u32> = match &one {
        Some((own, _)) => fast.iter().copied().filter(|id| !own.contains(id)).collect(),
        None => fast.clone(),
    };
    for &(thread, lane) in ASKED.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let sets = match &one {
            Some((own, _)) if lane => own,
            _ => &helpers,
        };
        // SAFETY: a handle kept open, and the system's own set ids (none: cleared).
        let at = if sets.is_empty() { null } else { sets.as_ptr() };
        unsafe { SetThreadSelectedCpuSets(thread as _, at, sets.len() as u32) };
    }
    tracing::info!(on = one.is_some(), core = ?one.as_ref().map(|o| &o.0), "the submitting thread has a core of its own (VICTORY_LANE_CORE)");
    let by_class = !fast_by_class(&sets).is_empty();
    let by_physical = !by_class && !fast.is_empty() && fast == fast_by_physical(&sets);
    tracing::info!(
        fast = fast.len(),
        of = sets.len(),
        by_cache = !by_class && !by_physical && !fast.is_empty(),
        by_physical,
        threads = ASKED.lock().unwrap_or_else(|e| e.into_inner()).len(),
        split = split(),
        title = title_half.len(),
        "our threads' processors (VICTORY_CACHE_CORES, VICTORY_SPLIT_CCDS)"
    );
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, THREAD_SET_LIMITED_INFORMATION,
    };
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        // (whether there can be fast sets at all: `VICTORY_CACHE_CORES` may
        // change while the title runs, and `settle` follows it)
        (fast_sets(&sets, false), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread; the handle stays open.
    let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
    if thread.is_null() {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
        return;
    }
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, what == "victory-submit"));
    settle();
    tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `VICTORY_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        self.set(helpers_raised());
    }

    fn set(&mut self, on: bool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_by_class(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]), [256, 257]);
        assert!(fast_by_class(&[(256, 0, 0), (257, 0, 1)]).is_empty());
        assert!(one_core(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]).is_none());
        let eight: Vec<(u32, u8, u8)> = (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        let (own, others) = one_core(&eight).unwrap();
        assert_eq!((own, others.len()), (vec![14, 15], 22));
        assert!(fast_by_class(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn a_helper_runs_above_normal_while_the_switch_is_on() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_LOWEST,
            THREAD_PRIORITY_NORMAL,
        };
        std::thread::spawn(|| {
            // SAFETY: this thread's own priority, here and below.
            let now = || unsafe { GetThreadPriority(GetCurrentThread()) };
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
            // (`VICTORY_HELPER_PRIORITY` is not set in tests: on.)
            let mut priority = Priority::new();
            assert_eq!(now(), THREAD_PRIORITY_ABOVE_NORMAL);
            priority.set(false);
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
            // The system is asked only when the switch has changed.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
            priority.set(false);
            assert_eq!(now(), THREAD_PRIORITY_LOWEST);
            priority.set(true);
            assert_eq!(now(), THREAD_PRIORITY_ABOVE_NORMAL);
            priority.keep();
            assert_eq!(now(), THREAD_PRIORITY_ABOVE_NORMAL);
        })
        .join()
        .unwrap();
    }

    const MB: u32 = 1 << 20;

    /// `n` sets of one class, two to a core, from id 256.
    fn alike(n: u32) -> Vec<(u32, u8, u8)> {
        (0..n).map(|i| (256 + i, 0, (i / 2) as u8)).collect()
    }

    #[test]
    fn the_largest_cache_is_fast_only_where_the_caches_differ() {
        // Two complexes, one with the stacked cache (9950X3D: 16 sets each).
        let sets = alike(32);
        let l3: Vec<(u32, u32, u64)> = (0..32).map(|i| (256 + i, if i < 16 { 96 * MB } else { 32 * MB }, 1 + (i / 16) as u64)).collect();
        assert_eq!(fast_by_cache(&sets, &l3), (256..272).collect::<Vec<_>>());
        // The stacked cache on the second complex: that one.
        let flipped: Vec<(u32, u32, u64)> = (0..32).map(|i| (256 + i, if i < 16 { 32 * MB } else { 96 * MB }, 1 + (i / 16) as u64)).collect();
        assert_eq!(fast_by_cache(&sets, &flipped), (272..288).collect::<Vec<_>>());
        // Two complexes alike (9950X): nothing.
        let even: Vec<(u32, u32, u64)> = (0..32).map(|i| (256 + i, 32 * MB, 1 + (i / 16) as u64)).collect();
        assert!(fast_by_cache(&sets, &even).is_empty());
        // One complex (7800X3D, 9800X3D): nothing.
        let one: Vec<(u32, u32, u64)> = (0..16).map(|i| (256 + i, 96 * MB, 1)).collect();
        assert!(fast_by_cache(&alike(16), &one).is_empty());
        // Caches not known: nothing.
        assert!(fast_by_cache(&sets, &[]).is_empty());
        assert!(fast_by_cache(&sets, &l3[..16]).is_empty());
        // A larger cache of under eight sets: nothing.
        let few: Vec<(u32, u32, u64)> = (0..32).map(|i| (256 + i, if i < 4 { 64 * MB } else { 32 * MB }, 1 + (i / 16) as u64)).collect();
        assert!(fast_by_cache(&sets, &few).is_empty());
    }

    #[test]
    fn alike_caches_split_into_ours_and_the_titles() {
        // Two complexes alike (5950X: 16 sets each): the first is ours.
        let sets = alike(32);
        let even: Vec<(u32, u32, u64)> = (0..32).map(|i| (256 + i, 32 * MB, 0xffff << (16 * (i / 16)))).collect();
        let (ours, title) = halves(&sets, &even).unwrap();
        assert_eq!((ours, title), ((256..272).collect::<Vec<_>>(), (272..288).collect::<Vec<_>>()));
        // One complex, or caches that differ, or not known: no halves.
        let one: Vec<(u32, u32, u64)> = (0..16).map(|i| (256 + i, 32 * MB, 0xffff)).collect();
        assert!(halves(&alike(16), &one).is_none());
        let stacked: Vec<(u32, u32, u64)> = (0..32).map(|i| (256 + i, if i < 16 { 96 * MB } else { 32 * MB }, 0xffff << (16 * (i / 16)))).collect();
        assert!(halves(&sets, &stacked).is_none());
        assert!(halves(&sets, &[]).is_none());
    }

    #[test]
    fn two_kinds_of_cores_still_go_by_their_class() {
        // Eight fast cores (two sets each) and eight slow ones, the caches
        // told to differ too: the class decides, whatever the caches say.
        let sets: Vec<(u32, u8, u8)> =
            (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        assert_eq!(fast_sets(&sets, true), (0..16).collect::<Vec<_>>());
        assert_eq!(fast_sets(&sets, false), (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn single_ccd_smt_cpus_select_distinct_physical_cores() {
        let ryzen_5600 = alike(12);
        assert_eq!(fast_by_physical(&ryzen_5600), [256, 258, 260, 262, 264, 266]);
        assert!(fast_sets_with_lane(&ryzen_5600, true, false).is_empty());

        // Ryzen 7 7800X3D: 8C/16T single CCD 96 MB unified 3D V-Cache:
        // with VICTORY_LANE_CORE=1, all 16 SMT sets participate so `one_core`
        // reserves [270, 271] for `victory-submit` while keeping all 14 SMT
        // threads [256..270] open to title & helper threads (zero starvation).
        let ryzen_7800x3d = alike(16);
        assert_eq!(
            fast_sets_with_lane(&ryzen_7800x3d, true, true),
            (256..272).collect::<Vec<_>>()
        );
        assert_eq!(physical_core_count_from(&ryzen_7800x3d), 8);

        let non_smt: Vec<(u32, u8, u8)> = (0..6).map(|i| (256 + i, 0, i as u8)).collect();
        assert!(fast_by_physical(&non_smt).is_empty());

        let records_7800x3d: Vec<(u32, u8, u8, u8)> =
            (0..16).map(|i| (256 + i, 0, (i / 2) as u8, i as u8)).collect();
        let l3_7800x3d: Vec<(u32, u32, u64)> = (0..16).map(|i| (256 + i, 96 * MB, 0xffff)).collect();
        assert_eq!(
            title_physical_cores_from(&records_7800x3d, &l3_7800x3d, true),
            [
                (256, 0),
                (258, 2),
                (260, 4),
                (262, 6),
                (264, 8),
                (266, 10),
                (268, 12)
            ]
        );
        assert_eq!(
            title_all_cpu_sets_from(&records_7800x3d, &l3_7800x3d, true),
            (256..270).collect::<Vec<_>>()
        );
        assert_eq!(
            worker_smt_lps_from(&records_7800x3d, &l3_7800x3d, true),
            vec![1, 3, 5, 7, 9, 11, 13]
        );
    }
}
