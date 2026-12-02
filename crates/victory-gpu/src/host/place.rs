//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    pub(super) from: Option<usize>,
}

impl Placed {
    /// Whether the card copies the bytes the CPU takes out of the source at
    /// submission (out of the list's upload memory), not a host copy that
    /// shaders write.
    pub(super) fn from_upload(&self) -> bool {
        self.from.is_some()
    }

    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU.
#[allow(dead_code)]
pub(super) fn read_by(runs: &[&HostList], mut ranges: Vec<(usize, usize)>) -> bool {
    join_ranges(&mut ranges, []);
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => touches(&ranges, src, src + len),
            Step::Texture(staging) => {
                let (at, len) = staging.memory();
                touches(&ranges, at, at + len)
            }
            &Step::Plane((at, len), _) => touches(&ranges, at, at.saturating_add(len)),
            Step::Host(_, (from, to)) => touches(&ranges, *from, *to),
            Step::Placed(p) => p.from.is_some() && touches(&ranges, p.src, p.src + p.len),
            _ => false,
        })
    })
}

fn enhanced_barriers(host: &Host) -> bool {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

fn buf_barrier(
    resource: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        // SAFETY: a borrowed pointer; the barrier never releases it.
        pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(resource) }),
        Offset: 0,
        Size: u64::MAX,
    }
}

/// Records targeted enhanced buffer barriers onto `list`.
///
/// # Safety
/// An open list; live buffers in `items`.
unsafe fn buffer_barriers(list: &ID3D12GraphicsCommandList7, items: &[D3D12_BUFFER_BARRIER]) {
    if items.is_empty() {
        return;
    }
    // SAFETY: the caller's.
    unsafe {
        list.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: items.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: items.as_ptr(),
            },
        }]);
    }
    crate::list::count_barrier_targeted(items.len() as u64);
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
unsafe fn wait_for_all(host: &Host, list: &super::rec::Rec) {
    // SAFETY: the caller's.
    unsafe {
        if enhanced_barriers(host)
            && let Some(list) = list.list7()
        {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.barriers(&[alias, uav]);
    }
}

/// The host copy of `[src, src + len)` if shaders (or an earlier placed copy
/// in `list`) write it: what it holds at a place in a list is not what title
/// memory holds at submission. Sub-ranges inside `GPU_READONLY` cannot be
/// written by GPU shaders even when they share a large `Shadow` with writable
/// pages.
fn shaders_own(list: &HostList, src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| {
        !s.in_place()
            && ((s.written() && !crate::shadow::is_gpu_readonly_range(src as u64, len as u64))
                || list.has_placed_write(src, len))
    })
}

impl HostList {
    fn has_placed_write(&self, src: usize, len: usize) -> bool {
        if !self.has_placed.load(Ordering::Relaxed) || len == 0 {
            return false;
        }
        let Some(end) = src.checked_add(len) else {
            return false;
        };
        let meet = |a: usize, b: usize, c: usize, d: usize| a < d && c < b;
        for step in self.deferred().copies.iter().rev() {
            match step {
                Step::Placed(p) if meet(p.dst, p.dst + p.len, src, end) => return true,
                &Step::Copy(d, _, n) if d <= src && end <= d + n => return false,
                Step::Run(_) => return false,
                _ => {}
            }
        }
        false
    }

    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place() && !s.read_only()) else {
            return false;
        };
        let own = shaders_own(self, src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        let list7 = (crate::list::native_barriers() && enhanced_barriers(host))
            .then(|| self.list.list7())
            .flatten();
        let sync_or_wait = |specs: &[(&ID3D12Resource, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS)]| unsafe {
            if let Some(l7) = list7 {
                let items: Vec<D3D12_BUFFER_BARRIER> = specs
                    .iter()
                    .map(|&(r, sb, sa, ab, aa)| buf_barrier(r, sb, sa, ab, aa))
                    .collect();
                buffer_barriers(l7, &items);
            } else {
                wait_for_all(host, &self.list);
                self.clear_uav_dirty();
            }
        };
        let mark = super::passtime::begin(
            self.list.raw(),
            super::passtime::Key::Ours(super::passtime::Kind::PlacedCopy),
        );
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between_reused(host, len as u64) else {
                        super::passtime::end(self.list.raw(), mark, 0);
                        return false;
                    };
                    sync_or_wait(&[
                        (
                            &to.buffer,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COMMON,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        ),
                        (
                            &between,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COMMON,
                            D3D12_BARRIER_ACCESS_COPY_DEST,
                        ),
                    ]);
                    unsafe {
                        let cmd = if list7.is_some() { self.list.raw() } else { &self.list };
                        cmd.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        if list7.is_none() {
                            self.list.ResourceBarrier(&[transition(
                                &between,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            )]);
                        }
                    }
                    sync_or_wait(&[
                        (
                            &to.buffer,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                            D3D12_BARRIER_ACCESS_COPY_DEST,
                        ),
                        (
                            &between,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COPY_DEST,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        ),
                    ]);
                    unsafe {
                        let cmd = if list7.is_some() { self.list.raw() } else { &self.list };
                        cmd.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                        if list7.is_none() {
                            self.list.ResourceBarrier(&[transition(
                                &between,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                                D3D12_RESOURCE_STATE_COMMON,
                            )]);
                        }
                    }
                    sync_or_wait(&[
                        (
                            &to.buffer,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_ACCESS_COPY_DEST,
                            D3D12_BARRIER_ACCESS_COMMON,
                        ),
                        (
                            &between,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                            D3D12_BARRIER_ACCESS_COMMON,
                        ),
                    ]);
                } else {
                    sync_or_wait(&[
                        (
                            &to.buffer,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COMMON,
                            D3D12_BARRIER_ACCESS_COPY_DEST,
                        ),
                        (
                            &from.buffer,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_COMMON,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        ),
                    ]);
                    unsafe {
                        let cmd = if list7.is_some() { self.list.raw() } else { &self.list };
                        cmd.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64);
                    };
                    sync_or_wait(&[
                        (
                            &to.buffer,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_ACCESS_COPY_DEST,
                            D3D12_BARRIER_ACCESS_COMMON,
                        ),
                        (
                            &from.buffer,
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE,
                            D3D12_BARRIER_ACCESS_COMMON,
                        ),
                    ]);
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => {
                sync_or_wait(&[(
                    &to.buffer,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                )]);
                unsafe {
                    let cmd = if list7.is_some() { self.list.raw() } else { &self.list };
                    cmd.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
                }
                sync_or_wait(&[(
                    &to.buffer,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_COMMON,
                )]);
            }
            (None, None) => {
                super::passtime::end(self.list.raw(), mark, 0);
                return false;
            }
        }
        super::passtime::end(self.list.raw(), mark, 1);
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written();
        drop(deferred);
        self.has_placed.store(true, Ordering::Relaxed);
        self.changed_something();
        self.changed_ro_tex();
        true
    }

    /// When [`crate::port_rt::on`] is active and an earlier `Step::Placed` in
    /// this list overlaps `[src, src + len)` (without a subsequent CPU
    /// `Step::Copy` or `Step::Run` touching `[src, src + len)`), copies
    /// `[src, src + len)` on the GPU directly from the destination `Shadow` into
    /// 256B-aligned shared scratch at this place in `self.list`, avoiding any
    /// `Step::Fill` behind `Step::Placed` (`SAME_LIST` / `BEHIND_PLACED` stall).
    pub(crate) fn place_fill_from_card(&self, src: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        if !self.has_placed.load(Ordering::Relaxed) || !on() || !crate::port_rt::on() || len == 0 {
            return None;
        }
        let end = src.checked_add(len)?;
        let to = crate::shadow::peek(src as u64, len as u64).filter(|s| !s.in_place() && !s.read_only())?;
        let meet = |a: usize, b: usize, c: usize, d: usize| a < d && c < b;
        let placed_spans = {
            let deferred = self.deferred();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for step in deferred.copies.iter().rev() {
                match step {
                    Step::Placed(p) if meet(p.dst, p.dst + p.len, src, end) => {
                        if !std::sync::Arc::ptr_eq(&p.shadow, &to) {
                            return None;
                        }
                        spans.push((p.dst.max(src), (p.dst + p.len).min(end)));
                    }
                    &Step::Copy(d, _, n) if meet(d, d + n, src, end) => {
                        if spans.is_empty() {
                            return None;
                        }
                        break;
                    }
                    Step::GpuWrite(s, d, n) if meet(*d, *d + *n, src, end) => {
                        if !std::sync::Arc::ptr_eq(s, &to) {
                            return None;
                        }
                    }
                    Step::Run(_) => {
                        if spans.is_empty() {
                            return None;
                        }
                        break;
                    }
                    _ => {}
                }
            }
            if spans.is_empty() {
                return None;
            }
            spans.sort_unstable();
            spans
        };
        // Refresh only the sub-ranges of `[src, end)` NOT written by `Step::Placed`
        // so `p.prepare(true)` never causes a redundant upload over `p.dst..p.dst+p.len`.
        let mut cursor = src;
        for (a, b) in placed_spans {
            if a > cursor {
                to.refresh(self, cursor as u64, (a - cursor) as u64);
            }
            cursor = cursor.max(b);
        }
        if cursor < end {
            to.refresh(self, cursor as u64, (end - cursor) as u64);
        }
        let host = host()?;
        let (cbv_buf, cbv_off, _) = self
            .shared_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc(host, self, len as u64)?;
        // SAFETY: live buffer.
        let gpu = unsafe { cbv_buf.GetGPUVirtualAddress() } + cbv_off;
        let list7 = (crate::list::native_barriers() && enhanced_barriers(host))
            .then(|| self.list.list7())
            .flatten();
        let sync_or_wait = |specs: &[(&ID3D12Resource, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS)]| unsafe {
            if let Some(l7) = list7 {
                let items: Vec<D3D12_BUFFER_BARRIER> = specs
                    .iter()
                    .map(|&(r, sb, sa, ab, aa)| buf_barrier(r, sb, sa, ab, aa))
                    .collect();
                buffer_barriers(l7, &items);
            } else {
                wait_for_all(host, &self.list);
                self.clear_uav_dirty();
            }
        };
        let mark = super::passtime::begin(
            self.list.raw(),
            super::passtime::Key::Ours(super::passtime::Kind::PlacedCopy),
        );
        sync_or_wait(&[
            (
                &cbv_buf,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_COPY_DEST,
            ),
            (
                &to.buffer,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
            ),
        ]);
        // SAFETY: open list, live buffers, `src..end` lies inside `to`.
        unsafe {
            let cmd = if list7.is_some() { self.list.raw() } else { &self.list };
            cmd.CopyBufferRegion(
                &cbv_buf,
                cbv_off,
                &to.buffer,
                to.offset(src as u64),
                len as u64,
            );
            if list7.is_none() {
                self.list.ResourceBarrier(&[
                    transition(&cbv_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                    transition(&to.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                ]);
            }
        }
        sync_or_wait(&[
            (
                &cbv_buf,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_COMMON,
            ),
            (
                &to.buffer,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_ACCESS_COMMON,
            ),
        ]);
        super::passtime::end(self.list.raw(), mark, 1);
        crate::port_rt::count(crate::port_rt::IN_LIST_CBV);
        Some((cbv_buf, gpu))
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(self, src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        let list7 = (crate::list::native_barriers() && enhanced_barriers(host))
            .then(|| self.list.list7())
            .flatten();
        let mark = super::passtime::begin(
            self.list.raw(),
            super::passtime::Key::Ours(super::passtime::Kind::PlacedCopy),
        );
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            if let Some(l7) = list7 {
                buffer_barriers(
                    l7,
                    &[buf_barrier(
                        &from.buffer,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COMMON,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    )],
                );
            } else {
                wait_for_all(host, &self.list);
                self.clear_uav_dirty();
            }
            let cmd = if list7.is_some() { self.list.raw() } else { &self.list };
            cmd.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.barriers(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            if let Some(l7) = list7 {
                buffer_barriers(
                    l7,
                    &[buf_barrier(
                        &from.buffer,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        D3D12_BARRIER_ACCESS_COMMON,
                    )],
                );
            } else {
                wait_for_all(host, &self.list);
                self.clear_uav_dirty();
            }
        }
        super::passtime::end(self.list.raw(), mark, 1);
        Some(between)
    }

    /// Reusable device-local buffer for same-buffer [`HostList::place_copy`],
    /// grown on demand so steady-state frames make zero `uav_buffer` allocations.
    fn between_reused(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let want = super::uav_pool::uav_bucket_size(len.max(1));
        let mut guard = self.place_between.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buf, cap)) = &*guard
            && *cap >= want
        {
            return Some(buf.clone());
        }
        let buffer = super::uav_pool::take_uav(host, want)?;
        name(&buffer, || "reusable bytes between copies".into());
        let old = guard.replace((buffer.clone(), want));
        drop(guard);
        if let Some(old) = old {
            self.deferred().retired_uavs.push(old);
        }
        Some(buffer)
    }

    /// A buffer on the card for this recording alone (returned to `uav_pool`
    /// after `between_common` transitions it back to `COMMON` at list close).
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let size = super::uav_pool::uav_bucket_size(len);
        let buffer = super::uav_pool::take_uav(host, size)?;
        name(&buffer, || "bytes between copies".into());
        self.deferred().between_uavs.push((buffer.clone(), size));
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}

/// (Coder W) `VICTORY_FILL_FROM_PLACED`: 0 off, 1 on, 2 verify.
///
/// A fill of upload memory that reads the destination of a copy at its place earlier in the
/// submission waited for every flight that may write that destination or the copy's source
/// ([`Waits::ForReaders`], `blocked_by`): run-192 had 3-6 ms a frame of such waits, all fills
/// of a few hundred bytes behind copies of the same size. Where the copy takes its source on
/// the CPU (`from`: no flight writes the source), the bytes the destination holds right after
/// the copy are the source's as the copy reads them at submission, whatever the flights put
/// there before. So a fill that reads only bytes that copy wrote, with no step between them
/// writing those bytes or the copy's source (a buffer copy, another copy at its place, a step
/// of ours ends the look), reads the copy's source instead: the same bytes, no wait. With
/// `verify` the fills are left as they are (the wait stands) and, once they are done, the
/// bytes they read are compared with what the other source holds: differing bytes are
/// counted (must be 0).
pub(super) fn fill_from_placed() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_FILL_FROM_PLACED").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("verify") => 2,
        _ => 0,
    })
}

/// [`fill_from_placed`]'s counters since the start: fills redirected (or found redirectable),
/// their bytes, fills compared, bytes that differed.
static FROM_PLACED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

thread_local! {
    /// (verify) The fills to compare once done: (what they read, the copy's source, bytes).
    static TO_CHECK: std::cell::RefCell<Vec<(usize, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Before the submission of `runs` is planned, with flights in the air writing `written`.
pub(super) fn redirect_fills(runs: &[&HostList], written: &[(usize, usize)]) {
    use std::sync::atomic::Ordering::Relaxed;
    let mode = fill_from_placed();
    if mode == 0 || written.is_empty() {
        return;
    }
    let Some(first_placed) = runs.iter().position(|l| l.has_placed.load(Relaxed)) else {
        return;
    };
    // Copies at their place seen so far whose bytes are known at submission: (dst, src, len).
    let mut known: Vec<(usize, usize, usize)> = Vec::new();
    let meets = |a: usize, b: usize, c: usize, d: usize| a < d && c < b;
    for list in &runs[first_placed..] {
        let mut deferred = list.deferred();
        for step in deferred.copies.iter_mut() {
            // What title memory this step writes, if any.
            let wrote = match step {
                Step::Run(_) => {
                    known.clear();
                    continue;
                }
                &mut Step::Copy(dst, _, len) => Some((dst, len)),
                Step::Placed(p) => {
                    let w = (p.dst, p.len);
                    // (A newer one over the same bytes stands from here.)
                    known.retain(|&(d, s, l)| !meets(d, d + l, w.0, w.0 + w.1) && !meets(s, s + l, w.0, w.0 + w.1));
                    if p.from.is_some() && !matches!(p.waits(written), Waits::Yes) {
                        known.push((p.dst, p.src, p.len));
                    }
                    continue;
                }
                Step::Fill(_, src, len, _) => {
                    let (at, n) = (*src, *len);
                    if let Some(&(d, s, _)) = known.iter().rev().find(|&&(d, _, l)| d <= at && at + n <= d + l) {
                        let from = s + (at - d);
                        FROM_PLACED[0].fetch_add(1, Relaxed);
                        FROM_PLACED[1].fetch_add(n as u64, Relaxed);
                        if mode == 1 {
                            *src = from;
                        } else {
                            TO_CHECK.with_borrow_mut(|c| c.push((at, from, n)));
                        }
                    }
                    None
                }
                _ => None,
            };
            if let Some((w, n)) = wrote {
                known.retain(|&(d, s, l)| !meets(d, d + l, w, w + n) && !meets(s, s + l, w, w + n));
            }
        }
    }
}

/// (verify) After the submission's fills are done: what they read against the copies' sources.
pub(super) fn check_fills() {
    use std::sync::atomic::Ordering::Relaxed;
    let checks = TO_CHECK.with_borrow_mut(std::mem::take);
    for (read, other, n) in checks {
        let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
        let _ = (read_into(read as *const u8, &mut a), read_into(other as *const u8, &mut b));
        FROM_PLACED[2].fetch_add(1, Relaxed);
        let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count() as u64;
        if differ > 0 {
            FROM_PLACED[3].fetch_add(differ, Relaxed);
            tracing::warn!(at = format_args!("{read:#x}"), other = format_args!("{other:#x}"), n, differ, "fill from a placed copy's source: bytes differ");
        }
    }
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_none_or(|t| t.elapsed().as_secs() >= 5) {
        *last = Some(std::time::Instant::now());
        tracing::info!(
            "fills from a placed copy's source (VICTORY_FILL_FROM_PLACED={}), since the start: {} fills {} bytes {}; compared {}; MUST BE 0: bytes that differ {}",
            ["0", "1", "verify"][fill_from_placed() as usize],
            FROM_PLACED[0].load(Relaxed),
            FROM_PLACED[1].load(Relaxed),
            if fill_from_placed() == 1 { "read from the source instead (no wait)" } else { "would be" },
            FROM_PLACED[2].load(Relaxed),
            FROM_PLACED[3].load(Relaxed),
        );
    }
}
