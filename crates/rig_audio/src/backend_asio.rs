//! Pure-Rust Native 64-bit Windows ASIO Host (`IASIO` COM interface â€” zero Steinberg C++ SDK).
//!
//! Enables ultra-low-latency full-duplex live guitar processing directly on hardware ASIO drivers
//! (e.g. **Arturia MiniFuse ASIO Driver**, Focusrite, RME, FL Studio ASIO, ASIO4ALL) with:
//! - Single synchronized full-duplex callback (`0` samples ring-buffer latency!)
//! - Selectable hardware buffer sizes (`32 / 64 / 128 / 256 / 512`, `Auto` = lowest safe latency)
//! - Hardware `outputReady()` optimization for minimum output DMA latency
//! - 1-click native ASIO Control Panel launcher (`IASIO::controlPanel`)
//! - Live hardware input/output latency query (`IASIO::getLatencies`)
//! - Strict zero-allocation real-time `bufferSwitch` callback and zero-panic error handling.

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::ffi::{c_char, c_void, CStr};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use crate::runner::StandaloneDspRunner;
use rig_state::{BufferSizePref, InputChannelMode};

// ============================================================================
// Minimal Win32 COM & Registry FFI (links built-in ole32.dll & advapi32.dll)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

type Hkey = *mut c_void;
const HKEY_LOCAL_MACHINE: Hkey = 0x8000_0002usize as Hkey;
const KEY_READ: u32 = 0x0002_0019;
const COINIT_APARTMENTTHREADED: u32 = 0x2;
const CLSCTX_INPROC_SERVER: u32 = 0x1;
const REG_SZ: u32 = 1;

#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> i32;
    fn CLSIDFromString(lpsz: *const u16, pclsid: *mut Guid) -> i32;
    fn CoCreateInstance(
        rclsid: *const Guid,
        punk_outer: *mut c_void,
        dw_cls_context: u32,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> i32;
}

#[link(name = "advapi32")]
extern "system" {
    fn RegOpenKeyExW(
        hkey: Hkey,
        sub_key: *const u16,
        options: u32,
        sam_desired: u32,
        phk_result: *mut Hkey,
    ) -> i32;
    fn RegEnumKeyExW(
        hkey: Hkey,
        index: u32,
        name: *mut u16,
        lpcch_name: *mut u32,
        reserved: *mut u32,
        class: *mut u16,
        lpcch_class: *mut u32,
        last_write_time: *mut u64,
    ) -> i32;
    fn RegQueryValueExW(
        hkey: Hkey,
        value_name: *const u16,
        reserved: *mut u32,
        val_type: *mut u32,
        data: *mut u8,
        lpcb_data: *mut u32,
    ) -> i32;
    fn RegCloseKey(hkey: Hkey) -> i32;
}

fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn ensure_com_sta() {
    unsafe {
        // S_OK (0), S_FALSE (1), or RPC_E_CHANGED_MODE are all safe to proceed.
        let _ = CoInitializeEx(null_mut(), COINIT_APARTMENTTHREADED);
    }
}

// ============================================================================
// Steinberg ASIO 2.3 Binary ABI (Windows x64 `#pragma pack(4)`)
// ============================================================================

const ASE_OK: i32 = 0;
const ASE_SUCCESS: i32 = 0x3F48_47A0;

// ASIO sample types
const ASIOST_INT16_LSB: i32 = 16;
const ASIOST_INT24_LSB: i32 = 17;
const ASIOST_INT32_LSB: i32 = 18;
const ASIOST_FLOAT32_LSB: i32 = 19;
const ASIOST_FLOAT64_LSB: i32 = 20;
const ASIOST_INT32_LSB16: i32 = 24;
const ASIOST_INT32_LSB18: i32 = 25;
const ASIOST_INT32_LSB20: i32 = 26;
const ASIOST_INT32_LSB24: i32 = 27;

// ASIO message selectors
const K_ASIO_SELECTOR_SUPPORTED: i32 = 1;
const K_ASIO_ENGINE_VERSION: i32 = 2;
const K_ASIO_RESET_REQUEST: i32 = 3;
const K_ASIO_BUFFER_SIZE_CHANGE: i32 = 4;
const K_ASIO_RESYNC_REQUEST: i32 = 5;
const K_ASIO_LATENCIES_CHANGED: i32 = 6;
const K_ASIO_SUPPORTS_TIME_INFO: i32 = 7;

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct AsioChannelInfo {
    channel: i32,
    is_input: i32,
    is_active: i32,
    channel_group: i32,
    sample_type: i32,
    name: [u8; 32],
}

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct AsioBufferInfo {
    is_input: i32,
    channel_num: i32,
    buffers: [*mut c_void; 2],
}

#[repr(C)]
struct AsioCallbacks {
    buffer_switch: extern "C" fn(double_buffer_index: i32, direct_process: i32),
    sample_rate_did_change: extern "C" fn(s_rate: f64),
    asio_message:
        extern "C" fn(selector: i32, value: i32, message: *mut c_void, opt: *mut f64) -> i32,
    buffer_switch_time_info: extern "C" fn(
        params: *mut c_void,
        double_buffer_index: i32,
        direct_process: i32,
    ) -> *mut c_void,
}

#[repr(C)]
struct IAsioVtbl {
    query_interface: extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    init: extern "system" fn(*mut c_void, *mut c_void) -> i32,
    get_driver_name: extern "system" fn(*mut c_void, *mut c_char),
    get_driver_version: extern "system" fn(*mut c_void) -> i32,
    get_error_message: extern "system" fn(*mut c_void, *mut c_char),
    start: extern "system" fn(*mut c_void) -> i32,
    stop: extern "system" fn(*mut c_void) -> i32,
    get_channels: extern "system" fn(*mut c_void, *mut i32, *mut i32) -> i32,
    get_latencies: extern "system" fn(*mut c_void, *mut i32, *mut i32) -> i32,
    get_buffer_size: extern "system" fn(*mut c_void, *mut i32, *mut i32, *mut i32, *mut i32) -> i32,
    can_sample_rate: extern "system" fn(*mut c_void, f64) -> i32,
    get_sample_rate: extern "system" fn(*mut c_void, *mut f64) -> i32,
    set_sample_rate: extern "system" fn(*mut c_void, f64) -> i32,
    get_clock_sources: extern "system" fn(*mut c_void, *mut c_void, *mut i32) -> i32,
    set_clock_source: extern "system" fn(*mut c_void, i32) -> i32,
    get_sample_position: extern "system" fn(*mut c_void, *mut i64, *mut i64) -> i32,
    get_channel_info: extern "system" fn(*mut c_void, *mut AsioChannelInfo) -> i32,
    create_buffers:
        extern "system" fn(*mut c_void, *mut AsioBufferInfo, i32, i32, *const AsioCallbacks) -> i32,
    dispose_buffers: extern "system" fn(*mut c_void) -> i32,
    control_panel: extern "system" fn(*mut c_void) -> i32,
    future: extern "system" fn(*mut c_void, i32, *mut c_void) -> i32,
    output_ready: extern "system" fn(*mut c_void) -> i32,
}

#[inline]
unsafe fn vtbl(ptr: *mut c_void) -> &'static IAsioVtbl {
    &*(*(ptr as *const *const IAsioVtbl))
}

// ============================================================================
// Driver Enumeration
// ============================================================================

/// Registered Windows ASIO driver entry from `HKLM\SOFTWARE\ASIO`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsioDriverEntry {
    pub name: String,
    pub clsid: String,
}

/// Enumerate all installed 64-bit ASIO drivers cleanly from `HKLM\SOFTWARE\ASIO`. Never panics.
pub fn enumerate_asio_drivers() -> Vec<AsioDriverEntry> {
    let mut out = Vec::new();
    let root_path = to_wide_null("SOFTWARE\\ASIO");
    let mut root_key: Hkey = null_mut();
    let rc = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            root_path.as_ptr(),
            0,
            KEY_READ,
            &mut root_key,
        )
    };
    if rc != 0 || root_key.is_null() {
        return out;
    }

    let mut idx = 0_u32;
    let mut name_buf = [0_u16; 256];
    let clsid_val_name = to_wide_null("CLSID");

    loop {
        let mut name_len = name_buf.len() as u32;
        let enum_rc = unsafe {
            RegEnumKeyExW(
                root_key,
                idx,
                name_buf.as_mut_ptr(),
                &mut name_len,
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
            )
        };
        if enum_rc != 0 {
            break;
        }
        idx += 1;
        let driver_name = String::from_utf16_lossy(&name_buf[..name_len as usize]);
        let sub_path = to_wide_null(&driver_name);
        let mut sub_key: Hkey = null_mut();
        if unsafe { RegOpenKeyExW(root_key, sub_path.as_ptr(), 0, KEY_READ, &mut sub_key) } == 0
            && !sub_key.is_null()
        {
            let mut val_type = 0_u32;
            let mut data_buf = [0_u8; 256];
            let mut data_len = data_buf.len() as u32;
            let qrc = unsafe {
                RegQueryValueExW(
                    sub_key,
                    clsid_val_name.as_ptr(),
                    null_mut(),
                    &mut val_type,
                    data_buf.as_mut_ptr(),
                    &mut data_len,
                )
            };
            unsafe {
                RegCloseKey(sub_key);
            }
            if qrc == 0 && val_type == REG_SZ && data_len >= 2 {
                let u16_count = (data_len as usize) / 2;
                let mut wide = Vec::with_capacity(u16_count);
                for i in 0..u16_count {
                    let ch = u16::from_le_bytes([data_buf[2 * i], data_buf[2 * i + 1]]);
                    if ch == 0 {
                        break;
                    }
                    wide.push(ch);
                }
                let clsid = String::from_utf16_lossy(&wide).trim().to_owned();
                if !clsid.is_empty() {
                    out.push(AsioDriverEntry {
                        name: driver_name,
                        clsid,
                    });
                }
            }
        }
    }

    unsafe {
        RegCloseKey(root_key);
    }

    // Prefer dedicated hardware USB interfaces (e.g. MiniFuse, Focusrite, RME) above generic wrappers
    out.sort_by(|a, b| {
        asio_driver_priority(&b.name)
            .cmp(&asio_driver_priority(&a.name))
            .then_with(|| a.name.cmp(&b.name))
    });
    out
}

pub fn asio_driver_priority(name: &str) -> i32 {
    let low = name.to_ascii_lowercase();
    if low.contains("asio4all") || low.contains("fl studio") || low.contains("generic") {
        10
    } else if low.contains("realtek") {
        20
    } else {
        100 // Dedicated hardware interface driver (e.g., MiniFuse ASIO Driver!)
    }
}

// ============================================================================
// Sample Format Conversion (Zero-Alloc, Real-Time Safe)
// ============================================================================

#[inline(always)]
unsafe fn read_asio_sample(buf: *const c_void, idx: usize, sample_type: i32) -> f32 {
    if buf.is_null() {
        return 0.0;
    }
    match sample_type {
        ASIOST_INT32_LSB => {
            let v = *(buf as *const i32).add(idx);
            (v as f64 * (1.0 / 2_147_483_648.0)) as f32
        }
        ASIOST_FLOAT32_LSB => *(buf as *const f32).add(idx),
        ASIOST_INT16_LSB => {
            let v = *(buf as *const i16).add(idx);
            (v as f32) * (1.0 / 32768.0)
        }
        ASIOST_INT24_LSB => {
            let p = (buf as *const u8).add(idx * 3);
            let b0 = *p as u32;
            let b1 = *p.add(1) as u32;
            let b2 = *p.add(2) as u32;
            let raw = (b0 | (b1 << 8) | (b2 << 16)) as i32;
            // Sign-extend 24-bit signed integer
            let signed = (raw << 8) >> 8;
            (signed as f32) * (1.0 / 8_388_608.0)
        }
        ASIOST_FLOAT64_LSB => (*(buf as *const f64).add(idx)) as f32,
        ASIOST_INT32_LSB24 => {
            let v = *(buf as *const i32).add(idx);
            (v as f32) * (1.0 / 8_388_608.0)
        }
        ASIOST_INT32_LSB20 => {
            let v = *(buf as *const i32).add(idx);
            (v as f32) * (1.0 / 524_288.0)
        }
        ASIOST_INT32_LSB18 => {
            let v = *(buf as *const i32).add(idx);
            (v as f32) * (1.0 / 131_072.0)
        }
        ASIOST_INT32_LSB16 => {
            let v = *(buf as *const i32).add(idx);
            (v as f32) * (1.0 / 32768.0)
        }
        _ => 0.0,
    }
}

#[inline(always)]
unsafe fn write_asio_sample(buf: *mut c_void, idx: usize, sample_type: i32, val: f32) {
    if buf.is_null() {
        return;
    }
    let s = val.clamp(-1.0, 1.0);
    match sample_type {
        ASIOST_INT32_LSB => {
            let q = (s as f64 * 2_147_483_647.0).round() as i32;
            *(buf as *mut i32).add(idx) = q;
        }
        ASIOST_FLOAT32_LSB => {
            *(buf as *mut f32).add(idx) = s;
        }
        ASIOST_INT16_LSB => {
            let q = (s * 32767.0).round() as i16;
            *(buf as *mut i16).add(idx) = q;
        }
        ASIOST_INT24_LSB => {
            let q = (s * 8_388_607.0).round() as i32;
            let p = (buf as *mut u8).add(idx * 3);
            *p = (q & 0xFF) as u8;
            *p.add(1) = ((q >> 8) & 0xFF) as u8;
            *p.add(2) = ((q >> 16) & 0xFF) as u8;
        }
        ASIOST_FLOAT64_LSB => {
            *(buf as *mut f64).add(idx) = s as f64;
        }
        ASIOST_INT32_LSB24 => {
            let q = (s * 8_388_607.0).round() as i32;
            *(buf as *mut i32).add(idx) = q;
        }
        ASIOST_INT32_LSB20 => {
            let q = (s * 524_287.0).round() as i32;
            *(buf as *mut i32).add(idx) = q;
        }
        ASIOST_INT32_LSB18 => {
            let q = (s * 131_071.0).round() as i32;
            *(buf as *mut i32).add(idx) = q;
        }
        ASIOST_INT32_LSB16 => {
            let q = (s * 32767.0).round() as i32;
            *(buf as *mut i32).add(idx) = q;
        }
        _ => {}
    }
}

// ============================================================================
// Real-Time ASIO Callback State & Global Trampolines
// ============================================================================

struct AsioCallbackState {
    iasio: *mut c_void,
    supports_output_ready: bool,
    buffer_size: usize,
    in_bufs: [[*mut c_void; 2]; 2], // up to 2 input channels (Ch1, Ch2)
    in_count: usize,
    in_types: [i32; 2],
    out_bufs: [[*mut c_void; 2]; 2], // stereo output L, R
    out_count: usize,
    out_types: [i32; 2],
    runner: StandaloneDspRunner,
    in_ch_mode: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    actual_out_block_frames: Arc<AtomicU32>,
    callbacks_seen: Arc<AtomicU64>,
    reset_requested: Arc<AtomicBool>,
    raw_peak_env: f32,
    raw_peak_decay: f32,
    in_mono_scratch: Vec<f32>,
    out_l_scratch: Vec<f32>,
    out_r_scratch: Vec<f32>,
}

static ACTIVE_ASIO_CTX: AtomicPtr<AsioCallbackState> = AtomicPtr::new(null_mut());
static IN_CALLBACK_FLAG: AtomicBool = AtomicBool::new(false);

extern "C" fn asio_buffer_switch(double_buffer_index: i32, _direct_process: i32) {
    IN_CALLBACK_FLAG.store(true, Ordering::SeqCst);
    let ptr = ACTIVE_ASIO_CTX.load(Ordering::Acquire);
    if !ptr.is_null() {
        let db = if double_buffer_index != 0 { 1 } else { 0 };
        unsafe {
            let st = &mut *ptr;
            let n = st.buffer_size.min(st.in_mono_scratch.len());
            st.actual_out_block_frames
                .store(n as u32, Ordering::Relaxed);
            st.callbacks_seen.fetch_add(1, Ordering::Relaxed);

            let mode = InputChannelMode::from_u8(st.in_ch_mode.load(Ordering::Relaxed));
            let mut blk_raw_peak = 0.0_f32;

            if st.in_count == 0 {
                st.in_mono_scratch[..n].fill(0.0);
            } else {
                let p0 = st.in_bufs[0][db];
                let t0 = st.in_types[0];
                let p1 = if st.in_count >= 2 {
                    st.in_bufs[1][db]
                } else {
                    p0
                };
                let t1 = if st.in_count >= 2 {
                    st.in_types[1]
                } else {
                    t0
                };

                for i in 0..n {
                    let s = match mode {
                        InputChannelMode::Ch1 => read_asio_sample(p0, i, t0),
                        InputChannelMode::Ch2 => read_asio_sample(p1, i, t1),
                        InputChannelMode::SumLR => {
                            if st.in_count >= 2 {
                                0.5 * (read_asio_sample(p0, i, t0) + read_asio_sample(p1, i, t1))
                            } else {
                                read_asio_sample(p0, i, t0)
                            }
                        }
                    };
                    st.in_mono_scratch[i] = s;
                    let a = s.abs();
                    if a > blk_raw_peak {
                        blk_raw_peak = a;
                    }
                }
            }

            st.raw_peak_env = blk_raw_peak.max(st.raw_peak_env * st.raw_peak_decay);
            st.raw_in_peak_bits
                .store(st.raw_peak_env.to_bits(), Ordering::Relaxed);

            st.runner.process_mono_to_stereo(
                &st.in_mono_scratch[..n],
                &mut st.out_l_scratch[..n],
                &mut st.out_r_scratch[..n],
            );

            if st.out_count >= 2 {
                let ol = st.out_bufs[0][db];
                let or = st.out_bufs[1][db];
                let tl = st.out_types[0];
                let tr = st.out_types[1];
                for i in 0..n {
                    write_asio_sample(ol, i, tl, st.out_l_scratch[i]);
                    write_asio_sample(or, i, tr, st.out_r_scratch[i]);
                }
            } else if st.out_count == 1 {
                let o0 = st.out_bufs[0][db];
                let t0 = st.out_types[0];
                for i in 0..n {
                    let m = 0.5 * (st.out_l_scratch[i] + st.out_r_scratch[i]);
                    write_asio_sample(o0, i, t0, m);
                }
            }

            if st.supports_output_ready && !st.iasio.is_null() {
                let _ = (vtbl(st.iasio).output_ready)(st.iasio);
            }
        }
    }
    IN_CALLBACK_FLAG.store(false, Ordering::Release);
}

extern "C" fn asio_buffer_switch_time_info(
    params: *mut c_void,
    double_buffer_index: i32,
    direct_process: i32,
) -> *mut c_void {
    asio_buffer_switch(double_buffer_index, direct_process);
    params
}

extern "C" fn asio_sample_rate_did_change(_s_rate: f64) {
    let ptr = ACTIVE_ASIO_CTX.load(Ordering::Acquire);
    if !ptr.is_null() {
        unsafe {
            (*ptr).reset_requested.store(true, Ordering::Relaxed);
        }
    }
}

extern "C" fn asio_message(
    selector: i32,
    value: i32,
    _message: *mut c_void,
    _opt: *mut f64,
) -> i32 {
    match selector {
        K_ASIO_SELECTOR_SUPPORTED => match value {
            K_ASIO_ENGINE_VERSION
            | K_ASIO_RESET_REQUEST
            | K_ASIO_BUFFER_SIZE_CHANGE
            | K_ASIO_RESYNC_REQUEST
            | K_ASIO_LATENCIES_CHANGED => 1,
            K_ASIO_SUPPORTS_TIME_INFO => 0,
            _ => 0,
        },
        K_ASIO_ENGINE_VERSION => 2,
        K_ASIO_RESET_REQUEST | K_ASIO_BUFFER_SIZE_CHANGE => {
            let ptr = ACTIVE_ASIO_CTX.load(Ordering::Acquire);
            if !ptr.is_null() {
                unsafe {
                    (*ptr).reset_requested.store(true, Ordering::Relaxed);
                }
            }
            1
        }
        K_ASIO_RESYNC_REQUEST | K_ASIO_LATENCIES_CHANGED => 1,
        _ => 0,
    }
}

static STATIC_CALLBACKS: AsioCallbacks = AsioCallbacks {
    buffer_switch: asio_buffer_switch,
    sample_rate_did_change: asio_sample_rate_did_change,
    asio_message,
    buffer_switch_time_info: asio_buffer_switch_time_info,
};

// ============================================================================
// Active ASIO Stream Handle (Owned Exclusively on the Audio Manager Thread)
// ============================================================================

/// Metadata queried from the active hardware ASIO driver.
#[derive(Debug, Clone)]
pub struct AsioStreamInfo {
    pub driver_name: String,
    pub sample_rate: u32,
    pub buffer_size: u32,
    pub min_buffer: u32,
    pub max_buffer: u32,
    pub preferred_buffer: u32,
    pub input_latency_samples: u32,
    pub output_latency_samples: u32,
    pub total_in_channels: u16,
    pub total_out_channels: u16,
    pub in_ch_names: Vec<String>,
    pub out_ch_names: Vec<String>,
}

pub struct ActiveAsioStream {
    iasio: *mut c_void,
    state_ptr: *mut AsioCallbackState,
    pub info: AsioStreamInfo,
    buffers_created: bool,
    started: bool,
}

impl ActiveAsioStream {
    /// Open and start a full-duplex native ASIO stream with selectable lowest-latency buffer size.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        entry: &AsioDriverEntry,
        desired_sr: u32,
        buf_pref: BufferSizePref,
        enable_input: bool,
        runner_builder: impl FnOnce(f32) -> StandaloneDspRunner,
        in_ch_mode: Arc<AtomicU8>,
        raw_in_peak_bits: Arc<AtomicU32>,
        actual_out_block_frames: Arc<AtomicU32>,
        callbacks_seen: Arc<AtomicU64>,
        reset_requested: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        ensure_com_sta();

        let clsid_w = to_wide_null(&entry.clsid);
        let mut clsid = Guid::default();
        let hr_clsid = unsafe { CLSIDFromString(clsid_w.as_ptr(), &mut clsid) };
        if hr_clsid != 0 {
            return Err(format!(
                "Invalid ASIO CLSID '{}' (hr=0x{:08X})",
                entry.clsid, hr_clsid as u32
            ));
        }

        let mut iasio: *mut c_void = null_mut();
        let hr = unsafe {
            CoCreateInstance(
                &clsid,
                null_mut(),
                CLSCTX_INPROC_SERVER,
                &clsid,
                &mut iasio,
            )
        };
        if hr != 0 || iasio.is_null() {
            return Err(format!(
                "Could not instantiate ASIO driver '{}' (hr=0x{:08X})",
                entry.name, hr as u32
            ));
        }

        // Helper to release COM object on any early error
        let release_on_err = |ptr: *mut c_void| unsafe {
            if !ptr.is_null() {
                let _ = (vtbl(ptr).release)(ptr);
            }
        };

        let init_ok = unsafe { (vtbl(iasio).init)(iasio, null_mut()) };
        if init_ok == 0 {
            let mut err_buf = [0_i8; 128];
            unsafe { (vtbl(iasio).get_error_message)(iasio, err_buf.as_mut_ptr()) };
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            release_on_err(iasio);
            return Err(format!(
                "ASIO init failed for '{}' ({})",
                entry.name,
                if msg.is_empty() {
                    "device unplugged or busy"
                } else {
                    &msg
                }
            ));
        }

        // Query channels
        let (mut total_in, mut total_out) = (0_i32, 0_i32);
        let rc_ch = unsafe { (vtbl(iasio).get_channels)(iasio, &mut total_in, &mut total_out) };
        if rc_ch != ASE_OK || total_out <= 0 {
            release_on_err(iasio);
            return Err(format!(
                "ASIO '{}' has no output channels (in={}, out={}, rc={})",
                entry.name, total_in, total_out, rc_ch
            ));
        }

        // Negotiate sample rate
        let mut active_sr = desired_sr as f64;
        if unsafe { (vtbl(iasio).can_sample_rate)(iasio, active_sr) } == ASE_OK {
            let _ = unsafe { (vtbl(iasio).set_sample_rate)(iasio, active_sr) };
        }
        let mut queried_sr = 0.0_f64;
        if unsafe { (vtbl(iasio).get_sample_rate)(iasio, &mut queried_sr) } == ASE_OK
            && queried_sr >= 8000.0
            && queried_sr <= 384_000.0
        {
            active_sr = queried_sr;
        }
        let sr_u32 = active_sr.round() as u32;

        // Query buffer size limits & choose lowest safe buffer size
        let (mut min_b, mut max_b, mut pref_b, mut gran) = (64_i32, 2048_i32, 128_i32, -1_i32);
        let _ = unsafe {
            (vtbl(iasio).get_buffer_size)(iasio, &mut min_b, &mut max_b, &mut pref_b, &mut gran)
        };
        let min_b = min_b.max(8);
        let max_b = max_b.max(min_b);
        let pref_b = pref_b.clamp(min_b, max_b);

        let chosen_buf = choose_asio_buffer_size(buf_pref, min_b, max_b, pref_b, gran);

        // Query channel names & sample types for inputs (up to 2) and outputs (up to 2)
        let in_count = if enable_input {
            (total_in as usize).min(2)
        } else {
            0
        };
        let out_count = (total_out as usize).min(2);

        let mut in_types = [ASIOST_INT32_LSB; 2];
        let mut out_types = [ASIOST_INT32_LSB; 2];
        let mut in_ch_names = Vec::new();
        let mut out_ch_names = Vec::new();

        for ch in 0..(total_in as usize).min(8) {
            let mut ci = AsioChannelInfo {
                channel: ch as i32,
                is_input: 1,
                is_active: 0,
                channel_group: 0,
                sample_type: 0,
                name: [0; 32],
            };
            if unsafe { (vtbl(iasio).get_channel_info)(iasio, &mut ci) } == ASE_OK {
                let s = c_bytes_to_string(&ci.name);
                if ch < 2 {
                    in_types[ch] = ci.sample_type;
                }
                in_ch_names.push(s);
            }
        }
        for ch in 0..(total_out as usize).min(8) {
            let mut ci = AsioChannelInfo {
                channel: ch as i32,
                is_input: 0,
                is_active: 0,
                channel_group: 0,
                sample_type: 0,
                name: [0; 32],
            };
            if unsafe { (vtbl(iasio).get_channel_info)(iasio, &mut ci) } == ASE_OK {
                let s = c_bytes_to_string(&ci.name);
                if ch < 2 {
                    out_types[ch] = ci.sample_type;
                }
                out_ch_names.push(s);
            }
        }

        // Prepare ASIOBufferInfo descriptors (inputs first, then stereo outputs)
        let mut buf_infos = Vec::with_capacity(in_count + out_count);
        for ch in 0..in_count {
            buf_infos.push(AsioBufferInfo {
                is_input: 1,
                channel_num: ch as i32,
                buffers: [null_mut(), null_mut()],
            });
        }
        for ch in 0..out_count {
            buf_infos.push(AsioBufferInfo {
                is_input: 0,
                channel_num: ch as i32,
                buffers: [null_mut(), null_mut()],
            });
        }

        // Try requested buffer size; if driver strictly requires `pref_b`, fall back cleanly!
        let mut final_buf = chosen_buf;
        let rc_buf = unsafe {
            (vtbl(iasio).create_buffers)(
                iasio,
                buf_infos.as_mut_ptr(),
                buf_infos.len() as i32,
                final_buf,
                &STATIC_CALLBACKS,
            )
        };
        if rc_buf != ASE_OK {
            if final_buf != pref_b {
                final_buf = pref_b;
                let rc_buf2 = unsafe {
                    (vtbl(iasio).create_buffers)(
                        iasio,
                        buf_infos.as_mut_ptr(),
                        buf_infos.len() as i32,
                        final_buf,
                        &STATIC_CALLBACKS,
                    )
                };
                if rc_buf2 != ASE_OK {
                    release_on_err(iasio);
                    return Err(format!(
                        "ASIO createBuffers failed (rc={rc_buf}, fallback rc={rc_buf2})"
                    ));
                }
            } else {
                release_on_err(iasio);
                return Err(format!("ASIO createBuffers failed (rc={rc_buf})"));
            }
        }

        // Query post-createBuffers hardware latencies!
        let (mut in_lat, mut out_lat) = (0_i32, 0_i32);
        let _ = unsafe { (vtbl(iasio).get_latencies)(iasio, &mut in_lat, &mut out_lat) };

        // Check whether driver supports outputReady() optimization (reduces output latency!)
        let supports_output_ready = unsafe { (vtbl(iasio).output_ready)(iasio) } == ASE_OK;

        let mut in_bufs = [[null_mut(); 2]; 2];
        let mut out_bufs = [[null_mut(); 2]; 2];
        for (i, info) in buf_infos.iter().enumerate() {
            if i < in_count {
                in_bufs[i] = info.buffers;
            } else {
                let oi = i - in_count;
                if oi < 2 {
                    out_bufs[oi] = info.buffers;
                }
            }
        }

        let buf_usize = (final_buf as usize).max(8);
        let runner = runner_builder(active_sr as f32);
        let raw_peak_decay = (-(buf_usize as f32) / (0.120 * (active_sr as f32).max(1.0))).exp();

        let state = Box::new(AsioCallbackState {
            iasio,
            supports_output_ready,
            buffer_size: buf_usize,
            in_bufs,
            in_count,
            in_types,
            out_bufs,
            out_count,
            out_types,
            runner,
            in_ch_mode,
            raw_in_peak_bits,
            actual_out_block_frames,
            callbacks_seen,
            reset_requested,
            raw_peak_env: 0.0,
            raw_peak_decay,
            in_mono_scratch: vec![0.0_f32; buf_usize],
            out_l_scratch: vec![0.0_f32; buf_usize],
            out_r_scratch: vec![0.0_f32; buf_usize],
        });
        let state_ptr = Box::into_raw(state);

        // Publish state pointer BEFORE calling start()
        ACTIVE_ASIO_CTX.store(state_ptr, Ordering::Release);

        let rc_start = unsafe { (vtbl(iasio).start)(iasio) };
        if rc_start != ASE_OK && rc_start != ASE_SUCCESS {
            ACTIVE_ASIO_CTX.store(null_mut(), Ordering::SeqCst);
            unsafe {
                let _ = (vtbl(iasio).dispose_buffers)(iasio);
                let _ = (vtbl(iasio).release)(iasio);
                drop(Box::from_raw(state_ptr));
            }
            return Err(format!("ASIO start() failed (rc={rc_start})"));
        }

        Ok(Self {
            iasio,
            state_ptr,
            info: AsioStreamInfo {
                driver_name: entry.name.clone(),
                sample_rate: sr_u32,
                buffer_size: final_buf as u32,
                min_buffer: min_b as u32,
                max_buffer: max_b as u32,
                preferred_buffer: pref_b as u32,
                input_latency_samples: in_lat.max(0) as u32,
                output_latency_samples: out_lat.max(0) as u32,
                total_in_channels: total_in.max(0) as u16,
                total_out_channels: total_out.max(0) as u16,
                in_ch_names,
                out_ch_names,
            },
            buffers_created: true,
            started: true,
        })
    }

    /// Launch the hardware ASIO driver's native Control Panel dialog (e.g., Arturia MiniFuse ASIO).
    pub fn open_control_panel(&self) {
        if !self.iasio.is_null() {
            unsafe {
                let _ = (vtbl(self.iasio).control_panel)(self.iasio);
            }
        }
    }
}

impl Drop for ActiveAsioStream {
    fn drop(&mut self) {
        if !self.iasio.is_null() {
            if self.started {
                unsafe {
                    let _ = (vtbl(self.iasio).stop)(self.iasio);
                }
                self.started = false;
            }
            // Detach callback pointer and spin briefly if a final bufferSwitch was still finishing
            ACTIVE_ASIO_CTX.store(null_mut(), Ordering::SeqCst);
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
            while IN_CALLBACK_FLAG.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            if self.buffers_created {
                unsafe {
                    let _ = (vtbl(self.iasio).dispose_buffers)(self.iasio);
                }
                self.buffers_created = false;
            }
            unsafe {
                let _ = (vtbl(self.iasio).release)(self.iasio);
            }
            self.iasio = null_mut();
        }
        if !self.state_ptr.is_null() {
            unsafe {
                drop(Box::from_raw(self.state_ptr));
            }
            self.state_ptr = null_mut();
        }
    }
}

/// Choose the lowest safe valid ASIO buffer size honoring `buf_pref` and driver `(min, max, pref, gran)`.
pub fn choose_asio_buffer_size(
    pref: BufferSizePref,
    min_b: i32,
    max_b: i32,
    driver_pref: i32,
    gran: i32,
) -> i32 {
    if min_b == max_b {
        return min_b;
    }
    let desired = match pref {
        BufferSizePref::Auto => {
            // Auto prefers the lowest safe ultra-tight latency (`32` samples = 0.67 ms block ->
            // ~5.0 ms total hardware round-trip on MiniFuse 1, plenty of headroom for ~2.5% DSP CPU!).
            if driver_pref >= 16 && driver_pref <= 32 {
                32.clamp(min_b, max_b)
            } else if min_b <= 32 && 32 <= max_b {
                32
            } else if min_b <= 64 && 64 <= max_b {
                64
            } else {
                min_b.max(32).min(max_b)
            }
        }
        BufferSizePref::Fixed(n) => (n as i32).clamp(min_b, max_b),
    };

    if gran == -1 {
        // Driver requires power-of-two buffer sizes in [min_b..=max_b]
        let mut p = 8_i32;
        let mut best = min_b;
        let mut best_dist = (min_b - desired).abs();
        while p <= max_b {
            if p >= min_b {
                let d = (p - desired).abs();
                if d < best_dist {
                    best_dist = d;
                    best = p;
                }
            }
            p <<= 1;
        }
        best
    } else if gran > 0 {
        let steps = ((desired - min_b) + gran / 2) / gran;
        (min_b + steps * gran).clamp(min_b, max_b)
    } else {
        driver_pref.clamp(min_b, max_b)
    }
}

fn c_bytes_to_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_choose_asio_buffer_size_auto_prefers_lowest_safe_and_respects_fixed() {
        // MiniFuse ASIO specs: min=8, max=2048, pref=16, gran=-1 (power of two) -> Auto picks 32!
        assert_eq!(
            choose_asio_buffer_size(BufferSizePref::Auto, 8, 2048, 16, -1),
            32
        );
        // Driver already set to 32 -> Auto honors 32!
        assert_eq!(
            choose_asio_buffer_size(BufferSizePref::Auto, 8, 2048, 32, -1),
            32
        );
        // Explicit 16-sample ultra-low selection honored too
        assert_eq!(
            choose_asio_buffer_size(BufferSizePref::Fixed(16), 8, 2048, 16, -1),
            16
        );
        // Explicit user selections
        assert_eq!(
            choose_asio_buffer_size(BufferSizePref::Fixed(32), 8, 2048, 16, -1),
            32
        );
        assert_eq!(
            choose_asio_buffer_size(BufferSizePref::Fixed(64), 8, 2048, 16, -1),
            64
        );
        assert_eq!(
            choose_asio_buffer_size(BufferSizePref::Fixed(128), 8, 2048, 16, -1),
            128
        );
        // Fixed-granularity driver (e.g., FL Studio ASIO min=256, max=2048, gran=256)
        assert_eq!(
            choose_asio_buffer_size(BufferSizePref::Auto, 256, 2048, 512, 256),
            256
        );
    }

    #[test]
    fn test_enumerate_asio_drivers_does_not_panic() {
        let drivers = enumerate_asio_drivers();
        eprintln!("Detected ASIO drivers: {:?}", drivers);
        // Dedicated hardware drivers should sort ahead of generic wrappers
        if let (Some(mf), Some(a4a)) = (
            drivers.iter().position(|d| d.name.contains("MiniFuse")),
            drivers.iter().position(|d| d.name.contains("ASIO4ALL")),
        ) {
            assert!(mf < a4a, "Hardware ASIO driver should sort before ASIO4ALL");
        }
    }
}
