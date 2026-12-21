//! Native Android Ultra-Low-Latency Full-Duplex Audio Backend (`Oboe` / `AAudio`).
//!
//! Re-architected specifically for real USB-C OTG audio interfaces (**Arturia MiniFuse 1**,
//! Focusrite Scarlett, etc.) on flagship Android 14/15/16 devices (**Xiaomi 14** / HyperOS):
//! - **True Dual-Callback Async Full-Duplex (`AudioStreamAsync<Input>` + `AudioStreamAsync<Output>`):**
//!   Both capture and playback run on their own dedicated Android `SCHED_FIFO` AAudio threads,
//!   connected by a **wait-free `rtrb::RingBuffer<f32>`** (zero mutexes, zero blocking `read()`
//!   calls inside the output callback!).
//! - **USB-C UAC2 Smart Sharing Mode (`LowLatency + Shared` FAST track for USB):**
//!   Avoids Android's notorious USB `Exclusive` MMAP crackling bugs on 24-bit multi-channel UAC2
//!   interfaces (like MiniFuse 1 with virtual loopback channels), while keeping `LowLatency + Exclusive`
//!   for built-in phone mics/speakers and wired headsets. Also exposes a 1-tap `AAudio (Safe USB)`
//!   mode (`PerformanceMode::None + Shared + Generic`) in Audio Settings.
//! - **Complete Format & Channel Fallback:**
//!   At every tier, attempts `Stereo f32` -> `Mono f32` -> `Stereo i16` -> `Mono i16` with Oboe's
//!   format, channel, and sample-rate conversion enabled, plus `device_id = None` fallback if a
//!   specific Android `AudioDeviceInfo.id` rejects a stream.
//! - **Self-Healing Adaptive Ring Cushion & Lock-Free Resampler:**
//!   Absorbs mismatched USB capture vs playback burst sizes (e.g. `480`-frame USB capture into
//!   `96`-frame output callbacks) with 0 clicks, smooth 16-sample anti-click underrun fade,
//!   observed-burst-aware drift trimming, and automatic `in_sr -> out_sr` resampling.
//! - **Hot-Plug Auto-Recovery:** `on_error_after_close` on BOTH input and output streams schedules
//!   automatic stream reconnect when plugging/unplugging USB-C audio interfaces or headsets.

#![cfg(target_os = "android")]

use crate::ring_bridge::{
    compute_android_initial_cushion, AdaptiveRingPuller, FULL_DUPLEX_RING_CAPACITY,
};
use crate::runner::StandaloneDspRunner;
use crate::LinearInputResampler;
use oboe::{
    AudioInputCallback, AudioInputStreamSafe, AudioOutputCallback, AudioOutputStreamSafe,
    AudioStream, AudioStreamAsync, AudioStreamBase, AudioStreamBuilder, AudioStreamSafe,
    ContentType, DataCallbackResult, Error as OboeError, Input, InputPreset, Mono, Output,
    PerformanceMode, SampleRateConversionQuality, SharingMode, Stereo, Usage,
};
use parking_lot::{Mutex, RwLock};
use rig_state::{BufferSizePref, InputChannelMode};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

/// Maximum scratch block size pre-allocated outside the audio thread (zero RT allocations!).
const MAX_AUDIO_FRAMES: usize = 4096;

/// Runtime audio properties queried from Android's `AudioManager` (via JNI from Kotlin)
/// before opening AAudio streams so we match hardware sample rate, burst size, and USB-C OTG routing.
#[derive(Debug, Clone)]
pub struct AndroidAudioHints {
    pub record_permission_granted: bool,
    pub native_sample_rate: u32,
    pub frames_per_burst: u32,
    pub input_devices: Vec<(i32, String)>,
    pub output_devices: Vec<(i32, String)>,
}

impl Default for AndroidAudioHints {
    fn default() -> Self {
        Self {
            record_permission_granted: false,
            native_sample_rate: 48_000,
            frames_per_burst: 192,
            input_devices: Vec::new(),
            output_devices: Vec::new(),
        }
    }
}

static ANDROID_HINTS: OnceLock<RwLock<AndroidAudioHints>> = OnceLock::new();

fn hints_store() -> &'static RwLock<AndroidAudioHints> {
    ANDROID_HINTS.get_or_init(|| RwLock::new(AndroidAudioHints::default()))
}

pub fn update_android_hints(hints: AndroidAudioHints) {
    *hints_store().write() = hints;
}

pub fn get_android_hints() -> AndroidAudioHints {
    hints_store().read().clone()
}

pub struct AndroidStreamInfo {
    pub sample_rate: u32,
    pub input_sample_rate: u32,
    pub frames_per_burst: u32,
    pub estimated_rt_latency_samples: u32,
    pub exclusive_mode: bool,
    pub input_active: bool,
    pub input_channels: u16,
    pub output_channels: u16,
    pub diagnostic_summary: String,
}

// ============================================================================
// Async Wait-Free Input Callbacks (Stereo/Mono × f32/i16)
// ============================================================================

struct AsyncInputCore {
    producer: rtrb::Producer<f32>,
    in_ch_mode: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    callbacks_seen: Arc<AtomicU64>,
    observed_in_burst: Arc<AtomicU32>,
    in_sr_atomic: Arc<AtomicU32>,
    reconnect_requested: Arc<AtomicBool>,
    out_sr: u32,
    resampler: Option<LinearInputResampler>,
    raw_peak_env: f32,
    raw_peak_decay: f32,
}

impl AsyncInputCore {
    fn new(
        producer: rtrb::Producer<f32>,
        in_ch_mode: Arc<AtomicU8>,
        raw_in_peak_bits: Arc<AtomicU32>,
        callbacks_seen: Arc<AtomicU64>,
        observed_in_burst: Arc<AtomicU32>,
        in_sr_atomic: Arc<AtomicU32>,
        reconnect_requested: Arc<AtomicBool>,
        out_sr: u32,
    ) -> Self {
        let decay = (-1.0_f32 / (0.120 * out_sr.max(8_000) as f32)).exp();
        Self {
            producer,
            in_ch_mode,
            raw_in_peak_bits,
            callbacks_seen,
            observed_in_burst,
            in_sr_atomic,
            reconnect_requested,
            out_sr: out_sr.max(8_000),
            resampler: None,
            raw_peak_env: 0.0,
            raw_peak_decay: decay,
        }
    }

    #[inline]
    fn ensure_resampler(&mut self, stream: &mut dyn AudioInputStreamSafe) -> &mut LinearInputResampler {
        if self.resampler.is_none() {
            let hint_sr = self.in_sr_atomic.load(Ordering::Acquire);
            let actual_sr = if hint_sr >= 8_000 {
                hint_sr
            } else {
                stream.get_sample_rate().max(8_000) as u32
            };
            self.raw_peak_decay = (-1.0_f32 / (0.120 * actual_sr as f32)).exp();
            self.resampler = Some(LinearInputResampler::new(actual_sr, self.out_sr));
        }
        self.resampler.as_mut().unwrap()
    }

    #[inline]
    fn push_frame_slice<T: Copy>(
        &mut self,
        stream: &mut dyn AudioInputStreamSafe,
        frames: &[T],
        mut extract: impl FnMut(T, InputChannelMode) -> f32,
    ) -> DataCallbackResult {
        let n = frames.len();
        if n == 0 {
            return DataCallbackResult::Continue;
        }
        self.callbacks_seen.fetch_add(1, Ordering::Relaxed);
        self.observed_in_burst.fetch_max(n as u32, Ordering::Relaxed);

        let mode = InputChannelMode::from_u8(self.in_ch_mode.load(Ordering::Relaxed));
        let _ = self.ensure_resampler(stream);
        let resampler = self.resampler.as_mut().unwrap();
        let decay = self.raw_peak_decay;
        let mut peak_env = self.raw_peak_env;
        let producer = &mut self.producer;

        for &frame in frames {
            let sample = extract(frame, mode);
            let clean = if sample.is_finite() { sample } else { 0.0 };
            peak_env = clean.abs().max(peak_env * decay);
            resampler.push_sample(clean, |out_s| {
                let _ = producer.push(out_s);
            });
        }

        self.raw_peak_env = peak_env;
        self.raw_in_peak_bits
            .store(peak_env.to_bits(), Ordering::Relaxed);
        DataCallbackResult::Continue
    }

    fn handle_error_after_close(&self, error: OboeError) {
        log::warn!("Oboe async input on_error_after_close: {error:?} — scheduling automatic restart");
        self.reconnect_requested.store(true, Ordering::Release);
    }
}

struct InputStereoF32Cb(AsyncInputCore);
impl AudioInputCallback for InputStereoF32Cb {
    type FrameType = (f32, Stereo);
    fn on_audio_ready(
        &mut self,
        stream: &mut dyn AudioInputStreamSafe,
        frames: &[(f32, f32)],
    ) -> DataCallbackResult {
        self.0.push_frame_slice(stream, frames, |(l, r), mode| match mode {
            InputChannelMode::Ch1 => l,
            InputChannelMode::Ch2 => r,
            InputChannelMode::SumLR => 0.5 * (l + r),
        })
    }
    fn on_error_after_close(&mut self, _s: &mut dyn AudioInputStreamSafe, error: OboeError) {
        self.0.handle_error_after_close(error);
    }
}

struct InputMonoF32Cb(AsyncInputCore);
impl AudioInputCallback for InputMonoF32Cb {
    type FrameType = (f32, Mono);
    fn on_audio_ready(
        &mut self,
        stream: &mut dyn AudioInputStreamSafe,
        frames: &[f32],
    ) -> DataCallbackResult {
        self.0.push_frame_slice(stream, frames, |s, _| s)
    }
    fn on_error_after_close(&mut self, _s: &mut dyn AudioInputStreamSafe, error: OboeError) {
        self.0.handle_error_after_close(error);
    }
}

struct InputStereoI16Cb(AsyncInputCore);
impl AudioInputCallback for InputStereoI16Cb {
    type FrameType = (i16, Stereo);
    fn on_audio_ready(
        &mut self,
        stream: &mut dyn AudioInputStreamSafe,
        frames: &[(i16, i16)],
    ) -> DataCallbackResult {
        const INV_I16: f32 = 1.0 / 32768.0;
        self.0.push_frame_slice(stream, frames, |(l, r), mode| {
            let lf = l as f32 * INV_I16;
            let rf = r as f32 * INV_I16;
            match mode {
                InputChannelMode::Ch1 => lf,
                InputChannelMode::Ch2 => rf,
                InputChannelMode::SumLR => 0.5 * (lf + rf),
            }
        })
    }
    fn on_error_after_close(&mut self, _s: &mut dyn AudioInputStreamSafe, error: OboeError) {
        self.0.handle_error_after_close(error);
    }
}

struct InputMonoI16Cb(AsyncInputCore);
impl AudioInputCallback for InputMonoI16Cb {
    type FrameType = (i16, Mono);
    fn on_audio_ready(
        &mut self,
        stream: &mut dyn AudioInputStreamSafe,
        frames: &[i16],
    ) -> DataCallbackResult {
        const INV_I16: f32 = 1.0 / 32768.0;
        self.0.push_frame_slice(stream, frames, |s, _| s as f32 * INV_I16)
    }
    fn on_error_after_close(&mut self, _s: &mut dyn AudioInputStreamSafe, error: OboeError) {
        self.0.handle_error_after_close(error);
    }
}

enum AndroidAsyncInput {
    StereoF32(AudioStreamAsync<Input, InputStereoF32Cb>),
    MonoF32(AudioStreamAsync<Input, InputMonoF32Cb>),
    StereoI16(AudioStreamAsync<Input, InputStereoI16Cb>),
    MonoI16(AudioStreamAsync<Input, InputMonoI16Cb>),
}

impl AndroidAsyncInput {
    fn channel_count(&self) -> u16 {
        match self {
            Self::StereoF32(_) | Self::StereoI16(_) => 2,
            Self::MonoF32(_) | Self::MonoI16(_) => 1,
        }
    }

    fn sample_rate(&self) -> u32 {
        let sr = match self {
            Self::StereoF32(s) => s.get_sample_rate(),
            Self::MonoF32(s) => s.get_sample_rate(),
            Self::StereoI16(s) => s.get_sample_rate(),
            Self::MonoI16(s) => s.get_sample_rate(),
        };
        sr.max(8_000) as u32
    }

    fn frames_per_burst(&mut self) -> u32 {
        let b = match self {
            Self::StereoF32(s) => s.get_frames_per_burst(),
            Self::MonoF32(s) => s.get_frames_per_burst(),
            Self::StereoI16(s) => s.get_frames_per_burst(),
            Self::MonoI16(s) => s.get_frames_per_burst(),
        };
        b.clamp(32, 2048) as u32
    }

    fn stop_quiet(&mut self) {
        match self {
            Self::StereoF32(s) => {
                let _ = s.stop();
            }
            Self::MonoF32(s) => {
                let _ = s.stop();
            }
            Self::StereoI16(s) => {
                let _ = s.stop();
            }
            Self::MonoI16(s) => {
                let _ = s.stop();
            }
        }
    }
}

// ============================================================================
// Async Wait-Free Output Callback (100% Lock-Free After Callback #1!)
// ============================================================================

struct AsyncOutputCallback {
    runner: StandaloneDspRunner,
    /// Handed over ONCE before callback #1 (only checked once; zero mutex contention ever!).
    pending_puller: Arc<Mutex<Option<AdaptiveRingPuller>>>,
    puller_loaded: bool,
    puller: Option<AdaptiveRingPuller>,
    actual_out_block_frames: Arc<AtomicU32>,
    reconnect_requested: Arc<AtomicBool>,
    last_hw_xruns: i32,
    in_mono_scratch: Vec<f32>,
    out_l_scratch: Vec<f32>,
    out_r_scratch: Vec<f32>,
}

impl AudioOutputCallback for AsyncOutputCallback {
    type FrameType = (f32, Stereo);

    fn on_audio_ready(
        &mut self,
        stream: &mut dyn AudioOutputStreamSafe,
        frames: &mut [(f32, f32)],
    ) -> DataCallbackResult {
        let n = frames.len().min(self.in_mono_scratch.len());
        if n == 0 {
            return DataCallbackResult::Continue;
        }

        if !self.puller_loaded {
            if let Some(mut slot) = self.pending_puller.try_lock() {
                self.puller = slot.take();
                self.puller_loaded = true;
            }
        }

        self.actual_out_block_frames
            .store(n as u32, Ordering::Relaxed);

        if let Some(puller) = self.puller.as_mut() {
            let outcome = puller.pull_block(&mut self.in_mono_scratch[..n]);
            if outcome.underrun {
                self.runner.telemetry().record_xrun();
            }
        } else {
            self.in_mono_scratch[..n].fill(0.0);
        }

        // Also surface genuine AAudio hardware output XRUNs to the UI telemetry badge
        if let Ok(hw_xruns) = stream.get_xrun_count() {
            if hw_xruns > self.last_hw_xruns {
                let delta = (hw_xruns - self.last_hw_xruns).min(8);
                for _ in 0..delta {
                    self.runner.telemetry().record_xrun();
                }
                self.last_hw_xruns = hw_xruns;
            }
        }

        self.runner.process_mono_to_stereo(
            &self.in_mono_scratch[..n],
            &mut self.out_l_scratch[..n],
            &mut self.out_r_scratch[..n],
        );

        for i in 0..n {
            frames[i] = (self.out_l_scratch[i], self.out_r_scratch[i]);
        }

        DataCallbackResult::Continue
    }

    fn on_error_before_close(
        &mut self,
        _audio_stream: &mut dyn AudioOutputStreamSafe,
        error: OboeError,
    ) {
        log::warn!("Oboe async output on_error_before_close: {error:?}");
    }

    fn on_error_after_close(
        &mut self,
        _audio_stream: &mut dyn AudioOutputStreamSafe,
        error: OboeError,
    ) {
        log::warn!("Oboe async output on_error_after_close: {error:?} — scheduling automatic restart");
        self.reconnect_requested.store(true, Ordering::Release);
    }
}

pub struct ActiveAndroidStream {
    output_stream: AudioStreamAsync<Output, AsyncOutputCallback>,
    input_stream: Option<AndroidAsyncInput>,
    pub info: AndroidStreamInfo,
}

impl Drop for ActiveAndroidStream {
    fn drop(&mut self) {
        let _ = self.output_stream.stop();
        if let Some(in_s) = self.input_stream.as_mut() {
            in_s.stop_quiet();
        }
    }
}

/// Try opening an asynchronous callback-driven Android capture stream.
///
/// For USB-C OTG interfaces (Arturia MiniFuse 1, Focusrite Scarlett, etc.), prefers
/// `LowLatency + Shared` (Android AudioFlinger FAST capture track — cleanly unpacks 24-bit UAC2
/// and multi-channel USB descriptors without Android's USB Exclusive MMAP crackling bugs!).
/// At each tier, tries `Stereo f32` -> `Mono f32` -> `Stereo i16` -> `Mono i16`.
#[allow(clippy::too_many_arguments)]
fn try_open_android_input_async(
    input_device_id: Option<i32>,
    in_is_usb: bool,
    prefer_exclusive_usb: bool,
    safe_usb_mode: bool,
    target_sr: u32,
    in_ch_mode: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    callbacks_seen: Arc<AtomicU64>,
    observed_in_burst: Arc<AtomicU32>,
    reconnect_requested: Arc<AtomicBool>,
) -> Option<(AndroidAsyncInput, rtrb::Consumer<f32>, String)> {
    let mut attempts: Vec<(PerformanceMode, SharingMode, InputPreset, Option<i32>)> = Vec::new();
    if safe_usb_mode {
        attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Unprocessed, input_device_id));
        attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Generic, input_device_id));
        if input_device_id.is_some() {
            attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Generic, None));
        }
    } else if prefer_exclusive_usb || !in_is_usb {
        // Pure Direct (Exclusive MMAP bypass) or built-in/wired low-latency path:
        // Prefer Unprocessed -> VoicePerformance (no speech-band LPF/NS!) -> Generic.
        attempts.push((PerformanceMode::LowLatency, SharingMode::Exclusive, InputPreset::Unprocessed, input_device_id));
        attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, InputPreset::Unprocessed, input_device_id));
        attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, InputPreset::VoicePerformance, input_device_id));
        attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Unprocessed, input_device_id));
        attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Generic, input_device_id));
        if input_device_id.is_some() {
            attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, InputPreset::Unprocessed, None));
            attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Generic, None));
        }
    } else {
        // Default USB Fast path: LowLatency + Shared FAST track + Unprocessed/VoicePerformance
        // (avoids Xiaomi speech-call LPF/NS on Generic AND avoids USB Exclusive MMAP bugs).
        attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, InputPreset::Unprocessed, input_device_id));
        attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, InputPreset::VoicePerformance, input_device_id));
        attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Unprocessed, input_device_id));
        attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, InputPreset::Generic, input_device_id));
        attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Generic, input_device_id));
        if input_device_id.is_some() {
            attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, InputPreset::Unprocessed, None));
            attempts.push((PerformanceMode::None, SharingMode::Shared, InputPreset::Generic, None));
        }
    }

    for (perf, sharing, preset, dev_id) in attempts {
        // Helper closure to prepare common AAudio input builder attributes
        let make_core = || {
            let (prod, cons) = rtrb::RingBuffer::<f32>::new(FULL_DUPLEX_RING_CAPACITY);
            let in_sr_atomic = Arc::new(AtomicU32::new(0));
            let core = AsyncInputCore::new(
                prod,
                in_ch_mode.clone(),
                raw_in_peak_bits.clone(),
                callbacks_seen.clone(),
                observed_in_burst.clone(),
                in_sr_atomic.clone(),
                reconnect_requested.clone(),
                target_sr,
            );
            (core, cons, in_sr_atomic)
        };

        // 1) Stereo f32 (MiniFuse 1, Scarlett, stereo USB-C OTG)
        {
            let (core, cons, in_sr_atomic) = make_core();
            let mut b = AudioStreamBuilder::default()
                .set_direction::<Input>()
                .set_performance_mode(perf)
                .set_sharing_mode(sharing)
                .set_input_preset(preset)
                .set_sample_rate(target_sr as i32)
                .set_sample_rate_conversion_quality(SampleRateConversionQuality::Best)
                .set_channel_conversion_allowed(true)
                .set_format_conversion_allowed(true)
                .set_buffer_capacity_in_frames(4096)
                .set_format::<f32>()
                .set_channel_count::<Stereo>();
            if let Some(id) = dev_id {
                b = b.set_device_id(id);
            }
            if let Ok(mut s) = b.set_callback(InputStereoF32Cb(core)).open_stream() {
                let actual_sr = s.get_sample_rate().max(8_000) as u32;
                let burst = s.get_frames_per_burst().clamp(32, 2048) as u32;
                let actual_sharing = s.get_sharing_mode();
                let actual_preset = s.get_input_preset();
                in_sr_atomic.store(actual_sr, Ordering::Release);
                observed_in_burst.store(burst, Ordering::Release);
                if s.start().is_ok() {
                    let desc = format!(
                        "In 2ch f32 @{actual_sr}Hz ({actual_sharing:?}/{actual_preset:?}, b={burst})"
                    );
                    log::info!("Oboe async input opened: {desc} [{perf:?}/dev={dev_id:?}/api={:?}]", s.get_audio_api());
                    return Some((AndroidAsyncInput::StereoF32(s), cons, desc));
                }
            }
        }

        // 2) Mono f32 (mono USB-C adapters & built-in handset mic)
        {
            let (core, cons, in_sr_atomic) = make_core();
            let mut b = AudioStreamBuilder::default()
                .set_direction::<Input>()
                .set_performance_mode(perf)
                .set_sharing_mode(sharing)
                .set_input_preset(preset)
                .set_sample_rate(target_sr as i32)
                .set_sample_rate_conversion_quality(SampleRateConversionQuality::Best)
                .set_channel_conversion_allowed(true)
                .set_format_conversion_allowed(true)
                .set_buffer_capacity_in_frames(4096)
                .set_format::<f32>()
                .set_channel_count::<Mono>();
            if let Some(id) = dev_id {
                b = b.set_device_id(id);
            }
            if let Ok(mut s) = b.set_callback(InputMonoF32Cb(core)).open_stream() {
                let actual_sr = s.get_sample_rate().max(8_000) as u32;
                let burst = s.get_frames_per_burst().clamp(32, 2048) as u32;
                let actual_sharing = s.get_sharing_mode();
                let actual_preset = s.get_input_preset();
                in_sr_atomic.store(actual_sr, Ordering::Release);
                observed_in_burst.store(burst, Ordering::Release);
                if s.start().is_ok() {
                    let desc = format!(
                        "In 1ch f32 @{actual_sr}Hz ({actual_sharing:?}/{actual_preset:?}, b={burst})"
                    );
                    log::info!("Oboe async input opened: {desc} [{perf:?}/dev={dev_id:?}/api={:?}]", s.get_audio_api());
                    return Some((AndroidAsyncInput::MonoF32(s), cons, desc));
                }
            }
        }

        // 3) Stereo i16 fallback (USB HALs rejecting float32 capture)
        {
            let (core, cons, in_sr_atomic) = make_core();
            let mut b = AudioStreamBuilder::default()
                .set_direction::<Input>()
                .set_performance_mode(perf)
                .set_sharing_mode(sharing)
                .set_input_preset(preset)
                .set_sample_rate(target_sr as i32)
                .set_sample_rate_conversion_quality(SampleRateConversionQuality::Best)
                .set_channel_conversion_allowed(true)
                .set_format_conversion_allowed(true)
                .set_buffer_capacity_in_frames(4096)
                .set_format::<i16>()
                .set_channel_count::<Stereo>();
            if let Some(id) = dev_id {
                b = b.set_device_id(id);
            }
            if let Ok(mut s) = b.set_callback(InputStereoI16Cb(core)).open_stream() {
                let actual_sr = s.get_sample_rate().max(8_000) as u32;
                let burst = s.get_frames_per_burst().clamp(32, 2048) as u32;
                let actual_sharing = s.get_sharing_mode();
                let actual_preset = s.get_input_preset();
                in_sr_atomic.store(actual_sr, Ordering::Release);
                observed_in_burst.store(burst, Ordering::Release);
                if s.start().is_ok() {
                    let desc = format!(
                        "In 2ch i16 @{actual_sr}Hz ({actual_sharing:?}/{actual_preset:?}, b={burst})"
                    );
                    log::info!("Oboe async input opened: {desc} [{perf:?}/dev={dev_id:?}/api={:?}]", s.get_audio_api());
                    return Some((AndroidAsyncInput::StereoI16(s), cons, desc));
                }
            }
        }

        // 4) Mono i16 fallback
        {
            let (core, cons, in_sr_atomic) = make_core();
            let mut b = AudioStreamBuilder::default()
                .set_direction::<Input>()
                .set_performance_mode(perf)
                .set_sharing_mode(sharing)
                .set_input_preset(preset)
                .set_sample_rate(target_sr as i32)
                .set_sample_rate_conversion_quality(SampleRateConversionQuality::Best)
                .set_channel_conversion_allowed(true)
                .set_format_conversion_allowed(true)
                .set_buffer_capacity_in_frames(4096)
                .set_format::<i16>()
                .set_channel_count::<Mono>();
            if let Some(id) = dev_id {
                b = b.set_device_id(id);
            }
            if let Ok(mut s) = b.set_callback(InputMonoI16Cb(core)).open_stream() {
                let actual_sr = s.get_sample_rate().max(8_000) as u32;
                let burst = s.get_frames_per_burst().clamp(32, 2048) as u32;
                let actual_sharing = s.get_sharing_mode();
                let actual_preset = s.get_input_preset();
                in_sr_atomic.store(actual_sr, Ordering::Release);
                observed_in_burst.store(burst, Ordering::Release);
                if s.start().is_ok() {
                    let desc = format!(
                        "In 1ch i16 @{actual_sr}Hz ({actual_sharing:?}/{actual_preset:?}, b={burst})"
                    );
                    log::info!("Oboe async input opened: {desc} [{perf:?}/dev={dev_id:?}/api={:?}]", s.get_audio_api());
                    return Some((AndroidAsyncInput::MonoI16(s), cons, desc));
                }
            }
        }
    }

    log::warn!(
        "Oboe async input could not be opened on any Stereo/Mono f32/i16 tier (dev={input_device_id:?}, usb={in_is_usb})"
    );
    None
}

#[allow(clippy::too_many_arguments)]
fn open_output_with_ladder(
    output_device_id: Option<i32>,
    out_is_usb: bool,
    prefer_exclusive_usb: bool,
    safe_usb_mode: bool,
    requested_sr: Option<i32>,
    runner_sr: f32,
    runner_builder: &impl Fn(f32) -> StandaloneDspRunner,
    pending_puller: Arc<Mutex<Option<AdaptiveRingPuller>>>,
    actual_out_block_frames: Arc<AtomicU32>,
    reconnect_requested: Arc<AtomicBool>,
) -> Result<AudioStreamAsync<Output, AsyncOutputCallback>, String> {
    let mut attempts: Vec<(PerformanceMode, SharingMode, Option<i32>)> = Vec::new();
    if safe_usb_mode {
        attempts.push((PerformanceMode::None, SharingMode::Shared, output_device_id));
        if output_device_id.is_some() {
            attempts.push((PerformanceMode::None, SharingMode::Shared, None));
        }
    } else if prefer_exclusive_usb || !out_is_usb {
        // Pure Direct mode (or built-in/wired): Exclusive MMAP bypasses Xiaomi Dolby Atmos & MiSound!
        attempts.push((PerformanceMode::LowLatency, SharingMode::Exclusive, output_device_id));
        attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, output_device_id));
        attempts.push((PerformanceMode::None, SharingMode::Shared, output_device_id));
        if output_device_id.is_some() {
            attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, None));
            attempts.push((PerformanceMode::None, SharingMode::Shared, None));
        }
    } else {
        // USB-C OTG default: LowLatency + Shared + Usage::Game (FAST mixer, skips Dolby Media EQ!)
        attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, output_device_id));
        attempts.push((PerformanceMode::None, SharingMode::Shared, output_device_id));
        if output_device_id.is_some() {
            attempts.push((PerformanceMode::LowLatency, SharingMode::Shared, None));
            attempts.push((PerformanceMode::None, SharingMode::Shared, None));
        }
    }

    let mut last_err = String::from("no output attempt ran");
    for (perf, sharing, dev_id) in attempts {
        let mut out_builder = AudioStreamBuilder::default()
            .set_direction::<Output>()
            .set_performance_mode(perf)
            .set_sharing_mode(sharing)
            // Usage::Game bypasses heavy Xiaomi HyperOS Media Dolby Atmos / MiSound EQ processing!
            .set_usage(Usage::Game)
            .set_content_type(ContentType::Music)
            .set_channel_conversion_allowed(true)
            .set_format_conversion_allowed(true)
            // High-precision polyphase SincResampler if hardware differs from 48 kHz (0 overhead when native 48 kHz!)
            .set_sample_rate_conversion_quality(SampleRateConversionQuality::Best)
            .set_format::<f32>()
            .set_channel_count::<Stereo>();

        if let Some(sr) = requested_sr {
            out_builder = out_builder.set_sample_rate(sr);
        }
        if let Some(id) = dev_id {
            out_builder = out_builder.set_device_id(id);
        }

        // Leave frames_per_callback Unspecified so AAudio delivers exact native hardware bursts
        // without an extra FixedBlockAdapter (per official Google Oboe USB guidelines).
        let cb = AsyncOutputCallback {
            runner: runner_builder(runner_sr),
            pending_puller: pending_puller.clone(),
            puller_loaded: false,
            puller: None,
            actual_out_block_frames: actual_out_block_frames.clone(),
            reconnect_requested: reconnect_requested.clone(),
            last_hw_xruns: 0,
            in_mono_scratch: vec![0.0_f32; MAX_AUDIO_FRAMES],
            out_l_scratch: vec![0.0_f32; MAX_AUDIO_FRAMES],
            out_r_scratch: vec![0.0_f32; MAX_AUDIO_FRAMES],
        };

        match out_builder.set_callback(cb).open_stream() {
            Ok(stream) => {
                log::info!(
                    "Oboe async output opened @ {} Hz ({perf:?}/{:?}/Usage={:?}/API={:?}, dev={dev_id:?})",
                    stream.get_sample_rate(),
                    stream.get_sharing_mode(),
                    stream.get_usage(),
                    stream.get_audio_api(),
                );
                return Ok(stream);
            }
            Err(e) => {
                last_err = format!("Oboe output ({perf:?}/{sharing:?}/dev={dev_id:?}) failed: {e:?}");
            }
        }
    }
    Err(last_err)
}

impl ActiveAndroidStream {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        input_device_id: Option<i32>,
        output_device_id: Option<i32>,
        in_is_usb: bool,
        out_is_usb: bool,
        prefer_exclusive_usb: bool,
        safe_usb_mode: bool,
        desired_sr: u32,
        buf_pref: BufferSizePref,
        enable_input: bool,
        runner_builder: impl Fn(f32) -> StandaloneDspRunner,
        in_ch_mode: Arc<AtomicU8>,
        raw_in_peak_bits: Arc<AtomicU32>,
        actual_out_block_frames: Arc<AtomicU32>,
        callbacks_seen: Arc<AtomicU64>,
        reconnect_requested: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let hints = get_android_hints();
        // CRITICAL: NAM A2+ neural amp weights & LivingCab 8192 IR are calibrated at 48,000 Hz!
        // Always explicitly request desired_sr (default 48,000 Hz) with Best polyphase SRC so
        // Xiaomi Hi-Res USB Audio HAL never shifts our 48 kHz amp/cab to 96/192 kHz!
        let target_sr = if desired_sr == 44_100 || desired_sr == 48_000 || desired_sr == 96_000 {
            desired_sr
        } else {
            48_000
        };
        let requested_out_sr = Some(target_sr as i32);
        let initial_guess_sr = target_sr;

        let pending_puller: Arc<Mutex<Option<AdaptiveRingPuller>>> = Arc::new(Mutex::new(None));

        // 1. Open Output stream FIRST (official Oboe full-duplex ordering) to discover exact hardware rate & burst.
        let mut output_stream = open_output_with_ladder(
            output_device_id,
            out_is_usb,
            prefer_exclusive_usb,
            safe_usb_mode,
            requested_out_sr,
            initial_guess_sr as f32,
            &runner_builder,
            pending_puller.clone(),
            actual_out_block_frames.clone(),
            reconnect_requested.clone(),
        )?;

        let mut actual_out_sr = output_stream.get_sample_rate().max(8_000) as u32;
        if actual_out_sr != initial_guess_sr {
            // Re-open once with GuitarRig calibrated to the exact negotiated hardware sample rate!
            log::info!(
                "Oboe output negotiated {actual_out_sr} Hz (vs {initial_guess_sr} Hz target) — matching DSP rate"
            );
            drop(output_stream);
            output_stream = open_output_with_ladder(
                output_device_id,
                out_is_usb,
                prefer_exclusive_usb,
                safe_usb_mode,
                Some(actual_out_sr as i32),
                actual_out_sr as f32,
                &runner_builder,
                pending_puller.clone(),
                actual_out_block_frames.clone(),
                reconnect_requested.clone(),
            )?;
            actual_out_sr = output_stream.get_sample_rate().max(8_000) as u32;
        }

        let out_burst = output_stream.get_frames_per_burst().clamp(32, 2048) as u32;
        let out_capacity = output_stream.get_buffer_capacity_in_frames().max(out_burst as i32);

        // Safe USB/internal output buffer tuning (multiple of actual hardware burst, zero XRUNs!)
        let desired_out_buf = match buf_pref {
            BufferSizePref::Auto => {
                if safe_usb_mode {
                    (out_burst as i32 * 4).max(512)
                } else if out_is_usb {
                    (out_burst as i32 * 3).max(256)
                } else {
                    (out_burst as i32 * 2).max(192)
                }
            }
            BufferSizePref::Fixed(n) => {
                let b = out_burst as i32;
                let mult = ((n as i32 + b - 1) / b).max(2);
                mult * b
            }
        };
        let target_out_buf = desired_out_buf.min(out_capacity);
        let actual_out_buf = output_stream
            .set_buffer_size_in_frames(target_out_buf)
            .unwrap_or(target_out_buf)
            .max(out_burst as i32) as u32;

        // 2. Open & start Asynchronous Input stream targeting `actual_out_sr`
        let observed_in_burst = Arc::new(AtomicU32::new(out_burst));
        let mut input_stream: Option<AndroidAsyncInput> = None;
        let mut input_sr = actual_out_sr;
        let mut input_channels = 0_u16;
        let mut in_burst = out_burst;
        let mut in_diag = String::from("In: off");

        if enable_input && hints.record_permission_granted {
            if let Some((mut in_s, consumer, diag)) = try_open_android_input_async(
                input_device_id,
                in_is_usb,
                prefer_exclusive_usb,
                safe_usb_mode,
                actual_out_sr,
                in_ch_mode,
                raw_in_peak_bits,
                callbacks_seen,
                observed_in_burst.clone(),
                reconnect_requested,
            ) {
                input_sr = in_s.sample_rate();
                input_channels = in_s.channel_count();
                in_burst = in_s.frames_per_burst();
                in_diag = diag;

                let init_cushion = compute_android_initial_cushion(
                    in_burst,
                    out_burst,
                    in_is_usb || out_is_usb,
                    safe_usb_mode,
                    buf_pref,
                );
                let puller = AdaptiveRingPuller::new(
                    consumer,
                    observed_in_burst,
                    out_burst as usize,
                    init_cushion,
                );
                *pending_puller.lock() = Some(puller);
                input_stream = Some(in_s);
            }
        }

        // 3. Start Output stream AFTER input & ring puller are armed
        output_stream
            .start()
            .map_err(|e| format!("Oboe start output stream failed: {e:?}"))?;

        let exclusive_mode = output_stream.get_sharing_mode() == SharingMode::Exclusive;
        let sharing_lbl = if exclusive_mode { "Exclusive" } else { "Shared" };
        let cushion_est = compute_android_initial_cushion(
            in_burst,
            out_burst,
            in_is_usb || out_is_usb,
            safe_usb_mode,
            buf_pref,
        ) as u32;
        let estimated_rt_latency_samples = actual_out_buf + cushion_est;
        let diagnostic_summary = format!(
            "{in_diag} -> Out 2ch f32 @{actual_out_sr}Hz ({sharing_lbl}/Game, buf={actual_out_buf}, ring={cushion_est})"
        );
        log::info!("CleanRoom Android AAudio full-duplex active: {diagnostic_summary}");

        let input_active = input_stream.is_some();
        Ok(Self {
            output_stream,
            input_stream,
            info: AndroidStreamInfo {
                sample_rate: actual_out_sr,
                input_sample_rate: input_sr,
                frames_per_burst: out_burst,
                estimated_rt_latency_samples,
                exclusive_mode,
                input_active,
                input_channels,
                output_channels: 2,
                diagnostic_summary,
            },
        })
    }
}
