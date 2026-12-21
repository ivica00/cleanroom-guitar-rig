//! Synchronous Full-Duplex JACK / PipeWire-JACK Backend for Linux Desktop & Raspberry Pi 5.
//!
//! Runs directly inside PipeWire's or JACK2's real-time process graph:
//! - Single synchronized full-duplex callback (`0` samples ring-buffer lag!)
//! - Works seamlessly on Raspberry Pi OS Bookworm/Trixie & desktop Linux via `pipewire-jack`
//! - Auto-connects `system:capture_1..2` -> `in_1..2` and `out_l..r` -> `system:playback_1..2`
//! - Reports exact graph buffer size, sample rate, and XRUN notifications cleanly.

#![cfg(all(target_os = "linux", feature = "jack-backend"))]

use crate::runner::StandaloneDspRunner;
use rig_state::{InputChannelMode, UiTelemetry};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

pub struct JackStreamInfo {
    pub sample_rate: u32,
    pub buffer_size: u32,
    pub in_connected: bool,
}

struct JackNotifier {
    telemetry: Arc<UiTelemetry>,
    failed: Arc<AtomicBool>,
}

impl jack::NotificationHandler for JackNotifier {
    fn xrun(&mut self, _: &jack::Client) -> jack::Control {
        self.telemetry.record_xrun();
        jack::Control::Continue
    }

    fn shutdown(&mut self, _status: jack::ClientStatus, _reason: &str) {
        self.failed.store(true, Ordering::Relaxed);
    }
}

pub struct ActiveJackStream {
    _async_client: jack::AsyncClient<JackNotifier, JackProcessHandler>,
    pub info: JackStreamInfo,
}

struct JackProcessHandler {
    in_1: jack::Port<jack::AudioIn>,
    in_2: jack::Port<jack::AudioIn>,
    out_l: jack::Port<jack::AudioOut>,
    out_r: jack::Port<jack::AudioOut>,
    enable_input: bool,
    runner: StandaloneDspRunner,
    in_ch_mode: Arc<AtomicU8>,
    raw_in_peak_bits: Arc<AtomicU32>,
    actual_out_block_frames: Arc<AtomicU32>,
    callbacks_seen: Arc<AtomicU64>,
    raw_peak_env: f32,
    raw_peak_decay: f32,
    in_mono_scratch: Vec<f32>,
}

impl jack::ProcessHandler for JackProcessHandler {
    fn process(&mut self, _client: &jack::Client, ps: &jack::ProcessScope) -> jack::Control {
        let out_l = self.out_l.as_mut_slice(ps);
        let out_r = self.out_r.as_mut_slice(ps);
        let n = out_l.len().min(out_r.len()).min(self.in_mono_scratch.len());
        if n == 0 {
            return jack::Control::Continue;
        }
        self.actual_out_block_frames
            .store(n as u32, Ordering::Relaxed);
        self.callbacks_seen.fetch_add(1, Ordering::Relaxed);

        let mut blk_raw_peak = 0.0_f32;
        if !self.enable_input {
            self.in_mono_scratch[..n].fill(0.0);
        } else {
            let s1 = self.in_1.as_slice(ps);
            let s2 = self.in_2.as_slice(ps);
            let mode = InputChannelMode::from_u8(self.in_ch_mode.load(Ordering::Relaxed));
            for i in 0..n {
                let a = s1.get(i).copied().unwrap_or(0.0);
                let b = s2.get(i).copied().unwrap_or(a);
                let s = match mode {
                    InputChannelMode::Ch1 => a,
                    InputChannelMode::Ch2 => b,
                    InputChannelMode::SumLR => 0.5 * (a + b),
                };
                self.in_mono_scratch[i] = s;
                let abs = s.abs();
                if abs > blk_raw_peak {
                    blk_raw_peak = abs;
                }
            }
        }

        self.raw_peak_env = blk_raw_peak.max(self.raw_peak_env * self.raw_peak_decay);
        self.raw_in_peak_bits
            .store(self.raw_peak_env.to_bits(), Ordering::Relaxed);

        self.runner.process_mono_to_stereo(
            &self.in_mono_scratch[..n],
            &mut out_l[..n],
            &mut out_r[..n],
        );
        jack::Control::Continue
    }
}

impl ActiveJackStream {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        enable_input: bool,
        runner_builder: impl FnOnce(f32) -> StandaloneDspRunner,
        telemetry: Arc<UiTelemetry>,
        in_ch_mode: Arc<AtomicU8>,
        raw_in_peak_bits: Arc<AtomicU32>,
        actual_out_block_frames: Arc<AtomicU32>,
        callbacks_seen: Arc<AtomicU64>,
        failed: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let (client, _status) =
            jack::Client::new("CleanRoomGuitarRig", jack::ClientOptions::NO_START_SERVER)
                .map_err(|e| format!("JACK/PipeWire client connect failed: {e:?}"))?;

        let sr = client.sample_rate() as u32;
        let buf_sz = client.buffer_size();

        let in_1 = client
            .register_port("in_1", jack::AudioIn::default())
            .map_err(|e| format!("register in_1: {e:?}"))?;
        let in_2 = client
            .register_port("in_2", jack::AudioIn::default())
            .map_err(|e| format!("register in_2: {e:?}"))?;
        let out_l = client
            .register_port("out_l", jack::AudioOut::default())
            .map_err(|e| format!("register out_l: {e:?}"))?;
        let out_r = client
            .register_port("out_r", jack::AudioOut::default())
            .map_err(|e| format!("register out_r: {e:?}"))?;

        let in_1_name = in_1.name().unwrap_or_default();
        let in_2_name = in_2.name().unwrap_or_default();
        let out_l_name = out_l.name().unwrap_or_default();
        let out_r_name = out_r.name().unwrap_or_default();

        let runner = runner_builder(sr as f32);
        let max_scratch = (buf_sz as usize).max(4096);
        let raw_peak_decay =
            (-(buf_sz.max(32) as f32) / (0.120 * (sr as f32).max(1.0))).exp();

        let handler = JackProcessHandler {
            in_1,
            in_2,
            out_l,
            out_r,
            enable_input,
            runner,
            in_ch_mode,
            raw_in_peak_bits,
            actual_out_block_frames,
            callbacks_seen,
            raw_peak_env: 0.0,
            raw_peak_decay,
            in_mono_scratch: vec![0.0_f32; max_scratch],
        };

        let notifier = JackNotifier { telemetry, failed };
        let async_client = client
            .activate_async(notifier, handler)
            .map_err(|e| format!("activate JACK client: {e:?}"))?;

        // Best-effort auto-connection to system physical ports (PipeWire / JACK2)
        let c = async_client.as_client();
        let cap_ports = c.ports(
            None,
            Some(jack::jack_sys::FLOAT_MONO_AUDIO),
            jack::PortFlags::IS_OUTPUT | jack::PortFlags::IS_PHYSICAL,
        );
        let play_ports = c.ports(
            None,
            Some(jack::jack_sys::FLOAT_MONO_AUDIO),
            jack::PortFlags::IS_INPUT | jack::PortFlags::IS_PHYSICAL,
        );

        let mut in_connected = false;
        if enable_input {
            if let Some(p0) = cap_ports.first() {
                if c.connect_ports_by_name(p0, &in_1_name).is_ok() {
                    in_connected = true;
                }
            }
            if let Some(p1) = cap_ports.get(1) {
                let _ = c.connect_ports_by_name(p1, &in_2_name);
            }
        }
        if let Some(p0) = play_ports.first() {
            let _ = c.connect_ports_by_name(&out_l_name, p0);
        }
        if let Some(p1) = play_ports.get(1).or_else(|| play_ports.first()) {
            let _ = c.connect_ports_by_name(&out_r_name, p1);
        }

        Ok(Self {
            _async_client: async_client,
            info: JackStreamInfo {
                sample_rate: sr,
                buffer_size: buf_sz,
                in_connected,
            },
        })
    }
}
