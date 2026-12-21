//! Direct Hardware ALSA (`hw:X,0`) Full-Duplex Engine for Raspberry Pi 5 & Headless Linux.
//!
//! Bypasses desktop sound servers completely for dedicated pedalboard / kiosk rigs:
//! - Links capture & playback PCM handles (`S32_LE` / `S16_LE` / `FLOAT_LE`)
//! - Dedicated `SCHED_FIFO` real-time thread (`rt_prio::promote_current_thread_for_audio`)
//! - Rock-solid 48 kHz @ 64–128 frame periods (~3–5 ms hardware round-trip on USB Class 2.0 / HATs).

#![cfg(target_os = "linux")]

use crate::rt_prio;
use crate::runner::StandaloneDspRunner;
use alsa::pcm::{Access, Format, HwParams, PCM};
use alsa::{Direction, ValueOr};
use rig_state::{BufferSizePref, InputChannelMode, UiTelemetry};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

pub struct AlsaDirectInfo {
    pub device_name: String,
    pub sample_rate: u32,
    pub period_frames: u32,
    pub rt_priority: bool,
    pub in_channels: u16,
    pub out_channels: u16,
}

pub struct ActiveAlsaDirectStream {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub info: AlsaDirectInfo,
}

impl Drop for ActiveAlsaDirectStream {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Enumerate direct ALSA hardware cards (`plughw:card,0` / `hw:card,0`) suitable for RPi 5 / Linux.
pub fn enumerate_alsa_hw_cards() -> Vec<String> {
    let mut out = Vec::new();
    for card in alsa::card::Iter::new().flatten() {
        let idx = card.get_index();
        let name = card.get_name().unwrap_or_else(|_| format!("Card {idx}"));
        out.push(format!("hw:{idx},0 ({name})"));
    }
    out
}

fn extract_alsa_device_id(label: &str) -> &str {
    label.split_whitespace().next().unwrap_or("default")
}

#[derive(Clone, Copy)]
enum NegotiatedFmt {
    Float32,
    Int32,
    Int16,
}

fn configure_pcm(
    pcm: &PCM,
    desired_sr: u32,
    period_frames: u32,
    desired_ch: u32,
) -> Result<(u32, u32, u32, NegotiatedFmt), String> {
    let hwp = HwParams::any(pcm).map_err(|e| format!("HwParams::any: {e}"))?;
    hwp.set_access(Access::RWInterleaved)
        .map_err(|e| format!("set_access: {e}"))?;

    let fmt = if hwp.set_format(Format::FloatLE).is_ok() {
        NegotiatedFmt::Float32
    } else if hwp.set_format(Format::s32()).is_ok() {
        NegotiatedFmt::Int32
    } else if hwp.set_format(Format::s16()).is_ok() {
        NegotiatedFmt::Int16
    } else {
        return Err("No supported ALSA PCM format (FloatLE / S32_LE / S16_LE)".to_owned());
    };

    let sr = hwp
        .set_rate_near(desired_sr, ValueOr::Nearest)
        .map_err(|e| format!("set_rate_near: {e}"))?;
    let ch = hwp
        .set_channels_near(desired_ch)
        .map_err(|e| format!("set_channels_near: {e}"))?;
    let period = hwp
        .set_period_size_near(period_frames as alsa::pcm::Frames, ValueOr::Nearest)
        .map_err(|e| format!("set_period_size_near: {e}"))? as u32;
    let _ = hwp.set_periods_near(2, ValueOr::Nearest);
    pcm.hw_params(&hwp)
        .map_err(|e| format!("apply hw_params: {e}"))?;

    let swp = pcm
        .sw_params_current()
        .map_err(|e| format!("sw_params_current: {e}"))?;
    let _ = swp.set_start_threshold(period as alsa::pcm::Frames);
    let _ = swp.set_avail_min(period as alsa::pcm::Frames);
    let _ = pcm.sw_params(&swp);

    Ok((sr, ch, period, fmt))
}

impl ActiveAlsaDirectStream {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        device_label: &str,
        desired_sr: u32,
        buf_pref: BufferSizePref,
        enable_input: bool,
        runner_builder: impl FnOnce(f32) -> StandaloneDspRunner + Send + 'static,
        telemetry: Arc<UiTelemetry>,
        in_ch_mode: Arc<AtomicU8>,
        raw_in_peak_bits: Arc<AtomicU32>,
        actual_out_block_frames: Arc<AtomicU32>,
        callbacks_seen: Arc<AtomicU64>,
        failed: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let dev_id = extract_alsa_device_id(device_label).to_owned();
        let req_period = match buf_pref {
            BufferSizePref::Auto => 64,
            BufferSizePref::Fixed(n) => n.clamp(32, 1024),
        };

        let out_pcm = PCM::new(&dev_id, Direction::Playback, false)
            .map_err(|e| format!("ALSA playback open '{dev_id}': {e}"))?;
        let (out_sr, out_ch, out_period, out_fmt) =
            configure_pcm(&out_pcm, desired_sr, req_period, 2)?;

        let in_pcm_opt = if enable_input {
            match PCM::new(&dev_id, Direction::Capture, false) {
                Ok(cap) => match configure_pcm(&cap, out_sr, out_period, 2) {
                    Ok((_, in_ch, _, in_fmt)) => Some((cap, in_ch, in_fmt)),
                    Err(_) => None,
                },
                Err(_) => None,
            }
        } else {
            None
        };

        let in_ch_count = in_pcm_opt.as_ref().map(|(_, c, _)| *c as u16).unwrap_or(0);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = stop_flag.clone();
        let rt_flag = Arc::new(AtomicBool::new(false));
        let rt_clone = rt_flag.clone();

        let (ready_tx, ready_rx) = crossbeam::channel::bounded::<bool>(1);
        let handle = std::thread::Builder::new()
            .name("alsa-direct-rt".to_owned())
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                let rt_ok = rt_prio::promote_current_thread_for_audio();
                rt_clone.store(rt_ok, Ordering::Relaxed);
                let _ = ready_tx.send(rt_ok);

                let mut runner = runner_builder(out_sr as f32);
                let n = out_period as usize;
                let out_ch_u = out_ch as usize;
                let mut in_mono = vec![0.0_f32; n];
                let mut out_l = vec![0.0_f32; n];
                let mut out_r = vec![0.0_f32; n];
                let mut f32_out = vec![0.0_f32; n * out_ch_u];
                let mut i32_out = vec![0_i32; n * out_ch_u];
                let mut i16_out = vec![0_i16; n * out_ch_u];

                let in_ch_u = in_pcm_opt
                    .as_ref()
                    .map(|(_, c, _)| *c as usize)
                    .unwrap_or(1)
                    .max(1);
                let mut f32_in = vec![0.0_f32; n * in_ch_u];
                let mut i32_in = vec![0_i32; n * in_ch_u];
                let mut i16_in = vec![0_i16; n * in_ch_u];

                let mut raw_peak_env = 0.0_f32;
                let raw_peak_decay =
                    (-(n as f32) / (0.120 * (out_sr as f32).max(1.0))).exp();

                let _ = out_pcm.prepare();
                if let Some((ref cap, _, _)) = in_pcm_opt {
                    let _ = cap.prepare();
                    let _ = cap.start();
                }

                while !stop_clone.load(Ordering::Relaxed) {
                    actual_out_block_frames.store(n as u32, Ordering::Relaxed);
                    callbacks_seen.fetch_add(1, Ordering::Relaxed);

                    let mut blk_peak = 0.0_f32;
                    if let Some((ref cap, _, in_fmt)) = in_pcm_opt {
                        let mode = InputChannelMode::from_u8(in_ch_mode.load(Ordering::Relaxed));
                        let read_ok = match in_fmt {
                            NegotiatedFmt::Float32 => cap.io_f32().and_then(|io| io.readi(&mut f32_in)),
                            NegotiatedFmt::Int32 => cap.io_i32().and_then(|io| io.readi(&mut i32_in)),
                            NegotiatedFmt::Int16 => cap.io_i16().and_then(|io| io.readi(&mut i16_in)),
                        };
                        match read_ok {
                            Ok(frames) => {
                                let count = frames.min(n);
                                for i in 0..count {
                                    let base = i * in_ch_u;
                                    let (s0, s1) = match in_fmt {
                                        NegotiatedFmt::Float32 => (
                                            f32_in[base],
                                            if in_ch_u >= 2 { f32_in[base + 1] } else { f32_in[base] },
                                        ),
                                        NegotiatedFmt::Int32 => (
                                            (i32_in[base] as f64 / 2_147_483_648.0) as f32,
                                            if in_ch_u >= 2 {
                                                (i32_in[base + 1] as f64 / 2_147_483_648.0) as f32
                                            } else {
                                                (i32_in[base] as f64 / 2_147_483_648.0) as f32
                                            },
                                        ),
                                        NegotiatedFmt::Int16 => (
                                            i16_in[base] as f32 / 32768.0,
                                            if in_ch_u >= 2 {
                                                i16_in[base + 1] as f32 / 32768.0
                                            } else {
                                                i16_in[base] as f32 / 32768.0
                                            },
                                        ),
                                    };
                                    let s = match mode {
                                        InputChannelMode::Ch1 => s0,
                                        InputChannelMode::Ch2 => s1,
                                        InputChannelMode::SumLR => 0.5 * (s0 + s1),
                                    };
                                    in_mono[i] = s;
                                    blk_peak = blk_peak.max(s.abs());
                                }
                                in_mono[count..n].fill(0.0);
                            }
                            Err(e) => {
                                telemetry.record_xrun();
                                if cap.try_recover(e, true).is_err() {
                                    failed.store(true, Ordering::Relaxed);
                                    break;
                                }
                                in_mono.fill(0.0);
                            }
                        }
                    } else {
                        in_mono.fill(0.0);
                    }

                    raw_peak_env = blk_peak.max(raw_peak_env * raw_peak_decay);
                    raw_in_peak_bits.store(raw_peak_env.to_bits(), Ordering::Relaxed);

                    runner.process_mono_to_stereo(&in_mono, &mut out_l, &mut out_r);

                    let write_res = match out_fmt {
                        NegotiatedFmt::Float32 => {
                            for i in 0..n {
                                let base = i * out_ch_u;
                                if out_ch_u == 1 {
                                    f32_out[base] = 0.5 * (out_l[i] + out_r[i]);
                                } else {
                                    f32_out[base] = out_l[i];
                                    f32_out[base + 1] = out_r[i];
                                }
                            }
                            out_pcm.io_f32().and_then(|io| io.writei(&f32_out))
                        }
                        NegotiatedFmt::Int32 => {
                            for i in 0..n {
                                let base = i * out_ch_u;
                                let ql = (out_l[i].clamp(-1.0, 1.0) as f64 * 2_147_483_647.0) as i32;
                                let qr = (out_r[i].clamp(-1.0, 1.0) as f64 * 2_147_483_647.0) as i32;
                                if out_ch_u == 1 {
                                    i32_out[base] = ql / 2 + qr / 2;
                                } else {
                                    i32_out[base] = ql;
                                    i32_out[base + 1] = qr;
                                }
                            }
                            out_pcm.io_i32().and_then(|io| io.writei(&i32_out))
                        }
                        NegotiatedFmt::Int16 => {
                            for i in 0..n {
                                let base = i * out_ch_u;
                                let ql = (out_l[i].clamp(-1.0, 1.0) * 32767.0) as i16;
                                let qr = (out_r[i].clamp(-1.0, 1.0) * 32767.0) as i16;
                                if out_ch_u == 1 {
                                    i16_out[base] = (ql / 2).saturating_add(qr / 2);
                                } else {
                                    i16_out[base] = ql;
                                    i16_out[base + 1] = qr;
                                }
                            }
                            out_pcm.io_i16().and_then(|io| io.writei(&i16_out))
                        }
                    };

                    if let Err(e) = write_res {
                        telemetry.record_xrun();
                        if out_pcm.try_recover(e, true).is_err() {
                            failed.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn ALSA RT thread: {e}"))?;

        let rt_priority = ready_rx.recv().unwrap_or(false);

        Ok(Self {
            stop_flag,
            handle: Some(handle),
            info: AlsaDirectInfo {
                device_name: device_label.to_owned(),
                sample_rate: out_sr,
                period_frames: out_period,
                rt_priority,
                in_channels: in_ch_count,
                out_channels: out_ch as u16,
            },
        })
    }
}
