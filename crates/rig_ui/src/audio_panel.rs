//! Standalone Floating Multi-Platform Audio I/O Settings Panel (`egui 0.31`).
//!
//! Displays platform-appropriate audio drivers (ASIO / WASAPI on Windows, CoreAudio on macOS,
//! PipeWire-JACK / ALSA Direct / ALSA Shared on Linux & Raspberry Pi 5, Oboe/AAudio on Android),
//! real-time CPU load %, XRUN counter, live hardware DI meter, sample rate, and buffer size.

use crate::skin::{
    linear_to_dbfs, paint_segmented_meter_bar, safe_screen_rect, ACCENT_AMBER, ACCENT_CYAN,
    BAR_BORDER, LED_DIM, LED_GREEN, LED_RED, PILL_BG, PILL_BG_HOVER, TEXT_MUTED, TEXT_PRIMARY,
    TOP_BAR_HEIGHT, TOUCH_TOP_BAR_HEIGHT, VECTOR_ACTIVE,
};
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, CursorIcon, FontId, Order, Rect, RichText, Sense,
    Stroke, StrokeKind,
};
use rig_state::{
    AudioControllerBridge, AudioDriverKind, BufferSizePref, InputChannelMode, InputStreamState,
    OutputStreamState, SafeAreaInsets, UiTelemetry,
};

pub fn draw_audio_settings_panel(
    ui: &egui::Ui,
    audio: &dyn AudioControllerBridge,
    telemetry: &UiTelemetry,
    panel_open: &mut bool,
    touch_mode: bool,
    safe: SafeAreaInsets,
) {
    let snap = audio.snapshot();
    let raw_in_db = linear_to_dbfs(audio.raw_input_peak());
    let actual_blk = audio.actual_output_block_frames();
    let sr = snap.active_sample_rate.max(1);
    let blk_ms = (actual_blk as f32) * 1000.0 / (sr as f32);
    let cpu_pct = telemetry.cpu_load_pct();
    let xruns = telemetry.xruns();

    let top_h = if touch_mode {
        TOUCH_TOP_BAR_HEIGHT
    } else {
        TOP_BAR_HEIGHT
    };
    let screen = safe_screen_rect(ui.ctx(), safe).shrink(8.0);
    let anchor = pos2(screen.right() - 4.0, screen.top() + top_h + 6.0);
    let panel_w = 476.0_f32.min((screen.width() - 12.0).max(280.0));
    let max_body_h = (screen.height() - top_h - 68.0).max(180.0);
    let row_h = if touch_mode { 28.0 } else { 22.0 };

    egui::Area::new(ui.id().with("standalone_audio_panel"))
        .order(Order::Foreground)
        .pivot(Align2::RIGHT_TOP)
        .fixed_pos(anchor)
        .constrain_to(screen)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(15, 17, 23, 246))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(14, 12))
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(245, 158, 11, 145),
                ))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 6],
                    blur: 18,
                    spread: 2,
                    color: Color32::from_black_alpha(175),
                })
                .show(ui, |ui| {
                    ui.set_width(panel_w);
                    ui.spacing_mut().item_spacing = vec2(8.0, 8.0);

                    // --- Header ---
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("AUDIO I/O SETTINGS")
                                .size(11.5)
                                .strong()
                                .color(ACCENT_AMBER),
                        );
                        ui.label(
                            RichText::new("·  Saved automatically")
                                .size(10.0)
                                .color(TEXT_MUTED),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let close_btn = egui::Button::new(
                                RichText::new("×").size(14.0).color(TEXT_MUTED),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE)
                            .min_size(vec2(22.0, 22.0));
                            if ui
                                .add(close_btn)
                                .on_hover_text("Close Audio Settings")
                                .clicked()
                            {
                                *panel_open = false;
                            }

                            let refresh_btn = egui::Button::new(
                                RichText::new("Refresh").size(10.5).color(TEXT_PRIMARY),
                            )
                            .fill(PILL_BG)
                            .stroke(Stroke::new(1.0_f32, BAR_BORDER))
                            .corner_radius(CornerRadius::same(4))
                            .min_size(vec2(64.0, row_h));
                            if ui
                                .add(refresh_btn)
                                .on_hover_text("Re-scan USB audio interfaces & reconnect saved input")
                                .clicked()
                            {
                                audio.refresh_devices();
                            }
                        });
                    });

                    let (sep, _) = ui.allocate_exact_size(vec2(panel_w, 1.0), Sense::empty());
                    ui.painter().line_segment(
                        [sep.left_center(), sep.right_center()],
                        Stroke::new(1.0_f32, BAR_BORDER),
                    );

                    // Scrollable body guarantees full access on compact 20:9 phones (e.g. Xiaomi 14 400 dp height)
                    egui::ScrollArea::vertical()
                        .id_salt("audio_panel_outer_scroll")
                        .max_height(max_body_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                    // --- Live Status Banner + RT/CPU/XRUN Badges ---
                    let (status_col, status_text) = match (&snap.output_state, &snap.input_state) {
                        (OutputStreamState::Error(e), _) => (LED_RED, format!("Output error: {e}")),
                        (OutputStreamState::NoDevicesAvailable, _) => (
                            LED_RED,
                            "No audio output device available (UI remains active)".to_owned(),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::Active(in_dev)) => {
                            let drv = snap.active_driver_kind.label();
                            let rate_note = if snap.active_driver_kind == AudioDriverKind::CpalShared
                                && snap.active_input_sample_rate != snap.active_sample_rate
                            {
                                format!(
                                    "{} Hz (in {} Hz resampled)",
                                    snap.active_sample_rate, snap.active_input_sample_rate
                                )
                            } else {
                                format!("{} Hz", snap.active_sample_rate)
                            };
                            let lat_note = if snap.reported_rt_latency_samples > 0 {
                                let rt_ms = snap.reported_rt_latency_samples as f32 * 1000.0
                                    / (sr as f32);
                                format!(" · {actual_blk} smp · RT {rt_ms:.1} ms")
                            } else if actual_blk > 0 {
                                format!(" · {actual_blk} smp ({blk_ms:.1} ms)")
                            } else {
                                String::new()
                            };
                            (LED_GREEN, format!("{drv}: {in_dev} · {rate_note}{lat_note}"))
                        }
                        (OutputStreamState::Active(_), InputStreamState::PermissionRequired) => (
                            LED_RED,
                            "OS audio input permission required — enable Microphone access & click Refresh"
                                .to_owned(),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::MissingSaved(saved)) => (
                            ACCENT_AMBER,
                            format!("Saved input '{saved}' offline — running safely with no input"),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::Disabled) => (
                            ACCENT_AMBER,
                            format!(
                                "No Input ({}) — output active ({} Hz, silence fed safely)",
                                snap.active_driver_kind.label(),
                                snap.active_sample_rate
                            ),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::NoDevicesAvailable) => (
                            ACCENT_AMBER,
                            "No input devices detected — running safely without input".to_owned(),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::Error(e)) => {
                            (LED_RED, format!("Input error: {e}"))
                        }
                    };

                    egui::Frame::NONE
                        .fill(Color32::from_rgb(22, 25, 34))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(egui::Margin::symmetric(9, 6))
                        .stroke(Stroke::new(
                            1.0_f32,
                            Color32::from_rgba_unmultiplied(
                                status_col.r(),
                                status_col.g(),
                                status_col.b(),
                                110,
                            ),
                        ))
                        .show(ui, |ui| {
                            ui.set_width(panel_w - 20.0);
                            ui.horizontal(|ui| {
                                let (dot_r, _) =
                                    ui.allocate_exact_size(vec2(8.0, 12.0), Sense::empty());
                                ui.painter().circle_filled(dot_r.center(), 3.5, status_col);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(status_text).size(10.5).color(TEXT_PRIMARY),
                                    )
                                    .truncate(),
                                );
                            });
                            // Compact real-time telemetry row: DSP CPU %, XRUNs, RT Priority, Exclusive
                            ui.horizontal(|ui| {
                                let cpu_col = if cpu_pct > 75.0 {
                                    LED_RED
                                } else if cpu_pct > 45.0 {
                                    ACCENT_AMBER
                                } else {
                                    LED_GREEN
                                };
                                ui.label(
                                    RichText::new(format!("DSP CPU: {cpu_pct:4.1}%"))
                                        .size(9.5)
                                        .monospace()
                                        .color(cpu_col),
                                );
                                ui.label(
                                    RichText::new(format!("·  XRUNs: {xruns}"))
                                        .size(9.5)
                                        .monospace()
                                        .color(if xruns > 0 { ACCENT_AMBER } else { TEXT_MUTED }),
                                );
                                if xruns > 0
                                    && ui
                                        .small_button("Reset")
                                        .on_hover_text("Reset XRUN counter")
                                        .clicked()
                                {
                                    telemetry.reset_xruns();
                                }
                                if snap.rt_priority_active {
                                    ui.label(
                                        RichText::new("·  RT-PRIO")
                                            .size(9.0)
                                            .strong()
                                            .color(LED_GREEN),
                                    );
                                }
                                if snap.exclusive_mode_active {
                                    ui.label(
                                        RichText::new("·  EXCLUSIVE")
                                            .size(9.0)
                                            .strong()
                                            .color(ACCENT_CYAN),
                                    );
                                } else if matches!(
                                    snap.active_driver_kind,
                                    AudioDriverKind::AndroidOboe
                                        | AudioDriverKind::AndroidOboeDirect
                                ) || cfg!(target_os = "android")
                                {
                                    ui.label(
                                        RichText::new("·  SHARED FAST")
                                            .size(9.0)
                                            .strong()
                                            .color(ACCENT_CYAN),
                                    );
                                }
                            });
                        });

                    if let Some(notice) = &snap.last_notice {
                        ui.add(
                            egui::Label::new(
                                RichText::new(notice)
                                    .size(9.0)
                                    .monospace()
                                    .color(ACCENT_AMBER),
                            )
                            .wrap(),
                        );
                    }

                    // --- 0. MULTI-PLATFORM DRIVER SELECTOR ---
                    if snap.available_drivers.len() > 1 {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("DRIVER")
                                    .size(10.0)
                                    .strong()
                                    .color(TEXT_MUTED),
                            );
                            for &kind in &snap.available_drivers {
                                if draw_audio_option_pill(
                                    ui,
                                    kind.pill_label(),
                                    snap.config.driver_kind == kind,
                                    row_h,
                                ) {
                                    audio.set_driver_kind(kind);
                                }
                            }

                            if snap.active_driver_kind == AudioDriverKind::Asio {
                                let cp_btn = egui::Button::new(
                                    RichText::new("ASIO Panel")
                                        .size(10.0)
                                        .color(TEXT_PRIMARY),
                                )
                                .fill(PILL_BG)
                                .stroke(Stroke::new(1.0_f32, BAR_BORDER))
                                .corner_radius(CornerRadius::same(4))
                                .min_size(vec2(72.0, row_h));
                                if ui
                                    .add(cp_btn)
                                    .on_hover_text("Open native hardware ASIO Control Panel")
                                    .clicked()
                                {
                                    audio.open_asio_control_panel();
                                }
                            }
                        });
                    }

                    // --- 1. DRIVER / INPUT DEVICE LIST ---
                    if snap.config.driver_kind == AudioDriverKind::Asio && snap.asio_available {
                        ui.label(
                            RichText::new("ASIO HARDWARE DRIVER (Full-Duplex)")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("audio_asio_list")
                            .max_height(124.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;

                                let no_in = !snap.config.asio_enable_input;
                                if draw_audio_device_row(
                                    ui,
                                    "Mute / Disable Hardware Input (Output Only)",
                                    no_in,
                                    false,
                                    row_h,
                                ) {
                                    audio.set_asio_enable_input(false);
                                }

                                for drv_name in &snap.asio_drivers {
                                    let selected = snap.config.asio_enable_input
                                        && snap.config.asio_driver.as_deref()
                                            == Some(drv_name.as_str());
                                    if draw_audio_device_row(ui, drv_name, selected, false, row_h) {
                                        audio.set_asio_driver(Some(drv_name.clone()));
                                    }
                                }
                            });
                    } else if snap.config.driver_kind == AudioDriverKind::JackPipeWire {
                        ui.label(
                            RichText::new("PIPEWIRE / JACK FULL-DUPLEX")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        let no_in = !snap.config.asio_enable_input;
                        if draw_audio_device_row(
                            ui,
                            "System Capture 1/2 → Playback 1/2 (Auto-Connect)",
                            !no_in,
                            false,
                            row_h,
                        ) {
                            audio.set_asio_enable_input(true);
                        }
                        if draw_audio_device_row(
                            ui,
                            "Disable Input Capture (Output Only)",
                            no_in,
                            false,
                            row_h,
                        ) {
                            audio.set_asio_enable_input(false);
                        }
                    } else {
                        ui.label(
                            RichText::new("AUDIO INPUT DEVICE (Guitar / USB Interface)")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("audio_in_list")
                            .max_height(128.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;

                                let is_android_oboe = matches!(
                                    snap.active_driver_kind,
                                    AudioDriverKind::AndroidOboe
                                        | AudioDriverKind::AndroidOboeDirect
                                ) || cfg!(target_os = "android");
                                let none_selected = if is_android_oboe {
                                    !snap.config.asio_enable_input
                                } else {
                                    snap.config.input_device.is_none()
                                };
                                if is_android_oboe {
                                    let auto_selected = snap.config.asio_enable_input
                                        && snap.config.input_device.is_none();
                                    let auto_lbl = match snap.input_devices.first() {
                                        Some(top) => format!("Auto · USB Priority ({top})"),
                                        None => "Auto · USB Priority".to_owned(),
                                    };
                                    if draw_audio_device_row(
                                        ui,
                                        &auto_lbl,
                                        auto_selected,
                                        false,
                                        row_h,
                                    ) {
                                        audio.set_asio_enable_input(true);
                                    }
                                }
                                if draw_audio_device_row(
                                    ui,
                                    "None (No Input — Safe Offline / Output Only)",
                                    none_selected,
                                    false,
                                    row_h,
                                ) {
                                    audio.set_input_device(None);
                                }

                                if let Some(saved_in) = &snap.config.input_device {
                                    let online = snap.input_devices.iter().any(|d| d == saved_in);
                                    if online {
                                        draw_audio_device_row(ui, saved_in, true, false, row_h);
                                    } else {
                                        draw_audio_device_row(
                                            ui,
                                            &format!("{saved_in}  [Saved · Offline]"),
                                            true,
                                            true,
                                            row_h,
                                        );
                                    }
                                }

                                for dev_name in &snap.input_devices {
                                    if snap.config.input_device.as_deref()
                                        == Some(dev_name.as_str())
                                    {
                                        continue;
                                    }
                                    if draw_audio_device_row(ui, dev_name, false, false, row_h) {
                                        audio.set_input_device(Some(dev_name.clone()));
                                    }
                                }
                            });
                    }

                    // --- 2. INPUT CHANNEL ROUTING + LIVE HARDWARE DI METER ---
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("INPUT CH")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        for mode in [
                            InputChannelMode::Ch1,
                            InputChannelMode::Ch2,
                            InputChannelMode::SumLR,
                        ] {
                            let active = snap.config.input_channel == mode;
                            if draw_audio_option_pill(ui, mode.label(), active, row_h) {
                                audio.set_input_channel(mode);
                            }
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (m_rect, _) =
                                ui.allocate_exact_size(vec2(84.0, 14.0), Sense::empty());
                            paint_segmented_meter_bar(ui.painter(), m_rect, raw_in_db);
                            let di_txt = if raw_in_db <= -59.5 {
                                "DI -inf".to_owned()
                            } else {
                                format!("DI {raw_in_db:+.0}dB")
                            };
                            let di_col = if raw_in_db > -3.0 {
                                LED_RED
                            } else if raw_in_db > -24.0 {
                                LED_GREEN
                            } else if raw_in_db > -59.0 {
                                ACCENT_AMBER
                            } else {
                                TEXT_MUTED
                            };
                            ui.label(
                                RichText::new(di_txt)
                                    .size(9.5)
                                    .monospace()
                                    .color(di_col),
                            );
                        });
                    });

                    // --- 3. OUTPUT DEVICE SELECTOR (for non-single-device drivers) ---
                    if !snap.config.driver_kind.is_single_device_duplex() {
                        ui.label(
                            RichText::new("AUDIO OUTPUT DEVICE (Monitors / Headphones)")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("audio_out_list")
                            .max_height(88.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;

                                let def_label = match &snap.default_output_name {
                                    Some(n) => format!("System Default ({n})"),
                                    None => "System Default".to_owned(),
                                };
                                if draw_audio_device_row(
                                    ui,
                                    &def_label,
                                    snap.config.output_device.is_none(),
                                    false,
                                    row_h,
                                ) {
                                    audio.set_output_device(None);
                                }

                                for dev_name in &snap.output_devices {
                                    let selected = snap.config.output_device.as_deref()
                                        == Some(dev_name.as_str());
                                    if draw_audio_device_row(ui, dev_name, selected, false, row_h) {
                                        audio.set_output_device(Some(dev_name.clone()));
                                    }
                                }
                            });
                    }

                    // --- 4. SAMPLE RATE & LOW-LATENCY BUFFER SIZE ---
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("RATE")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        for &(rate, lbl) in &[
                            (44_100_u32, "44.1k"),
                            (48_000_u32, "48k"),
                            (96_000_u32, "96k"),
                        ] {
                            if draw_audio_option_pill(
                                ui,
                                lbl,
                                snap.config.sample_rate == rate,
                                row_h,
                            ) {
                                audio.set_sample_rate(rate);
                            }
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("LATENCY BUF")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        for pref in [
                            BufferSizePref::Auto,
                            BufferSizePref::Fixed(16),
                            BufferSizePref::Fixed(32),
                            BufferSizePref::Fixed(64),
                            BufferSizePref::Fixed(128),
                            BufferSizePref::Fixed(256),
                            BufferSizePref::Fixed(512),
                        ] {
                            let lbl = if pref == BufferSizePref::Auto {
                                "Auto (Min)".to_owned()
                            } else {
                                pref.label()
                            };
                            if draw_audio_option_pill(
                                ui,
                                &lbl,
                                snap.config.buffer_size == pref,
                                row_h,
                            ) {
                                audio.set_buffer_size(pref);
                            }
                        }
                    });
                        }); // end audio_panel_outer_scroll
                });
        });
}

fn draw_audio_device_row(
    ui: &mut egui::Ui,
    label: &str,
    selected: bool,
    offline: bool,
    height: f32,
) -> bool {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, height), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if selected {
            if offline {
                Color32::from_rgba_unmultiplied(245, 158, 11, 32)
            } else {
                Color32::from_rgba_unmultiplied(245, 158, 11, 44)
            }
        } else if resp.hovered() {
            PILL_BG_HOVER
        } else {
            PILL_BG
        };
        let border = if selected {
            ACCENT_AMBER
        } else if resp.hovered() {
            Color32::from_rgb(0x46, 0x4F, 0x66)
        } else {
            BAR_BORDER
        };
        p.rect_filled(rect, CornerRadius::same(4), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let dot_col = if selected && !offline {
            LED_GREEN
        } else if offline {
            ACCENT_AMBER
        } else {
            LED_DIM
        };
        p.circle_filled(pos2(rect.left() + 10.0, rect.center().y), 3.0, dot_col);

        let text_col = if selected {
            VECTOR_ACTIVE
        } else {
            TEXT_PRIMARY
        };
        let galley = p.layout_no_wrap(label.to_owned(), FontId::proportional(10.5), text_col);
        let text_clip = Rect::from_min_max(
            pos2(rect.left() + 19.0, rect.top()),
            pos2(rect.right() - 6.0, rect.bottom()),
        );
        p.with_clip_rect(text_clip).galley(
            pos2(rect.left() + 20.0, rect.center().y - galley.size().y * 0.5),
            galley,
            text_col,
        );
    }

    resp.clicked()
}

fn draw_audio_option_pill(ui: &mut egui::Ui, label: &str, active: bool, height: f32) -> bool {
    let fill = if active { ACCENT_AMBER } else { PILL_BG };
    let text_col = if active {
        Color32::from_rgb(16, 18, 24)
    } else {
        TEXT_PRIMARY
    };
    let border = if active { ACCENT_AMBER } else { BAR_BORDER };
    let btn = egui::Button::new(RichText::new(label).size(10.0).strong().color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(4))
        .min_size(vec2(32.0, height));
    ui.add(btn).clicked()
}
