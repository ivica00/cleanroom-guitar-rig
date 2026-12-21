//! Optional USB MIDI Footswitch Controller (`--features midi`) for Raspberry Pi 5 & Desktop.
//!
//! Default stage mapping (any MIDI channel):
//! - Program Change `0..3` -> Switch amp (`Clean`, `Crunch`, `Rhythm`, `Lead`)
//! - CC `80` (>= 64) -> Pre-FX Boost toggle (`TsOverdrive` / `Off`)
//! - CC `81` (>= 64) -> Global Bypass
//! - CC `82` (>= 64) -> Cabinet Bypass
//! - CC `83` (>= 64) -> Auto-Hum toggle
//! - CC `7`  (0..127) -> Output volume

#![cfg(feature = "midi")]

use midir::{Ignore, MidiInput, MidiInputConnection};
use rig_state::{AmpChoice, AtomicRigParams, BoolParamId, FloatParamId, ParamBridge, PreFxChoice};
use std::sync::Arc;

pub struct MidiFootswitchController {
    _connections: Vec<MidiInputConnection<()>>,
    pub connected_ports: Vec<String>,
}

impl MidiFootswitchController {
    /// Auto-connect to all available USB MIDI input controllers without ever panicking.
    pub fn connect_all(params: Arc<AtomicRigParams>) -> Self {
        let mut connections = Vec::new();
        let mut connected_ports = Vec::new();

        let Ok(probe) = MidiInput::new("CleanRoomGuitarRig-Probe") else {
            return Self {
                _connections: connections,
                connected_ports,
            };
        };

        let port_count = probe.ports().len();
        for idx in 0..port_count {
            let Ok(mut midi_in) = MidiInput::new("CleanRoomGuitarRig") else {
                continue;
            };
            midi_in.ignore(Ignore::SysexAndTime);
            let ports = midi_in.ports();
            let Some(port) = ports.get(idx) else {
                continue;
            };
            let name = midi_in
                .port_name(port)
                .unwrap_or_else(|_| format!("MIDI Port {idx}"));
            let p_clone = params.clone();
            if let Ok(conn) = midi_in.connect(
                port,
                "cleanroom-midi",
                move |_stamp, msg, _| handle_midi_message(&p_clone, msg),
                (),
            ) {
                connected_ports.push(name);
                connections.push(conn);
            }
        }

        Self {
            _connections: connections,
            connected_ports,
        }
    }
}

fn handle_midi_message(params: &AtomicRigParams, msg: &[u8]) {
    if msg.is_empty() {
        return;
    }
    let status = msg[0] & 0xF0;
    match status {
        // Program Change: 0=Clean, 1=Crunch, 2=Rhythm, 3=Lead
        0xC0 if msg.len() >= 2 => {
            let pc = msg[1];
            if pc < 4 {
                params.set_amp(AmpChoice::from_u8(pc));
            }
        }
        // Control Change
        0xB0 if msg.len() >= 3 => {
            let cc = msg[1];
            let val = msg[2];
            match cc {
                7 => params.set_float_norm(FloatParamId::Output, val as f32 / 127.0),
                80 => params.set_prefx(if val >= 64 {
                    PreFxChoice::TsOverdrive
                } else {
                    PreFxChoice::Off
                }),
                81 => params.set_bool(BoolParamId::Bypass, val >= 64),
                82 => params.set_bool(BoolParamId::CabBypass, val >= 64),
                83 => params.set_bool(BoolParamId::AutoHum, val >= 64),
                _ => {}
            }
        }
        _ => {}
    }
}
