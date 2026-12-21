//! Parity & Release CPU Benchmark CLI for `dsp_core`.
//! Usage: verify_parity <in_f32_path> <out_l_f32_path> <out_r_f32_path> <semitones> <clarity> <cab_bypass>

use dsp_core::amp_genome::AmpArchetype;
use dsp_core::living_cab::CAB_BLOCK_SIZE;
use dsp_core::{GuitarRig, RigParams};
use std::env;
use std::fs;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    let in_path = &args[1];
    let out_l_path = &args[2];
    let out_r_path = &args[3];
    let semitones: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let clarity: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let cab_bypass: bool = args.get(6).map(|s| s == "1").unwrap_or(false);

    let raw = fs::read(in_path).expect("read input f32");
    let n = raw.len() / 4;
    let mut input = vec![0.0_f32; n];
    for i in 0..n {
        let k = i * 4;
        input[i] = f32::from_le_bytes([raw[k], raw[k + 1], raw[k + 2], raw[k + 3]]);
    }

    let mut rig = GuitarRig::new(48000.0);
    let mut p = RigParams::default();
    p.amp = dsp_core::amp_genome::AmpParams::preset(AmpArchetype::Rhythm);
    p.amp.clarity = clarity;
    p.semitones = semitones;
    p.auto_hum = false;
    p.gate_amount = 0.0;
    p.cab_bypass = cab_bypass;
    p.impedance_depth = 0.0;
    p.speaker_drive = 0.0;
    p.room_mix = 0.0;
    rig.update_params(p);

    let n_blocks = n / CAB_BLOCK_SIZE;
    let mut out_l = vec![0.0_f32; n_blocks * CAB_BLOCK_SIZE];
    let mut out_r = vec![0.0_f32; n_blocks * CAB_BLOCK_SIZE];
    let mut blk_in = [0.0_f32; CAB_BLOCK_SIZE];
    let mut blk_l = [0.0_f32; CAB_BLOCK_SIZE];
    let mut blk_r = [0.0_f32; CAB_BLOCK_SIZE];

    let t0 = Instant::now();
    for b in 0..n_blocks {
        let off = b * CAB_BLOCK_SIZE;
        blk_in.copy_from_slice(&input[off..off + CAB_BLOCK_SIZE]);
        rig.process_block_128(&blk_in, &mut blk_l, &mut blk_r);
        out_l[off..off + CAB_BLOCK_SIZE].copy_from_slice(&blk_l);
        out_r[off..off + CAB_BLOCK_SIZE].copy_from_slice(&blk_r);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let audio_ms = (out_l.len() as f64 / 48000.0) * 1000.0;
    println!(
        "Rust dsp_core processed {:.2}s audio in {:.2} ms -> CPU = {:.2}% of 1 core",
        audio_ms / 1000.0,
        elapsed_ms,
        (elapsed_ms / audio_ms) * 100.0
    );

    let to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &s in v { b.extend_from_slice(&s.to_le_bytes()); }
        b
    };
    fs::write(out_l_path, to_bytes(&out_l)).expect("write out_l");
    fs::write(out_r_path, to_bytes(&out_r)).expect("write out_r");
}
