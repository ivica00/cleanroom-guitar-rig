//! Android Native Entry Point (`android_main`) + JNI Bridge to Kotlin `MainActivity`.
//!
//! Works with `cargo-ndk` + `platforms/android/` Gradle/Kotlin wrapper:
//! - Sets writable internal storage directory from `AndroidApp::internal_data_path()`
//! - Receives `RECORD_AUDIO` permission state, native `sampleRate`, `framesPerBurst`, and USB-C
//!   audio device lists from Android's `AudioManager` via JNI
//! - Runs `eframe` with `android-game-activity` + OpenGL ES 3.0 (`glow`).

#![cfg(target_os = "android")]

use crate::app::CleanRoomStandaloneApp;
use jni::objects::{JClass, JObjectArray, JString};
use jni::sys::{jboolean, jfloat, jint, jintArray};
use jni::JNIEnv;
use parking_lot::Mutex;
use rig_audio::backend_android::{update_android_hints, AndroidAudioHints};
use rig_audio::StandaloneAudioController;
use rig_state::{
    set_platform_data_dir, set_safe_area_insets, AtomicRigParams, SafeAreaInsets, UiTelemetry,
};
use std::sync::{Arc, OnceLock};
use winit::platform::android::activity::AndroidApp;

static ACTIVE_AUDIO_CTRL: OnceLock<Mutex<Option<Arc<StandaloneAudioController>>>> = OnceLock::new();

fn ctrl_slot() -> &'static Mutex<Option<Arc<StandaloneAudioController>>> {
    ACTIVE_AUDIO_CTRL.get_or_init(|| Mutex::new(None))
}

#[no_mangle]
fn android_main(app: AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("CleanRoomGuitarRig"),
    );

    if let Some(dir) = app.internal_data_path() {
        set_platform_data_dir(dir);
    }

    let params = Arc::new(AtomicRigParams::default());
    let telemetry = Arc::new(UiTelemetry::default());
    let audio = StandaloneAudioController::start(params.clone(), telemetry.clone());
    *ctrl_slot().lock() = Some(audio.clone());

    let options = eframe::NativeOptions {
        android_app: Some(app),
        ..Default::default()
    };

    let p_app = params.clone();
    let t_app = telemetry.clone();
    let a_app = audio.clone();
    let _ = eframe::run_native(
        "CleanRoom Guitar Rig",
        options,
        Box::new(move |cc| Ok(Box::new(CleanRoomStandaloneApp::new(cc, p_app, t_app, a_app)))),
    );

    *ctrl_slot().lock() = None;
    audio.shutdown();
}

/// Called from Kotlin `MainActivity` after `RECORD_AUDIO` permission grant or USB-C audio hotplug.
#[no_mangle]
pub extern "system" fn Java_com_cleanroom_guitarrig_MainActivity_nativeUpdateAudioHints(
    mut env: JNIEnv,
    _class: JClass,
    record_granted: jboolean,
    native_sample_rate: jint,
    frames_per_burst: jint,
    in_ids: jintArray,
    in_names: JObjectArray,
    out_ids: jintArray,
    out_names: JObjectArray,
) {
    let parse_devices = |env: &mut JNIEnv, ids: jintArray, names: JObjectArray| -> Vec<(i32, String)> {
        let mut out = Vec::new();
        if ids.is_null() || names.is_null() {
            return out;
        }
        let Ok(len) = env.get_array_length(&names) else {
            return out;
        };
        let mut id_vec = vec![0_i32; len as usize];
        let _ = unsafe {
            let arr = jni::objects::JIntArray::from_raw(ids);
            env.get_int_array_region(&arr, 0, &mut id_vec)
        };
        for i in 0..len {
            if let Ok(obj) = env.get_object_array_element(&names, i) {
                let jstr = JString::from(obj);
                if let Ok(rust_s) = env.get_string(&jstr) {
                    out.push((id_vec[i as usize], rust_s.into()));
                };
            }
        }
        out
    };

    let input_devices = parse_devices(&mut env, in_ids, in_names);
    let output_devices = parse_devices(&mut env, out_ids, out_names);

    update_android_hints(AndroidAudioHints {
        record_permission_granted: record_granted != 0,
        native_sample_rate: native_sample_rate.max(44_100) as u32,
        frames_per_burst: frames_per_burst.max(32) as u32,
        input_devices,
        output_devices,
    });

    if let Some(ctrl) = ctrl_slot().lock().as_ref() {
        ctrl.refresh_devices();
    }
}

/// Called from Kotlin `MainActivity` whenever display cutout / gesture navigation insets change
/// (e.g. Xiaomi 14 punch-hole camera flipping between left and right edge in `sensorLandscape`).
#[no_mangle]
pub extern "system" fn Java_com_cleanroom_guitarrig_MainActivity_nativeUpdateSafeAreaInsets(
    _env: JNIEnv,
    _class: JClass,
    left_dp: jfloat,
    top_dp: jfloat,
    right_dp: jfloat,
    bottom_dp: jfloat,
) {
    set_safe_area_insets(SafeAreaInsets {
        left: left_dp,
        top: top_dp,
        right: right_dp,
        bottom: bottom_dp,
    });
}

/// Called from Kotlin `MainActivity::onResume` so HyperOS wake-from-lock / USB reconnect
/// automatically verifies and restores live low-latency audio if Android reclaimed the stream.
#[no_mangle]
pub extern "system" fn Java_com_cleanroom_guitarrig_MainActivity_nativeOnResume(
    _env: JNIEnv,
    _class: JClass,
) {
    if let Some(ctrl) = ctrl_slot().lock().as_ref() {
        ctrl.refresh_devices();
    }
}
