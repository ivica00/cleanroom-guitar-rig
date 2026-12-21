package com.cleanroom.guitarrig

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.WindowManager
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.androidgamesdk.GameActivity
import kotlin.math.max

class MainActivity : GameActivity() {

    companion object {
        private const val TAG = "CleanRoomGuitarRig"
        private const val REQ_PERMISSIONS = 1001

        init {
            System.loadLibrary("cleanroom_guitar_rig_lib")
        }

        @JvmStatic
        external fun nativeUpdateAudioHints(
            recordGranted: Boolean,
            nativeSampleRate: Int,
            framesPerBurst: Int,
            inIds: IntArray,
            inNames: Array<String>,
            outIds: IntArray,
            outNames: Array<String>,
        )

        @JvmStatic
        external fun nativeUpdateSafeAreaInsets(
            leftDp: Float,
            topDp: Float,
            rightDp: Float,
            bottomDp: Float,
        )

        @JvmStatic
        external fun nativeOnResume()
    }

    private lateinit var audioManager: AudioManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private var deviceCallbackRegistered = false
    private var foregroundServiceStarted = false
    private var resumedOnce = false

    private val deviceCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>?) {
            Log.i(TAG, "Audio devices added (${addedDevices?.size ?: 0}) — refreshing Oboe routing")
            pushAudioHintsToRust()
        }

        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>?) {
            Log.i(TAG, "Audio devices removed (${removedDevices?.size ?: 0}) — refreshing Oboe routing")
            pushAudioHintsToRust()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        // Apply edge-to-edge display cutout mode BEFORE GameActivity creates its SurfaceView
        // so HyperOS (Xiaomi 14 20:9 OLED) never reserves a black pillar strip for the punch-hole!
        configureCutoutWindowAttributes()
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        hideSystemBarsImmersive()
        installSafeAreaInsetsListener()

        audioManager = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        ensureNormalAudioMode()
        registerAudioDeviceCallbackSafe()

        val missingPermissions = collectMissingPermissions()
        pushAudioHintsToRust()
        if (hasRecordAudioPermission()) {
            startAudioServiceSafe()
        }
        if (missingPermissions.isNotEmpty()) {
            ActivityCompat.requestPermissions(
                this,
                missingPermissions.toTypedArray(),
                REQ_PERMISSIONS,
            )
        }
    }

    override fun onResume() {
        super.onResume()
        configureCutoutWindowAttributes()
        hideSystemBarsImmersive()
        ViewCompat.requestApplyInsets(window.decorView)
        ensureNormalAudioMode()
        registerAudioDeviceCallbackSafe()
        if (hasRecordAudioPermission()) {
            startAudioServiceSafe()
        }
        if (resumedOnce) {
            pushAudioHintsToRust()
            nativeOnResume()
        }
        resumedOnce = true
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            configureCutoutWindowAttributes()
            hideSystemBarsImmersive()
        }
    }

    override fun onPause() {
        // Keep AudioForegroundService running so live guitar DSP continues seamlessly if the
        // user locks the Xiaomi 14 screen while playing!
        super.onPause()
    }

    override fun onDestroy() {
        unregisterAudioDeviceCallbackSafe()
        if (foregroundServiceStarted) {
            try {
                stopService(Intent(this, AudioForegroundService::class.java))
            } catch (t: Throwable) {
                Log.w(TAG, "stopService ignored: ${t.message}")
            }
            foregroundServiceStarted = false
        }
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_PERMISSIONS) {
            if (hasRecordAudioPermission()) {
                startAudioServiceSafe()
            }
            pushAudioHintsToRust()
        }
    }

    private fun collectMissingPermissions(): List<String> {
        val missing = mutableListOf<String>()
        if (!hasRecordAudioPermission()) {
            missing.add(Manifest.permission.RECORD_AUDIO)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val notifGranted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS,
            ) == PackageManager.PERMISSION_GRANTED
            if (!notifGranted) {
                missing.add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        return missing
    }

    private fun hasRecordAudioPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private fun registerAudioDeviceCallbackSafe() {
        if (!deviceCallbackRegistered) {
            try {
                audioManager.registerAudioDeviceCallback(deviceCallback, mainHandler)
                deviceCallbackRegistered = true
            } catch (t: Throwable) {
                Log.w(TAG, "Failed to register AudioDeviceCallback: ${t.message}")
            }
        }
    }

    private fun unregisterAudioDeviceCallbackSafe() {
        if (deviceCallbackRegistered) {
            try {
                audioManager.unregisterAudioDeviceCallback(deviceCallback)
            } catch (t: Throwable) {
                Log.w(TAG, "Failed to unregister AudioDeviceCallback: ${t.message}")
            }
            deviceCallbackRegistered = false
        }
    }

    private fun startAudioServiceSafe() {
        if (foregroundServiceStarted || !hasRecordAudioPermission()) return
        val intent = Intent(this, AudioForegroundService::class.java)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(intent)
            } else {
                startService(intent)
            }
            foregroundServiceStarted = true
        } catch (t: Throwable) {
            // Android 14/15/16 HyperOS can throw ForegroundServiceStartNotAllowedException or
            // SecurityException during rapid lifecycle transitions; never crash the app!
            Log.w(TAG, "Could not start AudioForegroundService: ${t.message}")
        }
    }

    private fun configureCutoutWindowAttributes() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.attributes = window.attributes.apply {
                layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
            }
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes = window.attributes.apply {
                layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
    }

    private fun hideSystemBarsImmersive() {
        WindowInsetsControllerCompat(window, window.decorView).apply {
            hide(WindowInsetsCompat.Type.systemBars())
            systemBarsBehavior =
                WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    private fun installSafeAreaInsetsListener() {
        ViewCompat.setOnApplyWindowInsetsListener(window.decorView) { _, insets ->
            val density = resources.displayMetrics.density.coerceAtLeast(1.0f)
            val cutout = insets.getInsets(WindowInsetsCompat.Type.displayCutout())
            val mandatory = insets.getInsets(WindowInsetsCompat.Type.mandatorySystemGestures())

            // Report exact physical display cutout horizontally (so only the punch-hole side gets
            // extra top-bar padding instead of squeezing both sides symmetrically), plus bottom
            // gesture-pill clearance for the Cab/Amp overlay bar and drawers.
            val leftDp = cutout.left / density
            val topDp = cutout.top / density
            val rightDp = cutout.right / density
            val bottomDp = max(cutout.bottom, mandatory.bottom) / density

            nativeUpdateSafeAreaInsets(leftDp, topDp, rightDp, bottomDp)
            insets
        }
        ViewCompat.requestApplyInsets(window.decorView)
    }

    private fun ensureNormalAudioMode() {
        try {
            // Prevent HyperOS / Android from ever sticking in MODE_IN_COMMUNICATION
            // (which forces muffled 8/16 kHz narrowband telephony EQ & voice noise suppression).
            if (audioManager.mode != AudioManager.MODE_NORMAL) {
                audioManager.mode = AudioManager.MODE_NORMAL
            }
        } catch (t: Throwable) {
            Log.w(TAG, "ensureNormalAudioMode ignored: ${t.message}")
        }
    }

    private fun isUsefulAudioDevice(dev: AudioDeviceInfo, isOutput: Boolean): Boolean {
        return when (dev.type) {
            AudioDeviceInfo.TYPE_TELEPHONY,
            AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
            AudioDeviceInfo.TYPE_REMOTE_SUBMIX,
            AudioDeviceInfo.TYPE_FM_TUNER,
            AudioDeviceInfo.TYPE_FM,
            AudioDeviceInfo.TYPE_IP,
            AudioDeviceInfo.TYPE_BUS,
            AudioDeviceInfo.TYPE_HEARING_AID -> false
            AudioDeviceInfo.TYPE_BUILTIN_EARPIECE -> !isOutput
            else -> true
        }
    }

    private fun devicePriority(dev: AudioDeviceInfo, isOutput: Boolean): Int = when {
        dev.type == AudioDeviceInfo.TYPE_USB_DEVICE -> 4
        dev.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
            dev.type == AudioDeviceInfo.TYPE_USB_ACCESSORY -> 3
        !isOutput && dev.type == AudioDeviceInfo.TYPE_WIRED_HEADSET -> 2
        isOutput && (dev.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
            dev.type == AudioDeviceInfo.TYPE_WIRED_HEADSET) -> 2
        !isOutput && dev.type == AudioDeviceInfo.TYPE_BUILTIN_MIC -> 1
        isOutput && dev.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER -> 1
        else -> 0
    }

    private fun buildUniqueDeviceNames(devices: List<AudioDeviceInfo>): Array<String> {
        val baseNames = devices.map { dev ->
            val kind = when (dev.type) {
                AudioDeviceInfo.TYPE_USB_DEVICE,
                AudioDeviceInfo.TYPE_USB_ACCESSORY,
                AudioDeviceInfo.TYPE_USB_HEADSET -> "USB"
                AudioDeviceInfo.TYPE_WIRED_HEADSET,
                AudioDeviceInfo.TYPE_WIRED_HEADPHONES -> "Wired"
                AudioDeviceInfo.TYPE_BUILTIN_MIC -> "Built-in Mic"
                AudioDeviceInfo.TYPE_BUILTIN_SPEAKER -> "Speaker"
                AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
                AudioDeviceInfo.TYPE_BLUETOOTH_SCO -> "Bluetooth"
                else -> "Audio"
            }
            val rawName = dev.productName?.toString()?.trim().orEmpty()
            val cleanName = if (rawName.isNotEmpty()) rawName else "Audio Device"
            "$cleanName [$kind]"
        }
        val counts = baseNames.groupingBy { it }.eachCount()
        return devices.mapIndexed { idx, dev ->
            val base = baseNames[idx]
            if ((counts[base] ?: 0) > 1) "$base #${dev.id}" else base
        }.toTypedArray()
    }

    private fun pushAudioHintsToRust() {
        val sr = audioManager.getProperty(AudioManager.PROPERTY_OUTPUT_SAMPLE_RATE)
            ?.toIntOrNull() ?: 48000
        val burst = audioManager.getProperty(AudioManager.PROPERTY_OUTPUT_FRAMES_PER_BUFFER)
            ?.toIntOrNull() ?: 192

        // Prioritize USB-C OTG interfaces (MiniFuse 1, Scarlett, etc.) first on Xiaomi 14!
        val inputs = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS)
            .filter { isUsefulAudioDevice(it, isOutput = false) }
            .sortedByDescending { devicePriority(it, isOutput = false) }
        val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            .filter { isUsefulAudioDevice(it, isOutput = true) }
            .sortedByDescending { devicePriority(it, isOutput = true) }

        for (d in inputs) {
            Log.i(
                TAG,
                "Audio IN  id=${d.id} type=${d.type} name='${d.productName}' ch=${d.channelCounts.contentToString()} sr=${d.sampleRates.contentToString()} enc=${d.encodings.contentToString()}",
            )
        }
        for (d in outputs) {
            Log.i(
                TAG,
                "Audio OUT id=${d.id} type=${d.type} name='${d.productName}' ch=${d.channelCounts.contentToString()} sr=${d.sampleRates.contentToString()} enc=${d.encodings.contentToString()}",
            )
        }

        val inNames = buildUniqueDeviceNames(inputs)
        val outNames = buildUniqueDeviceNames(outputs)

        nativeUpdateAudioHints(
            hasRecordAudioPermission(),
            sr,
            burst,
            inputs.map { it.id }.toIntArray(),
            inNames,
            outputs.map { it.id }.toIntArray(),
            outNames,
        )
    }
}
