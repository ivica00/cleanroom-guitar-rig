plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.cleanroom.guitarrig"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.cleanroom.guitarrig"
        minSdk = 27 // Android 8.1+ (native AAudio + Oboe Exclusive LowLatency)
        targetSdk = 35
        versionCode = 310
        versionName = "3.1.0"

        ndk {
            // arm64-v8a for real Android phones/tablets; x86_64 for native full-speed BlueStacks 5!
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        jniLibs {
            // Uncompressed 16 KB page-aligned native libraries (Android 15/16 HyperOS requirement!)
            useLegacyPackaging = false
        }
    }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.games:games-activity:3.0.5")
}
